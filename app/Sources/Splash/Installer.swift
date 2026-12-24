import Darwin
import Foundation
import Observation

enum ModelComponent: String, Codable, Sendable {
    case draft, lora

    var title: String {
        switch self {
        case .draft: "Draft Model"
        case .lora: "LoRA Adapter"
        }
    }
}

struct InstalledComponent: Codable, Equatable, Sendable {
    let kind: ModelComponent
    let repo: String
    let path: String
}

/// Downloads, checks and removes models, one at a time, with the installer `splash serve` runs.
@MainActor @Observable
final class Installer {
    /// Of one repository, in bytes.
    struct Progress: Equatable {
        let repo: String
        let done: Int64
        let total: Int64

        var fraction: Double { total > 0 ? Double(done) / Double(total) : 0 }

        init?(line: String) {
            struct Event: Decodable {
                let repo: String
                let done: Int64
                let total: Int64
            }
            guard let event: Event = Installer.event("download", in: line) else { return nil }
            (repo, done, total) = (event.repo, event.done, event.total)
        }
    }

    struct Failure: Decodable, Equatable {
        /// "not_found", "offline", "interrupted", "auth" and "disk" are worded by the app; any other shows `message`.
        let kind: String?
        let message: String
        /// Bytes, only for a disk found too small before the download (install/hub.py _require_room).
        var needed: Int64?
        var available: Int64?

        init?(line: String) {
            guard let failure: Failure = Installer.event("error", in: line) else { return nil }
            self = failure
        }
    }

    /// What a check for updates found (`prepared`, install/upstream.py).
    enum Outcome: String, Decodable {
        case updated
        case upToDate = "up_to_date"
        /// Hugging Face didn't answer, or wasn't asked (HF_HUB_OFFLINE).
        case unreachable
        /// The update couldn't be installed, and the installed version stays.
        case kept

        init?(line: String) {
            struct Event: Decodable { let outcome: Outcome }
            guard let event: Event = Installer.event("prepared", in: line) else { return nil }
            self = event.outcome
        }
    }

    enum Result: Equatable {
        case checked(Outcome)
        /// Zero where other models or tools use the files.
        case deleted(freed: Int64)
    }

    nonisolated static func freed(line: String) -> Int64? {
        struct Event: Decodable { let bytes: Int64 }
        let event: Event? = Installer.event("removed", in: line)
        return event?.bytes
    }

    private struct Named: Decodable { let event: String }

    nonisolated private static func event<Event: Decodable>(_ name: String, in line: String) -> Event? {
        let data = Data(line.utf8)
        guard line.hasPrefix("{"), (try? JSONDecoder().decode(Named.self, from: data))?.event == name else { return nil }
        return try? JSONDecoder().decode(Event.self, from: data)
    }

    /// `done` tells whether it did what was asked.
    nonisolated static func words(_ result: Result, name: String) -> (title: String, detail: String, done: Bool) {
        switch result {
        case .checked(.updated): ("\(name) is updated", "Its next start uses the new files.", true)
        case .checked(.upToDate): ("\(name) is up to date", "Hugging Face has nothing newer.", true)
        case .checked(.unreachable): ("Splash couldn’t check \(name) for updates", "Hugging Face was not reachable.", false)
        case .checked(.kept): ("Splash couldn’t update \(name)", "It kept the installed version.", false)
        case .deleted(let freed) where freed > 0: ("Deleted \(name)", "Freed \(Format.size(freed)).", true)
        case .deleted: ("Deleted \(name)", "Its files stayed: other models or tools use them.", true)
        }
    }

    /// A failure in words a user can act on; a full disk is worded for the model asked for, even while its draft downloads.
    nonisolated static func problem(_ failure: Failure, model: String) -> String {
        let name = model.split(separator: ":")[0]
        switch failure.kind {
        case "disk":
            if let needed = failure.needed, let available = failure.available {
                return "It needs \(Format.size(needed)) of disk space, \(Format.size(needed - available)) more than is free. "
                    + "Free some space, then try again."
            }
            return "The disk is full. Free some space, then try again."
        case "not_found":
            return "Hugging Face has no public model named \(name). Check the name, then try again."
        case "offline":
            return "Splash couldn’t reach Hugging Face. Check the internet connection, then try again."
        case "interrupted":
            return "The connection to Hugging Face dropped during the download. Check the internet connection, then try again."
        case "auth":
            return "Hugging Face refused access to \(name). Sign in with an account that can read it (hf auth login) and, "
                + "if the model asks, accept its terms at huggingface.co/\(name), then try again."
        default:
            return failure.message
        }
    }

    private(set) var model: String?
    /// The model's own files only: the draft downloads first and has `draftProgress`.
    private(set) var progress: Progress?
    private(set) var draftProgress: Progress?
    private(set) var failure: (model: String, message: String)?
    enum Work: Equatable {
        case download, check, removal
        case component(ModelComponent, model: String)

        var isDownload: Bool {
            switch self {
            case .download, .component: true
            case .check, .removal: false
            }
        }

        func phrase(_ name: String, downloading: Bool) -> String {
            switch self {
            case .download: "Downloading \(name)"
            case .component(let kind, _): "Downloading \(name) (\(kind.title))"
            case .check: downloading ? "Downloading \(name)" : "Checking \(name) for updates"
            case .removal: "Deleting \(name)"
            }
        }
    }
    private(set) var work = Work.download
    private(set) var finished: (model: String, result: Result)?

    @ObservationIgnored var installed: (String) -> Void = { _ in }
    /// The target model and the folder, only after a successful exit.
    @ObservationIgnored var componentInstalled: (String, InstalledComponent) -> Void = { _, _ in }
    /// The model's ID once its removal is confirmed, else nil.
    @ObservationIgnored var changed: (String?) -> Void = { _ in }

    let log: URL
    private let runtime: Runtime
    private var child: ChildProcess?
    /// A leftover download gets SIGINT, on which it removes its temporary files.
    let record: ChildRecord
    private var cancelled = false
    private var reported: Failure?
    private var component: InstalledComponent?
    private var outcome: Outcome?
    private var freed: Int64?
    private var activity: NSObjectProtocol?
    private var began: (date: Date, done: Int64)?

    init(runtime: Runtime, log: URL, defaults: UserDefaults) {
        self.runtime = runtime
        self.log = log
        record = ChildRecord(defaults: defaults, key: Preference.installerPID, stop: SIGINT, killAfter: .seconds(20))
    }

    var running: Bool { child != nil }

    var remaining: Duration? {
        guard let progress, let began, progress.done > began.done else { return nil }
        let elapsed = Date.now.timeIntervalSince(began.date)
        guard elapsed >= 5 else { return nil }
        return .seconds(Double(progress.total - progress.done) * elapsed / Double(progress.done - began.done))
    }

    func install(_ model: String, _ work: Work = .download, textOnly: Bool = false) {
        run(model, work, textOnly: textOnly)
    }

    /// The server refuses to remove a model it serves.
    func remove(_ model: String, textOnly: Bool = false) {
        run(model, .removal, textOnly: textOnly)
    }

    private func run(_ model: String, _ work: Work, textOnly: Bool) {
        guard child == nil else { return }
        self.model = model
        self.work = work
        progress = nil
        draftProgress = nil
        began = nil
        failure = nil
        finished = nil
        reported = nil
        component = nil
        outcome = nil
        freed = nil
        cancelled = false
        resetLog(log)
        do {
            let command = switch work {
            case .download, .check: runtime.installCommand(model, textOnly: textOnly)
            case .removal: runtime.removeCommand(model, textOnly: textOnly)
            case .component(let kind, _): runtime.componentCommand(kind, repo: model)
            }
            let removed = work == .removal ? runtime.trackRemoval(model, textOnly: textOnly) : nil
            child = try record.start(
                command,
                environment: runtime.environment,
                log: log,
                line: { [weak self] in self?.received($0) },
                exited: { [weak self] in self?.exited($0, unlinked: removed) }
            )
        } catch {
            failure = (model, "Splash couldn’t start: \(error.localizedDescription)")
            self.model = nil
            return
        }
        guard work != .removal else { return }
        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Downloading \(model)")
    }

    /// SIGINT, then SIGKILL after 5 s; finished files stay in the Hugging Face cache for the next download.
    func cancel() {
        guard let child else { return }
        cancelled = true
        child.stop(SIGINT, killAfter: .seconds(5))
    }

    func dismissFailure() {
        failure = nil
    }

    func dismissFinished() {
        finished = nil
    }

    /// Stops the download an earlier launch left running; its record stays until it has ended.
    func stopLeftover(stopping: () -> Void = {}) async {
        await record.stopLeftover(olderApps: runtime.runsInstaller, stopping: stopping)
    }

    private func received(_ line: String) {
        if let reported = Failure(line: line) {
            self.reported = reported
            return
        }
        if case .component = work, let result: InstalledComponent = Self.event("component", in: line) {
            component = result
            return
        }
        if let outcome = Outcome(line: line) {
            self.outcome = outcome
            return
        }
        if let freed = Self.freed(line: line) {
            self.freed = freed
            return
        }
        guard let event = Progress(line: line), let model else { return }
        guard event.repo == model.split(separator: ":")[0] else {
            draftProgress = event
            return
        }
        if began == nil { began = (.now, event.done) }
        progress = event
    }

    private func exited(_ status: Int32, unlinked: (() -> Bool)?) {
        child = nil
        activity.map(ProcessInfo.processInfo.endActivity)
        activity = nil
        guard let model else { return }
        self.model = nil
        progress = nil
        draftProgress = nil
        // A failure after the unlink still forgets the selection.
        if work == .removal {
            let deleted = status == 0 || unlinked?() == true
            changed(deleted ? model : nil)
        }
        if status == 0 {
            switch work {
            case .download: installed(model)
            case .component(let kind, let target):
                guard !cancelled else { return }
                guard let component, component.kind == kind, component.repo == model, component.path.hasPrefix("/") else {
                    failure = (model, "The download did not return a folder for this selection.")
                    return
                }
                componentInstalled(target, component)
            case .check:
                finished = outcome.map { (model, .checked($0)) }
                changed(nil)
            case .removal: finished = freed.map { (model, .deleted(freed: $0)) }
            }
        } else if !cancelled {
            failure = (model, reported.map { Self.problem($0, model: model) }
                ?? "It stopped unexpectedly. The log has the details.")
        }
    }
}
