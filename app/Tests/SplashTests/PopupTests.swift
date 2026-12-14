import AppKit
import Testing

@testable import Splash

@MainActor
struct PopupTests {
    private final class Field: NSView {
        override var acceptsFirstResponder: Bool { true }
        var letters = ""
        override func keyDown(with event: NSEvent) { letters += event.characters ?? "" }
    }

    @Test func focusFollowsTheChosenItem() async throws {
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: -30000, y: -30000, width: 200, height: 80),
                              styleMask: .titled, backing: .buffered, defer: false)
        window.orderFrontRegardless()
        let field = Field()
        window.contentView = field
        window.makeKey()
        try #require(window.makeFirstResponder(field))
        let popup = Popup()
        popup.anchor = field
        defer { popup.close(); window.orderOut(nil) }
        let items = [PopupItem(id: "low", title: "Low"), PopupItem(id: "medium", title: "Medium", disabled: true),
                     PopupItem(id: "high", title: "High")]
        var picks: [String] = []
        popup.toggle(header: "Thinking", items: items, chosen: "high", above: false) { picks.append($0) }
        let panel = try #require(window.childWindows?.first)
        #expect(panel.canBecomeKey)
        // AppKit can focus the first button before SwiftUI focuses the checked one.
        func focusedRow(upper: Bool) async throws -> NSRect {
            func row() -> NSRect? {
                guard let view = panel.firstResponder as? NSView else { return nil }
                return view.convert(view.bounds, to: nil)
            }
            try await waitFor(row().map { ($0.midY > panel.frame.height / 2) == upper } == true, "the focused menu row")
            return try #require(row())
        }
        let high = try await focusedRow(upper: false)
        #expect(popup.highlighted == "high")
        func send(_ code: UInt16, _ text: String, to target: NSWindow) throws {
            NSApp.sendEvent(try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
                                                         windowNumber: target.windowNumber, context: nil, characters: text,
                                                         charactersIgnoringModifiers: text, isARepeat: false, keyCode: code)))
        }
        try send(126, "\u{f700}", to: panel)
        let low = try await focusedRow(upper: true)
        #expect(popup.highlighted == "low")
        #expect(low.minY >= high.maxY)
        try send(53, "\u{1b}", to: panel)
        #expect(picks.isEmpty)
        #expect(!popup.isOpen && window.firstResponder === field)
        try send(0, "a", to: window)
        #expect(field.letters == "a")
        popup.toggle(header: "Thinking", items: items, chosen: "medium", above: false) { picks.append($0) }
        #expect(popup.highlighted == "low")
    }
}
