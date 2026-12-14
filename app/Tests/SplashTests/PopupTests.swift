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
        func send(_ code: UInt16, _ text: String, to target: NSWindow, flags: NSEvent.ModifierFlags = []) throws {
            NSApp.sendEvent(try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
                                                         windowNumber: target.windowNumber, context: nil, characters: text,
                                                         charactersIgnoringModifiers: text, isARepeat: false, keyCode: code)))
        }
        try send(126, "\u{f700}", to: panel, flags: [.function, .numericPad])
        let low = try await focusedRow(upper: true)
        #expect(popup.highlighted == "low")
        #expect(low.minY >= high.maxY)
        // Leaving a row for a divider clears the highlight and its keyboard focus together.
        let row = try #require(panel.firstResponder)
        popup.highlighted = nil
        try await waitFor(panel.firstResponder !== row, "focus leaving the unhighlighted row")
        try send(53, "\u{1b}", to: panel)
        #expect(picks.isEmpty)
        #expect(!popup.isOpen && window.firstResponder === field)
        try send(0, "a", to: window)
        #expect(field.letters == "a")
        popup.toggle(header: "Thinking", items: items, chosen: "medium", above: false) { picks.append($0) }
        #expect(popup.highlighted == "low")
        // The parent can regain the keyboard without a mouse event. Its Space must reach the field.
        window.makeKey()
        try send(49, " ", to: window)
        #expect(field.letters == "a ")
        #expect(!popup.isOpen && picks.isEmpty)

        func open() throws -> NSWindow {
            popup.toggle(header: nil, items: items, chosen: nil, above: false) { picks.append($0) }
            return try #require(window.childWindows?.first { !$0.ignoresMouseEvents })
        }
        try send(49, " ", to: open(), flags: [.control, .option])
        #expect(!popup.isOpen && picks.isEmpty)
        try send(76, "\r", to: open(), flags: .numericPad)
        #expect(!popup.isOpen && picks == ["low"])
    }
}
