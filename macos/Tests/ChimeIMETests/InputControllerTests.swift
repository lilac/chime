import AppKit
import Carbon
import CChimeFFI
import InputMethodKit
import XCTest
@testable import ChimeIME

final class InputControllerTests: XCTestCase {
    @MainActor
    func testShiftFlagsChangedDoesNotReadCharacters() throws {
        let client = StubTextInput()
        // A real IMK proxy is only required when the framework creates the controller.
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let event = try XCTUnwrap(NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: .shift,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: 56
        ))

        var handled = false
        var exception: NSError?
        let completed = chime_objc_try({
            handled = controller.handle(event, client: client)
        }, &exception)

        XCTAssertTrue(completed, exception?.localizedDescription ?? "Input controller threw an exception")
        XCTAssertFalse(handled)
        if completed {
            ChimeEngineBridge.shared.deactivate(controllerKey: ObjectIdentifier(controller))
        }
    }
}

private final class StubTextInput: NSObject, IMKTextInput {
    func insertText(_ string: Any?, replacementRange: NSRange) {}
    func setMarkedText(_ string: Any?, selectionRange: NSRange, replacementRange: NSRange) {}
    func selectedRange() -> NSRange { NSRange(location: 0, length: 0) }
    func markedRange() -> NSRange { NSRange(location: NSNotFound, length: 0) }
    func attributedSubstring(from range: NSRange) -> NSAttributedString? { nil }
    func length() -> Int { 0 }
    func characterIndex(
        for point: NSPoint,
        tracking mappingMode: IMKLocationToOffsetMappingMode,
        inMarkedRange: UnsafeMutablePointer<ObjCBool>?
    ) -> Int { 0 }
    func attributes(
        forCharacterIndex index: Int,
        lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>?
    ) -> [AnyHashable: Any]? { nil }
    func validAttributesForMarkedText() -> [Any]? { [] }
    func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String?) {}
    func selectMode(_ modeIdentifier: String?) {}
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String? { "app.tyrchen.chime.tests" }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String? { "ChimeTests" }
    func string(from range: NSRange, actualRange: NSRangePointer?) -> String? { nil }
    func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer?) -> NSRect { .zero }
}
