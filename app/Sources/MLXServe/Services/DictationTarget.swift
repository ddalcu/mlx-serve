import AppKit
import Carbon.HIToolbox

/// 只向录音开始时的控件写入，不向未知窗口模拟粘贴或回车。
struct DictationTarget {
    private let field: AXUIElement
    private let selection: CFTypeRef?

    private static func read(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }

    static func focused() -> Self? {
        guard AXIsProcessTrusted(),
              let item = read(AXUIElementCreateSystemWide(), kAXFocusedUIElementAttribute),
              CFGetTypeID(item) == AXUIElementGetTypeID() else { return nil }
        let field = item as! AXUIElement
        return Self(field: field, selection: read(field, kAXSelectedTextRangeAttribute))
    }

    var secure: Bool {
        IsSecureEventInputEnabled() || Self.read(field, kAXSubroleAttribute) as? String == kAXSecureTextFieldSubrole
    }

    static func canInsert(secure: Bool, sameField: Bool, sameSelection: Bool) -> Bool {
        !secure && sameField && sameSelection
    }

    func insert(_ text: String) -> Bool {
        guard let current = Self.focused(), let selection, let currentSelection = current.selection,
              Self.canInsert(secure: current.secure, sameField: CFEqual(field, current.field),
                             sameSelection: CFEqual(selection, currentSelection)) else { return false }
        return AXUIElementSetAttributeValue(field, kAXSelectedTextAttribute as CFString, text as CFString) == .success
    }
}
