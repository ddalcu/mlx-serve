import SwiftUI

/// The composer's hover cards. Its controls are bare glyphs and the two facts
/// that save a trip into a menu (what a right-click does, which workspace the
/// tools run against) have no other place to live.
extension HoverCard {
    static func attachments(audioSupported: Bool, videoSupported: Bool = false) -> HoverCard {
        let body: String
        switch (videoSupported, audioSupported) {
        case (true, true): body = "Image, video, PDF or audio — or a folder to ask questions about."
        case (true, false): body = "Image, video or PDF — or a folder to ask questions about."
        case (false, true): body = "Image, PDF or audio — or a folder to ask questions about."
        case (false, false): body = "Image or PDF — or a folder to ask questions about."
        }
        return HoverCard(title: L10n.text("Attach"), body: L10n.text(body))
    }

    static func thinking(isOn: Bool, lockedBy agent: String? = nil) -> HoverCard {
        HoverCard(
            title: L10n.text("Thinking"),
            body: agent.map(locked)
                ?? L10n.format("Reasoning trace before the answer. Click to turn it %@; right-click to set effort.", opposite(isOn)),
            state: OnOff(isOn: isOn, color: .blue))
    }

    static func tools(isOn: Bool, workspace: String?, lockedBy agent: String? = nil) -> HoverCard {
        HoverCard(
            title: L10n.text("Tools"),
            body: agent.map(locked)
                ?? L10n.format("Shell, files, web, media. Click to turn it %@; right-click to pick tools and set the workspace.", opposite(isOn)),
            // Still what every file and shell call resolves against, even when
            // it's the agent's folder rather than the chat's.
            detail: L10n.format("Workspace: %@", workspace ?? L10n.text("not set")),
            state: OnOff(isOn: isOn, color: .orange))
    }

    static func mcp(isOn: Bool, lockedBy agent: String? = nil) -> HoverCard {
        HoverCard(
            title: L10n.text("MCP"),
            body: agent.map(locked)
                ?? L10n.format("Adds your enabled MCP servers' tools. Click to turn it %@; right-click for the Marketplace.", opposite(isOn)),
            state: OnOff(isOn: isOn, color: .purple))
    }

    /// The body a control gets while its agent owns it: a click does nothing
    /// then, so it names the agent and where the setting lives instead.
    private static func locked(_ agent: String) -> String {
        L10n.format("Set by the agent %@. Edit the agent to change it.", agent)
    }

    private static func opposite(_ isOn: Bool) -> String { L10n.text(isOn ? "off" : "on") }
}
