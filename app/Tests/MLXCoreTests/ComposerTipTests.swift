import XCTest
@testable import MLXCore

/// The composer's five controls are bare glyphs — the only thing that says what
/// they do is the hover card, so its TEXT is the feature. Pure content tests:
/// the card view has no seam worth testing, the sentences do.
final class ComposerTipTests: XCTestCase {

    private var all: [HoverCard] {
        [.attachments(audioSupported: true), .attachments(audioSupported: false),
         .attachments(audioSupported: true, videoSupported: true), .attachments(audioSupported: false, videoSupported: true),
         .thinking(isOn: true), .thinking(isOn: false),
         .tools(isOn: true, workspace: "/tmp/w"), .tools(isOn: false, workspace: nil),
         .mcp(isOn: true), .mcp(isOn: false)]
            + lockedTips
    }

    private var lockedTips: [HoverCard] {
        [.thinking(isOn: true, lockedBy: "Chef"),
         .tools(isOn: true, workspace: "/tmp/w", lockedBy: "Chef"),
         .mcp(isOn: false, lockedBy: "Chef")]
    }

    func testEveryTipHasATitleAndABody() {
        for tip in all {
            XCTAssertFalse(tip.title.trimmingCharacters(in: .whitespaces).isEmpty)
            XCTAssertFalse(tip.body.trimmingCharacters(in: .whitespaces).isEmpty)
            // The title is a label, not a sentence — it sits on one line in a
            // 280pt card and wrapping it looks like a bug.
            XCTAssertLessThanOrEqual(tip.title.count, 32, "title too long to sit on one line: \(tip.title)")
            // A hover card is a glance, not documentation — the first version
            // read as three sentences of prose and nobody hovers to read that.
            // Detail that needs a paragraph belongs in Settings or the menu.
            XCTAssertLessThanOrEqual(tip.body.count, 120, "card body is too long to glance at: \(tip.body)")
        }
    }

    /// A toggle's card must say what it IS and what a click would DO — those are
    /// opposites, and a card reading "ON … click to turn it on" is the classic
    /// way to make the user click twice and end up where they started.
    func testToggleTipsNameTheCurrentStateAndTheOppositeAction() {
        let cases: [(on: HoverCard, off: HoverCard)] = [
            (.thinking(isOn: true), .thinking(isOn: false)),
            (.tools(isOn: true, workspace: nil), .tools(isOn: false, workspace: nil)),
            (.mcp(isOn: true), .mcp(isOn: false)),
        ]
        for (on, off) in cases {
            XCTAssertEqual(on.title, off.title, "the state is not part of the name")
            XCTAssertEqual(on.state?.text, "ON")
            XCTAssertEqual(off.state?.text, "OFF")
            XCTAssertTrue(on.body.lowercased().contains("turn it off"), "on-state card must offer OFF: \(on.body)")
            XCTAssertTrue(off.body.lowercased().contains("turn it on"), "off-state card must offer ON: \(off.body)")
        }
    }

    /// Same reason the old `.help` strings named it: secondary-click is the only
    /// way into the per-tool switches and the Marketplace since click became the
    /// toggle, and nothing on screen announces it.
    func testToolsAndMcpTipsNameTheRightClickMenu() {
        for tip in [HoverCard.tools(isOn: true, workspace: nil), .mcp(isOn: true)] {
            XCTAssertTrue(tip.body.lowercased().contains("right-click"),
                          "the secondary-click menu is undiscoverable unless the card names it: \(tip.body)")
        }
    }

    /// Same rule for the brain disc since its right-click grew the
    /// reasoning-effort picker.
    func testThinkingTipNamesTheRightClickMenu() {
        for tip in [HoverCard.thinking(isOn: true), .thinking(isOn: false)] {
            XCTAssertTrue(tip.body.lowercased().contains("right-click"),
                          "the effort picker is undiscoverable unless the card names it: \(tip.body)")
        }
    }

    /// The workspace is what every file and shell call resolves against, and it
    /// is otherwise two clicks away inside the menu.
    func testToolsTipNamesTheWorkspaceOrSaysItIsUnset() {
        XCTAssertEqual(HoverCard.tools(isOn: true, workspace: "/Users/x/proj").detail,
                       "Workspace: /Users/x/proj")
        let unset = try! XCTUnwrap(HoverCard.tools(isOn: true, workspace: nil).detail)
        XCTAssertTrue(unset.lowercased().contains("not set"), unset)
    }

    /// Offering audio on a model that can't hear it is the dead-control class the
    /// media presets exist to avoid — the menu row is gated, so the card is too.
    func testAttachmentTipMentionsAudioOnlyWhenTheModelCanHearIt() {
        XCTAssertTrue(HoverCard.attachments(audioSupported: true).body.lowercased().contains("audio"))
        XCTAssertFalse(HoverCard.attachments(audioSupported: false).body.lowercased().contains("audio"))
    }

    /// Same dead-control class as audio, for video (Qwen3-VL-family only).
    func testAttachmentTipMentionsVideoOnlyWhenTheModelCanSeeIt() {
        XCTAssertTrue(HoverCard.attachments(audioSupported: false, videoSupported: true).body.lowercased().contains("video"))
        XCTAssertFalse(HoverCard.attachments(audioSupported: false, videoSupported: false).body.lowercased().contains("video"))
        // Both together — neither offer crowds out the other.
        let both = HoverCard.attachments(audioSupported: true, videoSupported: true).body.lowercased()
        XCTAssertTrue(both.contains("audio") && both.contains("video"))
    }

    /// A card that appears the instant the pointer crosses a disc flashes five
    /// times on the way to Send.
    func testHoverDelayIsLongEnoughToSurviveAPassingPointer() {
        XCTAssertGreaterThanOrEqual(HoverCard.hoverDelay, 0.3)
        XCTAssertLessThanOrEqual(HoverCard.hoverDelay, 0.8)
    }

    // MARK: - Locked by an agent

    /// A locked control still shows its state (that's what the disc's colour is
    /// saying), but the body must name who decided it and where
    /// to change it — offering "click to turn it on" on a control that can't be
    /// clicked is the dead-offer class.
    func testLockedTipsNameTheAgentAndWhereToChangeIt() {
        for tip in lockedTips {
            XCTAssertTrue(tip.body.contains("Chef"), "a locked card must name the agent: \(tip.body)")
            XCTAssertTrue(tip.body.lowercased().contains("agent"), tip.body)
            XCTAssertFalse(tip.body.lowercased().contains("click to turn it"),
                           "a locked control can't be toggled — don't offer it: \(tip.body)")
        }
    }

    func testLockedTipsStillSayWhetherTheControlIsOnOrOff() {
        XCTAssertTrue(HoverCard.thinking(isOn: true, lockedBy: "Chef").state?.isOn == true)
        XCTAssertTrue(HoverCard.mcp(isOn: false, lockedBy: "Chef").state?.isOn == false)
    }

    /// The right-click menu is gone while locked (there is nothing to configure
    /// from here), so the card must stop advertising it.
    func testLockedToolsAndMcpTipsDoNotAdvertiseTheRightClickMenu() {
        for tip in [HoverCard.tools(isOn: true, workspace: nil, lockedBy: "Chef"),
                    .mcp(isOn: true, lockedBy: "Chef")] {
            XCTAssertFalse(tip.body.lowercased().contains("right-click"), tip.body)
        }
    }

    /// The workspace comes from the agent while one is selected, but it's still
    /// what every file and shell call resolves against — keep naming it.
    func testLockedToolsTipStillNamesTheWorkspace() {
        XCTAssertEqual(HoverCard.tools(isOn: true, workspace: "/w", lockedBy: "Chef").detail,
                       "Workspace: /w")
    }
}
