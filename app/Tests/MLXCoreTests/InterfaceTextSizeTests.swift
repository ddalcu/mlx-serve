import XCTest
@testable import MLXCore

/// Settings ▸ Interface ▸ Interface Text Size: one factor over the whole `AppType` ladder.
final class InterfaceTextSizeTests: XCTestCase {

    override func tearDown() {
        InterfaceTextScale.shared.size = .medium
        super.tearDown()
    }

    func testDefaultLeavesTheLadderAsShipped() {
        for step in AppType.table {
            XCTAssertEqual(AppType.scaled(step.pointSize, by: .medium), step.pointSize)
        }
    }

    func testEverySizeKeepsEveryStepWholeAndAboveTheFloorAndInOrder() {
        for step in AppType.table {
            let sizes = InterfaceTextSize.allCases.map { AppType.scaled(step.pointSize, by: $0) }
            for s in sizes { XCTAssertTrue(AppType.isLegal(s), "\(step.style) at \(s)") }
            XCTAssertEqual(sizes, sizes.sorted(), "\(step.style) must not shrink as the size grows")
        }
        XCTAssertGreaterThan(AppType.scaled(13, by: .large), 13)
        XCTAssertLessThan(AppType.scaled(13, by: .small), 13)
    }

    func testEveryFontTheAppAsksForFollowsTheSetting() {
        InterfaceTextScale.shared.size = .xlarge
        XCTAssertEqual(AppType.pointSize(for: .body), AppType.scaled(13, by: .xlarge))
        XCTAssertGreaterThan(AppType.system(.body).pointSize, 13)
    }

    func testTheChoiceIsStoredAndAnUnknownValueReadsAsDefault() {
        let defaults = UserDefaults(suiteName: "InterfaceTextSizeTests")!
        defer { defaults.removePersistentDomain(forName: "InterfaceTextSizeTests") }
        defaults.set("huge", forKey: InterfacePrefKey.interfaceTextSize)
        XCTAssertEqual(InterfaceTextScale(defaults: defaults).size, .medium)
        InterfaceTextScale(defaults: defaults).size = .large
        XCTAssertEqual(InterfaceTextScale(defaults: defaults).size, .large)
    }

    /// A column sized for its text (the sidebar's GPU/ANE/MEM labels) grows with the text, or the label wraps.
    func testAFixedWidthColumnGrowsWithTheText() {
        XCTAssertEqual(InterfaceTextScale.shared.width(28), 28)
        InterfaceTextScale.shared.size = .xlarge
        XCTAssertGreaterThan(InterfaceTextScale.shared.width(28), 28)
    }
}
