import XCTest
import MCP
@testable import MLXCore

/// The MCP tool list sits near the top of every prompt; it must be the same
/// bytes on every launch or the server's prefix cache never hits.
final class MCPToolListStabilityTests: XCTestCase {

    private func tool(_ name: String) -> Tool {
        Tool(name: name, description: "d", inputSchema: .object([
            "type": .string("object"),
            "properties": .object([
                "zeta": .object(["type": .string("string")]),
                "alpha": .object(["type": .string("number")]),
                "mid": .object(["type": .string("boolean")]),
            ]),
            "required": .array([.string("alpha")]),
        ]))
    }

    func testServerOrderDoesNotChangeTheList() throws {
        let a = (id: "time-date", tools: [tool("now"), tool("zone")])
        let b = (id: "genoffice", tools: [tool("doc")])
        let c = (id: "web-search", tools: [tool("search")])
        let one = try XCTUnwrap(MCPManager.toolDefinitionsJSON(servers: [a, b, c]))
        let two = try XCTUnwrap(MCPManager.toolDefinitionsJSON(servers: [c, a, b]))
        XCTAssertEqual(one, two)
        let g = try XCTUnwrap(one.range(of: "genoffice__doc"))
        let t = try XCTUnwrap(one.range(of: "time-date__now"))
        let w = try XCTUnwrap(one.range(of: "web-search__search"))
        XCTAssertTrue(g.lowerBound < t.lowerBound && t.lowerBound < w.lowerBound, "servers sorted by id")
        let n = try XCTUnwrap(one.range(of: "time-date__now"))
        let z = try XCTUnwrap(one.range(of: "time-date__zone"))
        XCTAssertTrue(n.lowerBound < z.lowerBound, "a server's own tool order is kept")
    }

    func testSchemaKeysAreSorted() throws {
        let json = try XCTUnwrap(MCPManager.toolDefinitionsJSON(servers: [(id: "s", tools: [tool("t")])]))
        let alpha = try XCTUnwrap(json.range(of: "\"alpha\""))
        let mid = try XCTUnwrap(json.range(of: "\"mid\""))
        let zeta = try XCTUnwrap(json.range(of: "\"zeta\""))
        XCTAssertTrue(alpha.lowerBound < mid.lowerBound && mid.lowerBound < zeta.lowerBound)
        // Repeated encodes give the same bytes.
        for _ in 0..<20 {
            XCTAssertEqual(MCPManager.toolDefinitionsJSON(servers: [(id: "s", tools: [tool("t")])]), json)
        }
    }

    func testNoToolsMeansNoList() {
        XCTAssertNil(MCPManager.toolDefinitionsJSON(servers: []))
        XCTAssertNil(MCPManager.toolDefinitionsJSON(servers: [(id: "s", tools: [])]))
    }
}
