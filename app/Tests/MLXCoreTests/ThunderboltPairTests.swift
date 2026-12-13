import XCTest
@testable import MLXCore

/// The Cluster page's one-button Thunderbolt state, from the ports, the role and the server.
final class ThunderboltPairTests: XCTestCase {
    private let up = [RdmaPort(device: "rdma_en13", active: true)]
    private let down = [RdmaPort(device: "rdma_en13", active: false)]

    func testWithoutRdmaPortsPairingIsOff() {
        XCTAssertEqual(ThunderboltPair.of(ports: [], role: .off, hasAddress: false, cluster: nil, leader: nil), .off)
    }

    func testAPortWithNoCableAsksForTheCable() {
        XCTAssertEqual(ThunderboltPair.of(ports: down, role: .off, hasAddress: false, cluster: nil, leader: nil), .noCable)
    }

    /// A Mac on the network that leads a pair is offered as the one to join.
    func testACableInOffersToPairOrJoinTheLeader() {
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .off, hasAddress: false, cluster: nil, leader: nil), .ready(leader: nil))
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .off, hasAddress: false, cluster: nil, leader: "Studio"), .ready(leader: "Studio"))
    }

    /// The port's address goes with a restart; a paired Mac then needs one click to reconnect.
    func testAPairedMacWithoutItsAddressReconnects() {
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .host, hasAddress: false, cluster: nil, leader: nil), .reconnect(.host))
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .worker, hasAddress: false, cluster: nil, leader: nil), .reconnect(.worker))
    }

    func testTheLeaderNamesItsPartnerOnceItJoins() {
        var c = ClusterInfo(mode: "rows", model: "H3", joined: false, planned: false, workerReady: false, layers: 0, here: 0)
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .host, hasAddress: true, cluster: c, leader: nil), .leading(partner: nil))
        c.joined = true
        c.workerName = "M4Max.local"
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .host, hasAddress: true, cluster: c, leader: nil), .leading(partner: "M4Max"))
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .worker, hasAddress: true, cluster: nil, leader: nil), .helping)
    }

    func testOnlyALeaderStillWaitingIsOffered() {
        let body = #"{"data":[],"lan_peers":[{"name":"Studio","os":"macos","model":"Mac17,15","leads":"MiniMax-H3","joined":false},{"name":"Taken","leads":"MiniMax-H3","joined":true},{"name":"Plain","leads":""}]}"#
        let peers = APIClient.parseModelsBody(Data(body.utf8)).lanPeers
        XCTAssertEqual(peers.filter(\.value.waitsForPartner).keys.sorted(), ["Studio"])
    }

    /// The address job is a shell script launchd runs as root: it must parse and read the role file.
    func testTheAddressScriptParsesAndReadsTheRoleFile() throws {
        let script = ThunderboltAddressJob.script
        XCTAssertTrue(script.contains(ThunderboltAddressJob.roleFile))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("tb-address-\(UUID()).sh")
        try script.write(to: file, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: file) }
        let sh = Process()
        sh.executableURL = URL(fileURLWithPath: "/bin/sh")
        sh.arguments = ["-n", file.path]
        try sh.run()
        sh.waitUntilExit()
        XCTAssertEqual(sh.terminationStatus, 0, "the script does not parse")
    }

    /// launchd runs it at boot, whenever the role file changes, and every 30 s (a cable moved).
    func testTheJobRunsAtBootOnARoleChangeAndPeriodically() throws {
        let plist = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(ThunderboltAddressJob.plist.utf8), format: nil) as? [String: Any])
        XCTAssertEqual(plist["Label"] as? String, ThunderboltAddressJob.label)
        XCTAssertEqual(plist["RunAtLoad"] as? Bool, true)
        XCTAssertEqual(plist["StartInterval"] as? Int, 30)
        XCTAssertEqual(plist["WatchPaths"] as? [String], [ThunderboltAddressJob.roleFile])
        XCTAssertEqual(plist["ProgramArguments"] as? [String], ["/bin/sh", ThunderboltAddressJob.scriptPath])
    }

    /// The install line rides in AppleScript and a root shell: no quote or backslash, the role line only as base64.
    func testTheInstallCommandIsSafeInsideAppleScript() {
        let line = ThunderboltAddressJob.roleLine(.host, devices: ["rdma_en3", "\"$(reboot)\\"])
        let cmd = ThunderboltAddressJob.installCommand(line: line)
        XCTAssertFalse(cmd.contains("\""))
        XCTAssertFalse(cmd.contains("\\"))
        XCTAssertFalse(cmd.contains("reboot"))
        XCTAssertTrue(cmd.contains("launchctl bootstrap system"))
        XCTAssertTrue(cmd.contains(Data(line.utf8).base64EncodedString()))
    }

    /// The role file holds the role alone unless the app chose its ports, which an older job could not read.
    func testTheRoleFileNamesThePortsOnlyWhenTheyWereChosen() {
        XCTAssertEqual(ThunderboltAddressJob.roleLine(.host, devices: []), "host")
        XCTAssertEqual(ThunderboltAddressJob.roleLine(.worker, devices: ["rdma_en3", "rdma_en4"]), "worker rdma_en3+rdma_en4")
        XCTAssertEqual(ThunderboltAddressJob.roleLine(.off, devices: ["rdma_en3"]), "off")
    }

    /// The job's script run on stub `ibv_devinfo` and `ifconfig` with `line` in its role file: each interface's
    /// addresses after it, and every `ifconfig` call that changed one.
    private func runAddressScript(line: String, active: [String], down: [String] = [],
                                  before: [String: [String]] = [:], bridged: [String] = []) throws -> (after: [String: [String]], changes: [String], bridged: [String]) {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("tb-job-\(UUID())")
        let state = dir.appendingPathComponent("state")
        try fm.createDirectory(at: state, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let ifcs = ["en0", "en3", "en4", "en5"]
        for ifc in ifcs {
            try (before[ifc] ?? []).map { $0 + "\n" }.joined().write(to: state.appendingPathComponent(ifc), atomically: true, encoding: .utf8)
        }
        let members = state.appendingPathComponent("bridge0")
        try bridged.map { $0 + "\n" }.joined().write(to: members, atomically: true, encoding: .utf8)
        let blocks = active.map { "hca_id:\t\($0)\n\t\t\tstate:\t\t\tPORT_ACTIVE (4)\n" }
            + down.map { "hca_id:\t\($0)\n\t\t\tstate:\t\t\tPORT_DOWN (1)\n" }
        let ibv = dir.appendingPathComponent("ibv_devinfo")
        try "#!/bin/sh\ncat <<'EOF'\n\(blocks.joined())EOF\n".write(to: ibv, atomically: true, encoding: .utf8)
        let ifconfig = dir.appendingPathComponent("ifconfig")
        try """
        #!/bin/sh
        f='\(state.path)'/"$1"
        [ "$1" = -l ] && { echo \(ifcs.joined(separator: " ")); exit 0; }
        if [ "$1" = bridge0 ]; then
          if [ $# -eq 1 ]; then
            echo "bridge0: flags=8863<UP,BROADCAST,RUNNING>"
            while read -r m; do printf '\\tmember: %s flags=3<LEARNING,DISCOVER>\\n' "$m"; done < "$f"
            exit 0
          fi
          echo "$*" >> '\(dir.path)/changes'
          /usr/bin/grep -vxF "$3" "$f" > "$f.new"; mv "$f.new" "$f"
          exit 0
        fi
        if [ $# -eq 1 ]; then
          echo "$1: flags=8863<UP,BROADCAST,RUNNING>"
          while read -r a; do printf '\\tinet %s netmask 0xffffff00\\n' "$a"; done < "$f"
          exit 0
        fi
        echo "$*" >> '\(dir.path)/changes'
        case "$4" in
          -alias) /usr/bin/grep -vxF "$3" "$f" > "$f.new"; mv "$f.new" "$f" ;;
          netmask) echo "$3" >> "$f" ;;
        esac

        """.write(to: ifconfig, atomically: true, encoding: .utf8)
        for tool in [ibv, ifconfig] { try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: tool.path) }
        let role = dir.appendingPathComponent("role")
        try line.write(to: role, atomically: true, encoding: .utf8)
        let file = dir.appendingPathComponent("job.sh")
        try ThunderboltAddressJob.script(roleFile: role.path, ifconfig: ifconfig.path, ibvDevinfo: ibv.path)
            .write(to: file, atomically: true, encoding: .utf8)
        let sh = Process()
        sh.executableURL = URL(fileURLWithPath: "/bin/sh")
        sh.arguments = [file.path]
        sh.currentDirectoryURL = dir
        try sh.run()
        sh.waitUntilExit()
        XCTAssertEqual(sh.terminationStatus, 0)
        var after: [String: [String]] = [:]
        for ifc in ifcs {
            after[ifc] = try String(contentsOf: state.appendingPathComponent(ifc), encoding: .utf8).split(separator: "\n").map(String.init)
        }
        let changes = (try? String(contentsOf: dir.appendingPathComponent("changes"), encoding: .utf8)) ?? ""
        let left = try String(contentsOf: members, encoding: .utf8).split(separator: "\n").map(String.init)
        return (after, changes.split(separator: "\n").map(String.init), left)
    }

    /// Port k gets cable k's address, 10.254.(77 + k); a pair address on the wrong port moves, every other stays.
    func testTheAddressJobGivesEachNamedPortItsCablesAddress() throws {
        let after = try runAddressScript(line: "host rdma_en3+rdma_en4", active: ["rdma_en3", "rdma_en4", "rdma_en5"],
                                         before: ["en0": ["192.168.1.5"], "en4": ["10.254.77.1"]]).after
        XCTAssertEqual(after["en3"], ["10.254.77.1"])
        XCTAssertEqual(after["en4"], ["10.254.78.1"])
        XCTAssertEqual(after["en5"], [])
        XCTAssertEqual(after["en0"], ["192.168.1.5"])
    }

    /// A pair port leaves the Thunderbolt Bridge, whose TCP to it is ~100 ms a round trip; the bridge's other ports stay.
    func testTheAddressJobTakesPairPortsOutOfTheBridge() throws {
        let run = try runAddressScript(line: "host rdma_en3", active: ["rdma_en3", "rdma_en4"], bridged: ["en3", "en4", "en5"])
        XCTAssertEqual(run.bridged, ["en4", "en5"])
        XCTAssertEqual(run.changes.filter { $0.hasPrefix("bridge0") }, ["bridge0 deletem en3"])
        let again = try runAddressScript(line: "host rdma_en3", active: ["rdma_en3"], before: ["en3": ["10.254.77.1"]], bridged: ["en4"])
        XCTAssertEqual(again.changes, [])
    }

    /// With no ports named, the first port with a cable is the pair's; off takes every pair address away.
    func testTheAddressJobFallsBackToTheFirstCableAndOffClearsIt() throws {
        let worker = try runAddressScript(line: "worker", active: ["rdma_en4", "rdma_en3"]).after
        XCTAssertEqual(worker["en4"], ["10.254.77.2"])
        XCTAssertEqual(worker["en3"], [])
        let off = try runAddressScript(line: "off", active: ["rdma_en3", "rdma_en4"],
                                       before: ["en3": ["10.254.77.1"], "en4": ["10.254.78.1", "192.168.1.6"]]).after
        XCTAssertEqual(off["en3"], [])
        XCTAssertEqual(off["en4"], ["192.168.1.6"])
    }

    /// A name `ibv_devinfo` does not list as up is skipped and a `*` never globs: the cables after keep their numbers.
    func testTheAddressJobTakesOnlyPortsThatAreUp() throws {
        let after = try runAddressScript(line: "host rdma_en5+*+rdma_en4", active: ["rdma_en3", "rdma_en4"], down: ["rdma_en5"]).after
        XCTAssertEqual(after["en4"], ["10.254.79.1"])
        XCTAssertEqual(after["en3"], [])
        XCTAssertEqual(after["en5"], [])
    }

    /// A line with ports reaches only this app's job; the background sync and a failed pairing never prompt.
    func testTheRoleFileIsWrittenOnlyWhereTheJobCanReadIt() {
        let step = ThunderboltAddressJob.step
        XCTAssertEqual(step(.host, "host rdma_en3+rdma_en4", true, false, true), .install, "an older job")
        XCTAssertEqual(step(.host, "host rdma_en3+rdma_en4", true, false, false), .nothing)
        XCTAssertEqual(step(.host, "host rdma_en3+rdma_en4", true, true, false), .write)
        XCTAssertEqual(step(.host, "host", true, false, false), .write, "an older job reads the role alone")
        XCTAssertEqual(step(.off, "off", true, false, false), .write)
        XCTAssertEqual(step(.off, "off", false, false, true), .nothing, "nothing to undo")
        XCTAssertEqual(step(.worker, "worker", false, false, true), .install)
        XCTAssertEqual(step(.worker, "worker", false, false, false), .nothing)
    }

    /// The Mac at the other end is found by any cable's pair address, not by a nearby subnet.
    func testTheOtherMacIsFoundOnAnyCable() {
        let peer = { (host: String) in LanPeer(kind: .mac, leads: "", joined: false, url: URL(string: "http://\(host):8080")) }
        XCTAssertEqual(PairLookup.otherMac(["Studio": peer("10.254.78.2"), "Laptop": peer("192.168.1.9")], workerName: "")?.name, "Studio")
        XCTAssertNil(PairLookup.otherMac(["Elsewhere": peer("10.254.77.9"), "Laptop": peer("192.168.1.9")], workerName: ""))
    }

    /// A paired Mac with one of its chosen cables out has no pair; an unpaired one pairs over the cable that is in.
    func testAChosenCableOutLeavesNoPair() {
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .host, hasAddress: false, cluster: nil, leader: nil, unplugged: ["rdma_en4"]), .noCable)
        XCTAssertEqual(ThunderboltPair.of(ports: up, role: .off, hasAddress: false, cluster: nil, leader: nil, unplugged: ["rdma_en4"]), .ready(leader: nil))
    }

    /// The job runs every 30 s: with each address already right it changes nothing.
    func testTheAddressJobLeavesRightAddressesAlone() throws {
        let run = try runAddressScript(line: "host rdma_en3+rdma_en4", active: ["rdma_en3", "rdma_en4"],
                                       before: ["en3": ["10.254.77.1"], "en4": ["10.254.78.1"]])
        XCTAssertEqual(run.changes, [])
        XCTAssertEqual(run.after["en4"], ["10.254.78.1"])
    }

    /// One dialog per leader while it waits; a leader that stops waiting and waits again asks again.
    func testEachWaitingLeaderIsAskedAboutOnce() {
        var asked: Set<String> = []
        XCTAssertEqual(PairInvites.next(waiting: ["Studio"], asked: &asked), "Studio")
        asked.insert("Studio")
        XCTAssertNil(PairInvites.next(waiting: ["Studio"], asked: &asked))
        XCTAssertNil(PairInvites.next(waiting: [], asked: &asked))
        XCTAssertEqual(PairInvites.next(waiting: ["Studio"], asked: &asked), "Studio")
    }

    /// Layers follow free memory, experts split in half, a video model sits whole on both.
    func testThePairPlanSharesTheModelTheWayTheServerSplitsIt() {
        let gb: Int64 = 1 << 30
        let layers = PairPlan.share(bytes: 300 * gb, video: false, mode: .pipeline, freeHere: 200 * gb, freeThere: 100 * gb)
        XCTAssertEqual(layers.here, 200 * gb)
        XCTAssertEqual(layers.there, 100 * gb)
        XCTAssertEqual(PairPlan.share(bytes: 80 * gb, video: false, mode: .tensor, freeHere: 200 * gb, freeThere: 100 * gb).there, 40 * gb)
        XCTAssertEqual(PairPlan.share(bytes: 30 * gb, video: true, mode: .pipeline, freeHere: 200 * gb, freeThere: 100 * gb).there, 30 * gb)
        XCTAssertEqual(PairPlan.fit(bytes: 80 * gb, freeHere: 200 * gb, freeThere: nil), .alone)
        XCTAssertEqual(PairPlan.fit(bytes: 250 * gb, freeHere: 200 * gb, freeThere: 100 * gb), .needsBoth)
        XCTAssertEqual(PairPlan.fit(bytes: 290 * gb, freeHere: 200 * gb, freeThere: 50 * gb), .tooBig)
    }

    /// The leader reports whether the worker has the pair's model.
    func testTheLeaderReportsWhetherTheWorkerHasTheModel() {
        let c = ClusterInfo.parse(["cluster": ["mode": "pipeline", "model": "Flash", "joined": true, "worker_model": "missing"]])
        XCTAssertEqual(c?.workerModel, "missing")
        XCTAssertEqual(ClusterInfo.parse(["cluster": ["joined": false, "worker_gone": true]])?.workerGone, true)
    }
}
