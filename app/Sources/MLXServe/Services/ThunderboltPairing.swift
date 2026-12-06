import AppKit

/// The Cluster page's Thunderbolt buttons. Pairing gives the cable its address through
/// `ThunderboltAddressJob` (the first time, behind one password prompt), sets the role, and
/// restarts the server when this Mac leads; the Mac that joins dials the leader's end of the
/// cable, so it needs no name.
@MainActor
enum ThunderboltPairing {
    /// This Mac leads a pair that runs `model` (a path from the library).
    static func lead(model: String, appState: AppState, ports: [RdmaPort]) async -> String? {
        if let err = await giveAddress(.host, device: "", ports: ports, appState: appState) { return err }
        var o = appState.serverOptions
        o.clusterRole = .host
        o.clusterDevice = ""
        o.clusterCoordinator = ""
        o.clusterModelPath = model
        appState.serverOptions = o
        restartServer(appState)
        return nil
    }

    /// This Mac joins the Mac that leads at the other end of the cable; a Mac that led
    /// restarts its server without the pair.
    static func join(appState: AppState, ports: [RdmaPort]) async -> String? {
        if let err = await giveAddress(.worker, device: "", ports: ports, appState: appState) { return err }
        let led = appState.serverOptions.clusterRole == .host
        var o = appState.serverOptions
        o.clusterRole = .worker
        o.clusterDevice = ""
        o.clusterCoordinator = ""
        appState.serverOptions = o
        if led { restartServer(appState) }
        return nil
    }

    /// The addresses a restart took away, for the role this Mac already has.
    static func reconnect(_ role: ClusterRole, appState: AppState, ports: [RdmaPort]) async -> String? {
        if let err = await giveAddress(role, device: appState.serverOptions.clusterDevice, ports: ports, appState: appState) { return err }
        if role == .host { restartServer(appState) }
        return nil
    }

    static func unpair(appState: AppState) {
        let led = appState.serverOptions.clusterRole == .host
        appState.serverOptions.clusterRole = .off
        _ = ThunderboltAddressJob.apply(.off)
        if led { restartServer(appState) }
    }

    /// True while a pairing click waits for the addresses: the background sync would write the old role back.
    private(set) static var waiting = false

    /// Takes the one wait pairing allows. A second would write the other role into the same file, and its
    /// timeout would put back the line the first one replaced.
    static func claimWait() -> Bool {
        if waiting { return false }
        waiting = true
        return true
    }

    static func endWait() { waiting = false }

    /// Sets the role on the cables `device` names (the first with one in when it names none) and waits for
    /// the job to give each port its address: the server listens on the first as soon as it restarts. launchd
    /// runs the job at most every 10 s, so this can take that long; on failure the cables go back to the app's role.
    private static func giveAddress(_ role: ClusterRole, device: String, ports: [RdmaPort], appState: AppState) async -> String? {
        guard !ClusterSetup.devices(device, ports: { ports }).isEmpty else { return L10n.text("Connect the Thunderbolt cable first.") }
        guard claimWait() else { return L10n.text("Another pairing is still waiting for its cable address. Try again when it is done.") }
        defer { endWait() }
        let before = ThunderboltAddressJob.line
        if let err = ThunderboltAddressJob.apply(role, devices: ClusterSetup.chosen(device)) { return err }
        for _ in 0..<120 {
            let now = await Task.detached { ClusterSetup.ports() }.value
            if ClusterSetup.addressed(role, devices: ClusterSetup.devices(device, ports: { now })) { return nil }
            try? await Task.sleep(for: .milliseconds(250))
        }
        // The job read the line it had before, so that line goes back as it was.
        if let before {
            try? before.write(toFile: ThunderboltAddressJob.roleFile, atomically: false, encoding: .utf8)
        } else {
            let o = appState.serverOptions
            _ = ThunderboltAddressJob.apply(o.clusterRole, devices: ClusterSetup.chosen(o.clusterDevice), prompt: false)
        }
        return L10n.text("The cable did not get its address. Unplug it, plug it back into a Thunderbolt 5 port and try again.")
    }

    /// The leader's server again, waiting for the worker to join.
    static func restartLeader(_ appState: AppState) {
        restartServer(appState)
    }

    private static func restartServer(_ appState: AppState) {
        appState.server.stop()
        appState.startServer(loadingSelection: false)
    }
}

/// Where a pair's model is and who the other Mac is, from what the app already knows.
enum PairLookup {
    /// Whether this Mac's library holds a model of that folder name (the pair finds it by name).
    static func has(_ name: String, in models: [LocalModel]) -> Bool {
        !name.isEmpty && models.contains { ($0.path as NSString).lastPathComponent == name }
    }

    /// The Mac on the other end of the cable, as the network lists it: the one reached over the
    /// cable's subnet, else the paired worker by name, else the only other Mac that reports memory.
    static func otherMac(_ peers: [String: LanPeer], workerName: String) -> (name: String, peer: LanPeer)? {
        if let p = peers.first(where: { $0.value.url?.host.map(ClusterSetup.linkAddresses.contains) == true }) { return (p.key, p.value) }
        if !workerName.isEmpty, let p = peers.first(where: { StoryboardCluster.sameMachine($0.key, workerName) }) { return (p.key, p.value) }
        let macs = peers.filter { $0.value.kind.os == "macos" && $0.value.freeBytes > 0 }
        return macs.count == 1 ? (macs.first!.key, macs.first!.value) : nil
    }
}

/// While this Mac has no pair, watches for a Mac on the network that leads one and waits:
/// with a Thunderbolt cable in, MLX Serve comes forward and asks to join it, once per leader.
@MainActor
final class PairInvites {
    private var asked: Set<String> = []
    private var loop: Task<Void, Never>?

    func start(appState: AppState) {
        loop = Task { [weak self, weak appState] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(10))
                guard let self, let appState else { return }
                await self.check(appState)
            }
        }
    }

    /// The leader to ask about: one still waiting that was not asked about while it waited.
    nonisolated static func next(waiting: Set<String>, asked: inout Set<String>) -> String? {
        asked.formIntersection(waiting)
        return waiting.subtracting(asked).sorted().first
    }

    private func check(_ appState: AppState) async {
        if !ThunderboltPairing.waiting {
            ThunderboltAddressJob.sync(appState.serverOptions.clusterRole, devices: ClusterSetup.chosen(appState.serverOptions.clusterDevice))
        }
        if appState.serverOptions.clusterRole == .host {
            await appState.server.refreshPairState()
            // The worker left (its Mac restarted or unpaired): only a fresh server takes one again.
            if appState.server.cluster?.workerGone == true { ThunderboltPairing.restartLeader(appState) }
            return
        }
        guard appState.serverOptions.clusterRole == .off else { asked.removeAll(); return }
        await appState.server.refreshPairState()
        let waiting = Set(appState.server.lanPeers.filter(\.value.waitsForPartner).keys)
        guard let leader = Self.next(waiting: waiting, asked: &asked) else { return }
        let ports = await Task.detached { ClusterSetup.ports() }.value
        guard ports.contains(where: \.active) else { return }
        asked.insert(leader)

        NSApplication.shared.activate(ignoringOtherApps: true)
        let model = appState.server.lanPeers[leader]?.leads ?? ""
        guard PairLookup.has(model, in: appState.localModels) else {
            let missing = NSAlert()
            missing.messageText = L10n.format("%@ wants to pair over Thunderbolt", leader)
            missing.informativeText = L10n.format("It runs %@, which this Mac doesn't have. Download the same model here, then join from Settings ▸ Cluster.", model)
            missing.runModal()
            return
        }
        let alert = NSAlert()
        alert.messageText = L10n.format("%@ wants to pair over Thunderbolt", leader)
        alert.informativeText = L10n.format("Join it, and the two Macs run %@ together.", model)
        alert.addButton(withTitle: L10n.text("Join"))
        alert.addButton(withTitle: L10n.text("Not now"))
        guard alert.runModal() == .alertFirstButtonReturn, appState.serverOptions.clusterRole == .off else { return }
        if let err = await ThunderboltPairing.join(appState: appState, ports: ports) {
            let failed = NSAlert()
            failed.messageText = L10n.text("Could not join")
            failed.informativeText = err
            failed.runModal()
        }
    }
}
