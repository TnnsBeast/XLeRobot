// The Vision Pro side: which headsets are paired and reachable, installing
// the XLeTeleop app on one, and opening the app.

import Foundation

struct Headset: Identifiable, Hashable {
    enum Reach: String { case connected, available, away }

    let id: String
    let name: String
    let udid: String
    let os: String
    let reach: Reach
    let transport: String?

    var reachText: String {
        switch reach {
        case .connected: "Connected" + (transport == "wired" ? " by cable" : "")
        case .available: transport == "wired" ? "Ready, by cable" : "Ready, over Wi-Fi"
        case .away: "Not nearby"
        }
    }
}

@MainActor @Observable final class HeadsetController {
    private(set) var headsets: [Headset] = []
    private(set) var refreshing = false
    private(set) var busy: String?  // what's running now, such as "Installing the app"
    private(set) var lastResult: String?
    var selectedID: String? { didSet { UserDefaults.standard.set(selectedID, forKey: "headset") } }
    private let log: LogStore

    init(log: LogStore) {
        self.log = log
        selectedID = UserDefaults.standard.string(forKey: "headset")
    }

    /// Sets the list directly, for --snapshot pictures.
    func preview(_ headsets: [Headset]) { self.headsets = headsets }

    var selected: Headset? {
        headsets.first { $0.id == selectedID } ?? headsets.first { $0.reach != .away } ?? headsets.first
    }

    func refresh() {
        guard !refreshing else { return }
        refreshing = true
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("xlerobot-devices-\(UUID().uuidString).json")
        let runner = LineProcess(URL(fileURLWithPath: "/usr/bin/xcrun"),
                                 ["devicectl", "list", "devices", "--json-output", file.path], directory: nil,
                                 onLine: { _ in },
                                 onExit: { [weak self] _ in
                                     self?.headsets = Self.parse(file)
                                     try? FileManager.default.removeItem(at: file)
                                     self?.refreshing = false
                                 })
        do {
            try runner.start()
            RunningTools.keep(runner)
        } catch {
            refreshing = false
        }
    }

    /// Builds, installs and opens the headset app (scripts/install_on_vision_pro.sh).
    func installApp() {
        guard busy == nil, let headset = selected else { return }
        busy = "Building and installing the app on \(headset.name)"
        lastResult = nil
        runTool(URL(fileURLWithPath: "/bin/bash"), [Workspace.installScript.path, headset.udid], source: "install",
                log: log, directory: Workspace.visionProject) { [weak self] status in
            self?.busy = nil
            self?.lastResult = status == 0
                ? "Installed and opened on \(headset.name)."
                : "The install didn't finish. The Log page has the details; the headset must be awake and unlocked."
        }
    }

    func openApp() {
        guard busy == nil, let headset = selected else { return }
        busy = "Opening the app on \(headset.name)"
        lastResult = nil
        runTool(URL(fileURLWithPath: "/usr/bin/xcrun"),
                ["devicectl", "device", "process", "launch", "--device", headset.udid, Workspace.headsetAppID],
                source: "headset", log: log, directory: nil) { [weak self] status in
            self?.busy = nil
            self?.lastResult = status == 0
                ? "XLeTeleop is open on \(headset.name)."
                : "Couldn't open the app. Put the headset on (or wake it) and try again."
        }
    }

    nonisolated private static func parse(_ file: URL) -> [Headset] {
        guard let data = try? Data(contentsOf: file),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let result = root["result"] as? [String: Any],
              let devices = result["devices"] as? [[String: Any]] else { return [] }
        return devices.compactMap { device in
            let hardware = device["hardwareProperties"] as? [String: Any] ?? [:]
            let properties = device["deviceProperties"] as? [String: Any] ?? [:]
            let connection = device["connectionProperties"] as? [String: Any] ?? [:]
            guard hardware["deviceType"] as? String == "realityDevice",
                  hardware["reality"] as? String == "physical",
                  let id = device["identifier"] as? String else { return nil }
            let tunnel = connection["tunnelState"] as? String
            let transport = connection["transportType"] as? String
            let reach: Headset.Reach = tunnel == "connected" ? .connected : (transport != nil ? .available : .away)
            let name = (properties["name"] as? String ?? "Vision Pro").replacingOccurrences(of: "\u{00a0}", with: " ")
            return Headset(id: id, name: name, udid: hardware["udid"] as? String ?? id,
                           os: properties["osVersionNumber"] as? String ?? "", reach: reach, transport: transport)
        }
        .sorted { ($0.reach == .away ? 1 : 0, $0.name) < ($1.reach == .away ? 1 : 0, $1.name) }
    }
}
