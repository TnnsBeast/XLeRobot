// The Mac bridge (python -m xlerobot_rl.vr.teleop): its settings, starting
// and stopping it, its live status, and commands to it.

import Foundation

enum RobotChoice: String, CaseIterable, Identifiable {
    case simulator, xlerobot2Wheels, xlerobot
    var id: String { rawValue }
    var title: String {
        switch self {
        case .simulator: "Simulator"
        case .xlerobot: "XLeRobot, 3 wheels"
        case .xlerobot2Wheels: "XLeRobot, 2 wheels"
        }
    }
    var robotType: String {
        switch self {
        case .simulator: "xlerobot_playground"
        case .xlerobot: "xlerobot"
        case .xlerobot2Wheels: "xlerobot_2wheels"
        }
    }
    var isReal: Bool { self != .simulator }
}

/// The choices on the Teleop and Robot setup pages, kept between launches.
@MainActor @Observable final class BridgeSettings {
    private let defaults: UserDefaults

    var robot: RobotChoice { didSet { defaults.set(robot.rawValue, forKey: "robot") } }
    var scene: String { didSet { defaults.set(scene, forKey: "scene") } }
    var startIn3D: Bool { didSet { defaults.set(startIn3D, forKey: "startIn3D") } }
    var showSimulatorWindow: Bool { didSet { defaults.set(showSimulatorWindow, forKey: "showSimulatorWindow") } }
    var headTracking: Bool { didSet { defaults.set(headTracking, forKey: "headTracking") } }
    var recordDataset: Bool { didSet { defaults.set(recordDataset, forKey: "recordDataset") } }
    var datasetName: String { didSet { defaults.set(datasetName, forKey: "datasetName") } }
    var task: String { didSet { defaults.set(task, forKey: "task") } }
    var blurBackground: Bool { didSet { defaults.set(blurBackground, forKey: "blurBackground") } }
    var demoCamera: String { didSet { defaults.set(demoCamera, forKey: "demoCamera") } }
    // Real robot
    var port1: String { didSet { defaults.set(port1, forKey: "port1") } }
    var port2: String { didSet { defaults.set(port2, forKey: "port2") } }
    var headCamera: String { didSet { defaults.set(headCamera, forKey: "headCamera") } }
    var leftWristCamera: String { didSet { defaults.set(leftWristCamera, forKey: "leftWristCamera") } }
    var rightWristCamera: String { didSet { defaults.set(rightWristCamera, forKey: "rightWristCamera") } }
    var useTableHeight: Bool { didSet { defaults.set(useTableHeight, forKey: "useTableHeight") } }
    var tableHeight: Double { didSet { defaults.set(tableHeight, forKey: "tableHeight") } }
    var maxStepDegrees: Double { didSet { defaults.set(maxStepDegrees, forKey: "maxStepDegrees") } }
    /// The two-wheel robot's wheel servos are plugged in. Off runs only the arms and head.
    var wheels: Bool { didSet { defaults.set(wheels, forKey: "wheels") } }

    /// True when the two-wheel robot runs without its wheels.
    var armsOnly: Bool { robot == .xlerobot2Wheels && !wheels }
    var robotTitle: String { armsOnly ? "XLeRobot, arms and head only" : robot.title }

    /// persist false keeps changes out of the saved settings (for tests).
    init(persist: Bool = true) {
        defaults = persist ? .standard : UserDefaults(suiteName: "XLeRobotControl.scratch") ?? .standard
        let d = UserDefaults.standard
        robot = RobotChoice(rawValue: d.string(forKey: "robot") ?? "") ?? .simulator
        scene = d.string(forKey: "scene") ?? "tidy"
        startIn3D = d.object(forKey: "startIn3D") as? Bool ?? true
        showSimulatorWindow = d.object(forKey: "showSimulatorWindow") as? Bool ?? true
        headTracking = d.bool(forKey: "headTracking")
        recordDataset = d.bool(forKey: "recordDataset")
        datasetName = d.string(forKey: "datasetName") ?? "tidy_cubes"
        task = d.string(forKey: "task") ?? "Put the cubes in the bin"
        blurBackground = d.object(forKey: "blurBackground") as? Bool ?? true
        demoCamera = d.string(forKey: "demoCamera") ?? "0"
        port1 = d.string(forKey: "port1") ?? ""
        port2 = d.string(forKey: "port2") ?? ""
        headCamera = d.string(forKey: "headCamera") ?? ""
        leftWristCamera = d.string(forKey: "leftWristCamera") ?? ""
        rightWristCamera = d.string(forKey: "rightWristCamera") ?? ""
        useTableHeight = d.object(forKey: "useTableHeight") as? Bool ?? true
        tableHeight = d.object(forKey: "tableHeight") as? Double ?? 0.75
        maxStepDegrees = d.object(forKey: "maxStepDegrees") as? Double ?? 5
        wheels = d.object(forKey: "wheels") as? Bool ?? true
    }

    /// The motor bus settings LeRobot needs for a real robot.
    var robotConfig: [String: Any] {
        var config: [String: Any] = ["id": Workspace.robotID, "port1": port1, "port2": port2, "use_degrees": true]
        if maxStepDegrees > 0 { config["max_relative_target"] = maxStepDegrees }
        if armsOnly { config["wheels"] = false }
        return config
    }

    var cameraConfig: [String: Int] {
        var cameras: [String: Int] = [:]
        for (name, value) in [("head", headCamera), ("left_wrist", leftWristCamera), ("right_wrist", rightWristCamera)] {
            if let index = Int(value.trimmingCharacters(in: .whitespaces)) { cameras[name] = index }
        }
        return cameras
    }

    /// What's missing before the bridge can start, or nil.
    var problem: String? {
        if robot.isReal && (port1.isEmpty || port2.isEmpty) {
            return "Choose the robot's two motor ports on the Robot setup page."
        }
        if recordDataset && datasetName.trimmingCharacters(in: .whitespaces).isEmpty {
            return "Name the dataset, or turn recording off."
        }
        return nil
    }

    func arguments() -> [String] {
        var arguments = ["--robot-type", robot.robotType]
        if robot.isReal {
            arguments += ["--robot-kwargs", json(robotConfig)]
            if !cameraConfig.isEmpty { arguments += ["--cameras", json(cameraConfig)] }
            if useTableHeight { arguments += ["--table-height", String(format: "%.3f", tableHeight)] }
        } else {
            arguments += ["--scene", scene]
            if showSimulatorWindow { arguments.append("--viewer") }
        }
        if startIn3D { arguments += ["--view", "3d"] }
        if headTracking { arguments.append("--head-tracking") }
        let name = datasetName.trimmingCharacters(in: .whitespaces)
        if recordDataset && !name.isEmpty {
            arguments += ["--record", name, "--task", task]
            if FileManager.default.fileExists(atPath: Workspace.datasets.appendingPathComponent(name).path) {
                arguments.append("--resume")  // add episodes to it
            }
        }
        if !blurBackground { arguments.append("--demo-keep-background") }
        if !demoCamera.isEmpty { arguments += ["--demo-camera", demoCamera] }
        return arguments
    }
}

func json(_ object: Any) -> String {
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else { return "{}" }
    return String(decoding: data, as: UTF8.self)
}

/// The bridge's '@status' line (see monitor_status in teleop.py).
struct BridgeStatus: Decodable, Equatable {
    struct Arm: Decodable, Equatable {
        var engaged = false
        var tracked = false
        var gripper = 0.0
        var error_mm = 0.0
        var limited = false
        var manual: Bool?  // the Mac's keyboard or controller is moving it
    }

    struct Options: Decodable, Equatable {
        var view: String?
        var mapping: String?
        var size: Double?
        var head_tracking: Bool?
        var gripper_mode: String?
    }

    struct Recording: Decodable, Equatable {
        var enabled = false
        var active = false
        var busy = false
        var seconds = 0.0
        var episode = 0
        var saved = 0
        var task = ""
    }

    struct Demo: Decodable, Equatable {
        var active = false
        var seconds = 0.0
        var saving = false
    }

    struct App: Decodable, Equatable {
        var app: String?
        var version: String?
        var device: String?
        var simulated_hands: Bool?
    }

    var robot = ""
    var simulated = true
    var port = 8765
    var addresses: [String] = []
    var connected = false
    var peer: String?
    var app: App?
    var fps = 0.0
    var arms: [String: Arm] = [:]
    var options = Options()
    var recording = Recording()
    var demo = Demo()

    var is3D: Bool { options.view == "3d" }
}

struct Toast: Identifiable, Equatable {
    let id = UUID()
    let text: String
    let level: String
}

@MainActor @Observable final class BridgeController {
    enum Phase: Equatable { case stopped, starting, running, stopping }

    private(set) var phase: Phase = .stopped
    private(set) var status: BridgeStatus?
    private(set) var problem: String?
    private(set) var toast: Toast?
    private(set) var startedAt: Date?
    private var runner: LineProcess?
    private let log: LogStore
    /// Added to the bridge's command line (the self-test runs it offline).
    var extraArguments: [String] = []
    /// Keys pressed in the simulator window (name, down), and its focus, for Mac control.
    var onKey: ((String, Bool) -> Void)?
    var onViewerFocus: ((Bool) -> Void)?

    init(log: LogStore) { self.log = log }

    /// Sets the state directly, for --snapshot pictures.
    func preview(phase: Phase, status: BridgeStatus?, toast: Toast? = nil) {
        self.phase = phase
        self.status = status
        self.toast = toast
    }

    var isActive: Bool { phase != .stopped }

    func start(_ settings: BridgeSettings) {
        guard phase == .stopped else { return }
        if let issue = Workspace.problems().first ?? settings.problem {
            problem = issue
            return
        }
        problem = nil
        status = nil
        let arguments = ["-u", "-m", "xlerobot_rl.vr.teleop"] + settings.arguments() + ["--status-lines", "--control-stdin"]
            + extraArguments
        log.add("$ python " + arguments.joined(separator: " "), source: "bridge")
        let runner = LineProcess(Workspace.python, arguments,
                                 onLine: { [weak self] line in self?.handle(line) },
                                 onExit: { [weak self] status in self?.exited(status) })
        do {
            try runner.start()
            self.runner = runner
            phase = .starting
            startedAt = Date()
        } catch {
            problem = "Couldn't start the bridge: \(error.localizedDescription)"
        }
    }

    /// Asks the bridge to stop the way Ctrl+C does, so a demo video is saved
    /// and a real robot's arms go back to their start pose first.
    func stop() {
        guard let runner, phase == .starting || phase == .running else { return }
        phase = .stopping
        runner.interrupt()
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(150))  // long enough to save a demo video
            if let self, self.runner === runner, runner.isRunning {
                self.log.add("The bridge didn't stop; ending it.", source: "bridge")
                runner.terminate()
            }
        }
    }

    /// Sends a command, in the same form the headset app sends them.
    func send(_ action: String, _ extra: [String: Any] = [:]) {
        runner?.send(json(["action": action].merging(extra) { $1 }))
    }

    func set(_ key: String, _ value: Any) { send("set", ["key": key, "value": value]) }

    /// Keyboard or game controller input (see ManualControl).
    func sendJog(_ message: [String: Any]) { runner?.send(json(message)) }

    func dismissToast() { toast = nil }

    /// Handles a line as if the bridge had printed it (the self-test uses it).
    func inject(_ line: String) { handle(line) }

    private func handle(_ line: String) {
        if line.hasPrefix("@key ") {
            let parts = line.split(separator: " ")
            if parts.count == 3 { onKey?(String(parts[2]), parts[1] == "down") }
            return
        }
        if line.hasPrefix("@viewer ") {
            onViewerFocus?(line.hasSuffix("focus"))
            return
        }
        if line.hasPrefix("@status "), let data = line.dropFirst(8).data(using: .utf8),
           let status = try? JSONDecoder().decode(BridgeStatus.self, from: data) {
            self.status = status
            if phase == .starting { phase = .running }
            return
        }
        if line.hasPrefix("@toast "), let data = line.dropFirst(7).data(using: .utf8),
           let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let text = object["text"] as? String {
            let toast = Toast(text: text, level: object["level"] as? String ?? "info")
            self.toast = toast
            Task { @MainActor [weak self] in
                try? await Task.sleep(for: .seconds(5))
                if self?.toast == toast { self?.toast = nil }
            }
            return
        }
        log.add(line, source: "bridge")
        if line.contains("aren't calibrated yet") {
            problem = "The robot's motors aren't calibrated yet. Calibrate them on the Robot setup page (step 2), then start again."
        } else if line.contains("is in use, probably by another bridge") {
            problem = "Another bridge is already running. Stop it (Ctrl+C in its terminal), then start again."
        } else if line.hasPrefix("Traceback") || line.contains("Error:") && phase == .starting {
            problem = "The bridge hit an error. The Log page has the details."
        }
    }

    private func exited(_ code: Int32) {
        let wasStopping = phase == .stopping
        phase = .stopped
        status = nil
        runner = nil
        startedAt = nil
        log.add("The bridge stopped" + (code == 0 || wasStopping ? "." : " (exit code \(code))."), source: "bridge")
        if !wasStopping && code != 0 && problem == nil {
            problem = "The bridge stopped unexpectedly. The Log page has the details."
        }
    }
}
