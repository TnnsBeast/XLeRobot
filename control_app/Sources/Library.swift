// Saved demo videos (workspace.nosync/demos/<time>/) and the real robot's
// setup tools.

import AppKit
import AVFoundation
import Foundation

struct Demo: Identifiable, Hashable {
    let id: String  // the folder name, the time it was recorded
    let folder: URL
    let date: Date
    var video: URL { folder.appendingPathComponent("demo.mp4") }
    var views: URL { folder.appendingPathComponent("views") }
    var hasVideo: Bool { FileManager.default.fileExists(atPath: video.path) }
    var hasViews: Bool { FileManager.default.fileExists(atPath: views.path) }
    var hasCamera: Bool { FileManager.default.fileExists(atPath: folder.appendingPathComponent("camera.mov").path) }
}

@MainActor @Observable final class DemoLibrary {
    private(set) var demos: [Demo] = []
    private(set) var thumbnails: [String: NSImage] = [:]
    private(set) var durations: [String: Double] = [:]
    private(set) var rebuilding: Set<String> = []
    private let log: LogStore

    init(log: LogStore) { self.log = log }

    func reload() {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let folders = (try? FileManager.default.contentsOfDirectory(at: Workspace.demos, includingPropertiesForKeys: nil)) ?? []
        demos = folders.compactMap { folder in
            guard let date = formatter.date(from: folder.lastPathComponent) else { return nil }
            return Demo(id: folder.lastPathComponent, folder: folder, date: date)
        }
        .filter(\.hasVideo)
        .sorted { $0.date > $1.date }
        for demo in demos where thumbnails[demo.id] == nil {
            Task { await load(demo) }
        }
    }

    private func load(_ demo: Demo) async {
        let asset = AVURLAsset(url: demo.video)
        if let duration = try? await asset.load(.duration) { durations[demo.id] = duration.seconds }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.maximumSize = CGSize(width: 720, height: 270)
        generator.appliesPreferredTrackTransform = true
        if let (image, _) = try? await generator.image(at: CMTime(seconds: 3, preferredTimescale: 600)) {
            thumbnails[demo.id] = NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
        }
    }

    func play(_ demo: Demo) { NSWorkspace.shared.open(demo.video) }
    func reveal(_ demo: Demo) { NSWorkspace.shared.activateFileViewerSelecting([demo.video]) }
    func openViews(_ demo: Demo) { NSWorkspace.shared.open(demo.views) }

    /// Puts the demo together again with the current timing fixes and blur.
    func rebuild(_ demo: Demo) {
        rebuilding.insert(demo.id)
        runTool(Workspace.python, ["-m", "xlerobot_rl.vr.demo_video", "rebuild", demo.folder.path],
                source: "demos", log: log) { [weak self] _ in
            self?.rebuilding.remove(demo.id)
            self?.thumbnails[demo.id] = nil
            self?.reload()
        }
    }
}

@MainActor enum RobotSetup {
    /// USB serial ports, where the robot's two motor boards show up.
    static func serialPorts() -> [String] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: "/dev")) ?? []
        return names.filter { $0.hasPrefix("tty.usbmodem") || $0.hasPrefix("tty.usbserial") || $0.hasPrefix("tty.wchusbserial") }
            .map { "/dev/" + $0 }
            .sorted()
    }

    /// Cameras the Mac can see, in the order macOS lists them (OpenCV's
    /// numbers usually follow it; check with Find cameras).
    static func cameras() -> [String] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
                                         mediaType: .video, position: .unspecified).devices.map(\.localizedName)
    }

    /// Where LeRobot keeps the motor calibration for the app's robot id.
    static func calibrationFile(_ robot: RobotChoice) -> URL {
        URL(fileURLWithPath: NSHomeDirectory() + "/.cache/huggingface/lerobot/calibration/robots/\(robot.robotType)/\(Workspace.robotID).json")
    }

    static func isCalibrated(_ robot: RobotChoice) -> Bool {
        FileManager.default.fileExists(atPath: calibrationFile(robot).path)
    }

    /// LeRobot's motor calibration asks you to move each joint, so it runs in Terminal.
    static func calibrate(_ settings: BridgeSettings) {
        let script = """
        cd \(shellQuote(Workspace.root.path))
        echo "Calibrating the XLeRobot's motors. Follow the prompts; press Return after each step."
        .venv/bin/lerobot-calibrate --robot.type=\(settings.robot.robotType) --robot.id=\(Workspace.robotID) \\
            --robot.port1=\(shellQuote(settings.port1)) --robot.port2=\(shellQuote(settings.port2))\(settings.armsOnly ? " --robot.wheels=false" : "")
        echo; echo "Finished. You can close this window."
        """
        openInTerminal(script, name: "calibrate-xlerobot")
    }

    /// Opens the mirror tool: the simulated robot copies the real one's joints,
    /// to check that each joint turns the right way.
    static func checkJoints(_ settings: BridgeSettings, torqueOff: Bool, log: LogStore) {
        var arguments = ["-m", "xlerobot_rl.mirror", "--robot-type", settings.robot.robotType,
                         "--robot-kwargs", json(settings.robotConfig)]
        if torqueOff { arguments.append("--torque-off") }
        runTool(Workspace.python, arguments, source: "joints", log: log)
    }

    static func findCameras(log: LogStore) {
        runTool(Workspace.tools.appendingPathComponent("lerobot-find-cameras"), ["opencv"], source: "cameras", log: log)
    }

    static func requestCameraAccess(log: LogStore) {
        runTool(Workspace.cameraHelper, ["--request-access"], source: "camera", log: log, directory: nil)
    }
}
