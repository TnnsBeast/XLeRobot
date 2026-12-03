// Checking the app without its window.
//
//   XLeRobotControl --snapshot FOLDER   pictures of each page, with sample data
//   XLeRobotControl --icon FILE.png     the app icon, 1024 x 1024
//   XLeRobotControl --selftest          starts the real bridge offline (no
//                                       network), switches its view, stops it

import AppKit
import SwiftUI

@MainActor enum Snapshot {
    static func run(folder: URL) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let model = AppModel()
        model.headsets.preview([
            Headset(id: "a", name: "Neil’s Vision Pro", udid: "a", os: "27.2.1", reach: .available, transport: "localNetwork"),
            Headset(id: "b", name: "Jai’s Apple Vision Pro M5", udid: "b", os: "27.4", reach: .away, transport: nil),
        ])
        model.demos.reload()
        wait(2.0)  // thumbnails load in the background

        render(model, page: .teleop, name: "teleop-stopped", folder: folder)
        var status = BridgeStatus()
        status.robot = "xlerobot_playground"
        status.addresses = ["10.0.1.198"]
        status.connected = true
        status.peer = "10.0.1.141:57724"
        status.app = .init(app: "XLeTeleop", version: "1", device: "Apple Vision Pro", simulated_hands: false)
        status.fps = 59.6
        status.options = .init(view: "3d", mapping: "overlay", size: 1.57, head_tracking: false, gripper_mode: "pinch")
        status.arms = ["left": .init(engaged: true, tracked: true, gripper: 72, error_mm: 4, limited: false),
                       "right": .init(engaged: true, tracked: true, gripper: 18, error_mm: 6, limited: true)]
        status.demo = .init(active: true, seconds: 23, saving: false)
        model.bridge.preview(phase: .running, status: status, toast: Toast(text: "Right arm engaged.", level: "info"))
        for page in Page.allCases {
            render(model, page: page, name: page.rawValue, folder: folder)
        }
        renderCalibration(model, folder: folder)
    }

    /// The calibration page at each step, with made-up readings.
    static func renderCalibration(_ model: AppModel, folder: URL) {
        let arm = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        let left = CalibrationGroup(id: "left", title: "Left arm and head",
                                    motors: arm.map { "left_arm_\($0)" } + ["head_motor_1", "head_motor_2"])
        let right = CalibrationGroup(id: "right", title: "Right arm", motors: arm.map { "right_arm_\($0)" })
        let spans = [(900, 3100, 1500), (1100, 2900, 2400), (1000, 2200, 2100), (2000, 2100, 2050),
                     (600, 3500, 3300), (1900, 2700, 2600), (1500, 2600, 2000), (2047, 2047, 2047)]
        var joints: [String: JointReading] = [:]
        for (motor, span) in zip(left.motors, spans) { joints[motor] = JointReading(pos: span.2, min: span.0, max: span.1) }
        let shots: [(String, () -> Void)] = [
            ("calibrate-1-intro", { model.calibration.preview(phase: .idle) }),
            ("calibrate-2-pose", { model.calibration.preview(phase: .working, step: .pose, groups: [left, right]) }),
            ("calibrate-3-range", { model.calibration.preview(phase: .working, step: .range, groups: [left, right], joints: joints) }),
            ("calibrate-4-right-pose", { model.calibration.preview(phase: .working, step: .middle, groups: [left, right], groupIndex: 1) }),
            ("calibrate-5-saved", { model.calibration.preview(phase: .saved) }),
        ]
        for (name, setUp) in shots {
            setUp()
            renderView(AnyView(CalibrationView(resetsOnAppear: false).environment(model)), size: CGSize(width: 900, height: 760), name: name, folder: folder)
        }
    }

    static func renderView(_ view: AnyView, size: CGSize, name: String, folder: URL) {
        let hosting = NSHostingView(rootView: view.frame(width: size.width, height: size.height)
            .background(Color(nsColor: .windowBackgroundColor)))
        let window = NSWindow(contentRect: CGRect(origin: CGPoint(x: -4000, y: -4000), size: size),
                              styleMask: [.titled, .closable, .fullSizeContentView], backing: .buffered, defer: false)
        window.contentView = hosting
        window.orderFrontRegardless()
        wait(1.0)
        guard let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else { return }
        hosting.cacheDisplay(in: hosting.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?
            .write(to: folder.appendingPathComponent("\(name).png"))
        window.orderOut(nil)
        print("Saved \(name).png")
    }

    static func render(_ model: AppModel, page: Page, name: String, folder: URL) {
        model.page = page
        let size = CGSize(width: 1120, height: 800)
        let hosting = NSHostingView(rootView: ContentView().environment(model).frame(width: size.width, height: size.height))
        let window = NSWindow(contentRect: CGRect(origin: CGPoint(x: -4000, y: -4000), size: size),
                              styleMask: [.titled, .closable, .fullSizeContentView], backing: .buffered, defer: false)
        window.contentView = hosting
        window.orderFrontRegardless()
        wait(1.0)
        guard let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else { return }
        hosting.cacheDisplay(in: hosting.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?
            .write(to: folder.appendingPathComponent("\(name).png"))
        window.orderOut(nil)
        print("Saved \(name).png")
    }

    static func icon(to file: URL) {
        let renderer = ImageRenderer(content: AppIcon().frame(width: 1024, height: 1024))
        renderer.scale = 1
        guard let image = renderer.cgImage else { return }
        let rep = NSBitmapImageRep(cgImage: image)
        try? rep.representation(using: .png, properties: [:])?.write(to: file)
    }

    private static func wait(_ seconds: Double) {
        RunLoop.main.run(until: Date().addingTimeInterval(seconds))
    }
}

/// The app icon: a pinching hand over a deep blue to teal tile.
struct AppIcon: View {
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 230, style: .continuous)
                .fill(LinearGradient(colors: [Color(red: 0.09, green: 0.16, blue: 0.42), Color(red: 0.05, green: 0.55, blue: 0.62)],
                                     startPoint: .topLeading, endPoint: .bottomTrailing))
                .padding(100)
            RoundedRectangle(cornerRadius: 230, style: .continuous)
                .strokeBorder(.white.opacity(0.18), lineWidth: 6)
                .padding(100)
            Image(systemName: "hand.pinch.fill")
                .font(.system(size: 430, weight: .regular))
                .foregroundStyle(.white)
                .shadow(color: .black.opacity(0.25), radius: 18, y: 10)
                .offset(x: -20, y: 30)
            Image(systemName: "visionpro.fill")
                .font(.system(size: 150, weight: .medium))
                .foregroundStyle(.white.opacity(0.92))
                .offset(x: 205, y: -220)
        }
    }
}

@MainActor enum SelfTest {
    static func run() {
        var failures = 0
        func check(_ ok: Bool, _ what: String) {
            print((ok ? "PASS  " : "FAIL  ") + what)
            if !ok { failures += 1 }
        }
        func wait(upTo seconds: Double, until done: () -> Bool) -> Bool {
            let end = Date().addingTimeInterval(seconds)
            while Date() < end {
                if done() { return true }
                RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            }
            return done()
        }

        let log = LogStore()
        // Arms-only mode: the two-wheel robot without its wheel servos.
        let armsOnly = BridgeSettings(persist: false)
        armsOnly.robot = .xlerobot2Wheels
        armsOnly.port1 = "/dev/a"
        armsOnly.port2 = "/dev/b"
        armsOnly.wheels = false
        check(armsOnly.arguments().contains { $0.contains("\"wheels\":false") }, "arms-only mode tells the robot it has no wheels")
        armsOnly.wheels = true
        check(!armsOnly.arguments().contains { $0.contains("\"wheels\":") }, "with the wheels on, the robot settings don't mention them")

        let settings = BridgeSettings(persist: false)
        settings.robot = .simulator
        settings.scene = "empty"
        settings.showSimulatorWindow = false
        settings.startIn3D = false
        settings.recordDataset = false
        let bridge = BridgeController(log: log)
        bridge.extraArguments = ["--no-listen", "--no-bonjour", "--no-log", "--no-calibration"]
        bridge.start(settings)
        check(bridge.phase == .starting, "the bridge process started")
        check(wait(upTo: 90) { bridge.phase == .running }, "status lines arrive and the bridge counts as running")
        check(bridge.status?.robot == "xlerobot_playground", "it runs the simulator (\(bridge.status?.robot ?? "none"))")
        check(bridge.status?.options.view == "camera", "it starts in the camera view")
        bridge.set("view", "3d")
        check(wait(upTo: 10) { bridge.status?.is3D == true }, "a command from the app switches it to the 3D view")
        // Mac control: close the right gripper and move the arm, as the keyboard would.
        let gripper = bridge.status?.arms["right"]?.gripper ?? 0
        var closing = Jog()
        closing.grip = -1
        closing.move = SIMD3(0, 0.5, 0)
        let end = Date().addingTimeInterval(1.0)
        while Date() < end {
            bridge.sendJog(closing.message(arm: "right"))
            RunLoop.main.run(until: Date().addingTimeInterval(1.0 / 30.0))
        }
        check(bridge.status?.arms["right"]?.manual == true, "keyboard-style input takes the right arm")
        check((bridge.status?.arms["right"]?.gripper ?? gripper) < gripper - 40,
              "it closes the right gripper (\(Int(gripper))% to \(Int(bridge.status?.arms["right"]?.gripper ?? -1))%)")
        check(wait(upTo: 3) { bridge.status?.arms["right"]?.manual == false }, "when input stops, the arm is let go")
        // Keys from the simulator window: hold X there to open the right gripper.
        let manual = ManualControl(bridge: bridge)
        manual.arm = "right"
        manual.enabled = true
        let closed = bridge.status?.arms["right"]?.gripper ?? 0
        bridge.inject("@viewer focus")
        bridge.inject("@key down x")
        _ = wait(upTo: 1.0) { false }
        check(manual.current.grip > 0.9, "a key held in the simulator window reaches Mac control")
        check((bridge.status?.arms["right"]?.gripper ?? 0) > closed + 40,
              "and opens the right gripper (\(Int(closed))% to \(Int(bridge.status?.arms["right"]?.gripper ?? -1))%)")
        bridge.inject("@viewer blur")  // focus moves away while X is held: the key must not stick
        _ = wait(upTo: 0.2) { false }
        check(manual.current.grip == 0, "when the simulator window loses focus, held keys are let go")
        manual.enabled = false
        bridge.stop()
        check(wait(upTo: 60) { bridge.phase == .stopped }, "Stop ends it cleanly")
        check(log.lines.contains { $0.text.contains("Stopping.") }, "it stopped the way Ctrl+C does")
        print(failures == 0 ? "All checks passed." : "\(failures) checks failed. Log:\n" + log.text)
        exit(failures == 0 ? 0 : 1)
    }
}
