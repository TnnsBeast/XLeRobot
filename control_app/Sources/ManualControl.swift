// Driving the robot from the Mac: the keyboard, or a PS5 (DualSense) or
// other game controller. 30 times a second this sends the bridge a "jog"
// message: how fast to move the chosen arm's gripper, tilt it, roll the
// wrist, open or close it, drive the base and turn the head (each -1 to 1).
// The bridge moves the arm with the same solver and limits as headset
// control. If the messages stop, the robot holds still within 0.25 s.

import AppKit
import GameController
import SwiftUI

struct Jog: Equatable {
    var move = SIMD3<Double>(0, 0, 0)  // robot's right, forward, up
    var pitch = 0.0  // tilt the gripper up
    var roll = 0.0  // turn the wrist
    var grip = 0.0  // open (+) or close (-)
    var drive = SIMD2<Double>(0, 0)  // forward, turn left
    var head = SIMD2<Double>(0, 0)  // pan left, tilt up

    var isZero: Bool { self == Jog() }

    static func + (a: Jog, b: Jog) -> Jog {
        Jog(move: a.move + b.move, pitch: a.pitch + b.pitch, roll: a.roll + b.roll, grip: a.grip + b.grip,
            drive: a.drive + b.drive, head: a.head + b.head)
    }

    func clamped(scale: Double) -> Jog {
        func c(_ v: Double) -> Double { max(-1, min(1, v)) * scale }
        return Jog(move: SIMD3(c(move.x), c(move.y), c(move.z)), pitch: c(pitch), roll: c(roll), grip: c(grip),
                   drive: SIMD2(c(drive.x), c(drive.y)), head: SIMD2(c(head.x), c(head.y)))
    }

    func message(arm: String) -> [String: Any] {
        ["type": "jog", "arm": arm, "move": [move.x, move.y, move.z], "pitch": pitch, "roll": roll, "grip": grip,
         "drive": [drive.x, drive.y], "head": [head.x, head.y]]
    }
}

@MainActor @Observable final class ManualControl {
    /// Whether keys and the controller drive the robot.
    var enabled = false { didSet { enabled ? start() : stop() } }
    /// The arm the keys and sticks move: "left" or "right".
    var arm = "right" { didSet { updateLight() } }
    /// Slower, for careful moves (also while Shift is held).
    var precise = false
    private(set) var controllerName: String?
    private(set) var appActive = true
    private(set) var viewerFocused = false  // the simulator window is in front; it passes its keys on
    private(set) var driving = false  // the controller's Cross is held: sticks drive the base and turn the head
    private(set) var current = Jog()  // what was sent last, for the page's meters

    private let bridge: BridgeController
    private var pressed: Set<UInt16> = []
    private var shiftHeld = false
    private var monitor: Any?
    private var timer: Timer?
    private var observers: [NSObjectProtocol] = []
    private var lastButtons: Set<String> = []
    private static let slowScale = 0.3
    private static let deadzone = 0.12

    init(bridge: BridgeController) {
        self.bridge = bridge
        GCController.shouldMonitorBackgroundEvents = true  // the controller keeps working with the simulator window in front
        let center = NotificationCenter.default
        for name in [Notification.Name.GCControllerDidConnect, .GCControllerDidDisconnect, .GCControllerDidBecomeCurrent] {
            observers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.controllerChanged() }
            })
        }
        observers.append(center.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.appActive = false
                self?.pressed.removeAll()  // a key held while switching apps must not keep moving the robot
                self?.shiftHeld = false
            }
        })
        observers.append(center.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.appActive = true }
        })
        controllerChanged()
        bridge.onKey = { [weak self] name, down in
            MainActor.assumeIsolated { self?.simulatorKey(name, down: down) }
        }
        bridge.onViewerFocus = { [weak self] focused in
            MainActor.assumeIsolated {
                self?.viewerFocused = focused
                if !focused { self?.pressed.removeAll(); self?.shiftHeld = false }
            }
        }
    }

    /// Whether keys reach Mac control now: this window or the simulator window is in front.
    var keyboardReady: Bool { appActive || viewerFocused }

    // MARK: - Running

    private func start() {
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged]) { [weak self] event in
            guard let self else { return event }
            return MainActor.assumeIsolated { self.handle(event) } ? nil : event
        }
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        updateLight()
    }

    private func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        timer?.invalidate()
        timer = nil
        pressed.removeAll()
        if !current.isZero, bridge.phase == .running {
            bridge.sendJog(Jog().message(arm: arm))  // stop at once rather than after the timeout
        }
        current = Jog()
        GCController.current?.light?.color = GCColor(red: 0.2, green: 0.2, blue: 0.2)
    }

    private func tick() {
        var jog = keyboardJog() + controllerJog()
        let slow = precise || shiftHeld
        jog = jog.clamped(scale: slow ? Self.slowScale : 1.0)
        if bridge.phase != .running { viewerFocused = false }
        let canSend = bridge.phase == .running && (keyboardReady || controllerName != nil)
        if canSend {
            bridge.sendJog(jog.message(arm: arm))
        }
        current = canSend ? jog : Jog()
    }

    // MARK: - Keyboard

    private enum Key {
        static let a: UInt16 = 0, s: UInt16 = 1, d: UInt16 = 2, h: UInt16 = 4, z: UInt16 = 6, x: UInt16 = 7
        static let q: UInt16 = 12, w: UInt16 = 13, e: UInt16 = 14, y: UInt16 = 16, o: UInt16 = 31, u: UInt16 = 32
        static let l: UInt16 = 37, j: UInt16 = 38, k: UInt16 = 40, i: UInt16 = 34
        static let tab: UInt16 = 48, escape: UInt16 = 53
        static let left: UInt16 = 123, right: UInt16 = 124, down: UInt16 = 125, up: UInt16 = 126
        static let held: Set<UInt16> = [a, s, d, h, z, x, q, w, e, y, o, u, l, j, k, i, left, right, down, up]
        static let byName: [String: UInt16] = [
            "a": a, "s": s, "d": d, "h": h, "z": z, "x": x, "q": q, "w": w, "e": e, "y": y, "o": o, "u": u,
            "l": l, "j": j, "k": k, "i": i, "left": left, "right": right, "down": down, "up": up,
        ]
    }

    /// Returns whether the key was used (and so shouldn't reach the window).
    private func handle(_ event: NSEvent) -> Bool {
        if event.type == .flagsChanged {
            shiftHeld = event.modifierFlags.contains(.shift)
            return false
        }
        // Typing in a text box, or a menu shortcut: not for the robot.
        if NSApp.keyWindow?.firstResponder is NSTextView || event.modifierFlags.contains(.command) { return false }
        let code = event.keyCode
        if event.type == .keyDown {
            if code == Key.tab {
                if !event.isARepeat { arm = arm == "left" ? "right" : "left" }
                return true
            }
            if code == Key.escape {
                bridge.send("stop")
                pressed.removeAll()
                return true
            }
            if Key.held.contains(code) {
                pressed.insert(code)
                return true
            }
        } else if event.type == .keyUp, Key.held.contains(code) {
            pressed.remove(code)
            return true
        }
        return false
    }

    /// A key pressed or released in the simulator window, by name ("w", "up", "tab", "shift").
    private func simulatorKey(_ name: String, down: Bool) {
        guard enabled else { return }
        switch name {
        case "shift": shiftHeld = down
        case "tab": if down { arm = arm == "left" ? "right" : "left" }
        case "escape":
            if down {
                bridge.send("stop")
                pressed.removeAll()
            }
        default:
            guard let code = Key.byName[name], Key.held.contains(code) else { return }
            if down { pressed.insert(code) } else { pressed.remove(code) }
        }
    }

    private func keyboardJog() -> Jog {
        func axis(_ plus: UInt16, _ minus: UInt16) -> Double {
            (pressed.contains(plus) ? 1 : 0) - (pressed.contains(minus) ? 1 : 0)
        }
        return Jog(move: SIMD3(axis(Key.d, Key.a), axis(Key.w, Key.s), axis(Key.e, Key.q)),
                   pitch: axis(Key.up, Key.down), roll: axis(Key.right, Key.left), grip: axis(Key.x, Key.z),
                   drive: SIMD2(axis(Key.i, Key.k), axis(Key.j, Key.l)), head: SIMD2(axis(Key.u, Key.o), axis(Key.y, Key.h)))
    }

    // MARK: - Game controller

    private func controllerChanged() {
        let controller = GCController.current ?? GCController.controllers().first
        controllerName = controller.map { $0.vendorName ?? ($0.extendedGamepad is GCDualSenseGamepad ? "DualSense" : "Game controller") }
        updateLight()
    }

    private func controllerJog() -> Jog {
        guard let pad = (GCController.current ?? GCController.controllers().first)?.extendedGamepad else {
            driving = false
            return Jog()
        }
        func dz(_ v: Float) -> Double {
            let v = Double(v)
            return abs(v) < Self.deadzone ? 0 : (v < 0 ? -1 : 1) * (abs(v) - Self.deadzone) / (1 - Self.deadzone)
        }
        // Buttons that act once per press.
        var down: Set<String> = []
        if pad.leftShoulder.isPressed { down.insert("L1") }
        if pad.rightShoulder.isPressed { down.insert("R1") }
        if pad.buttonY.isPressed { down.insert("triangle") }
        if pad.buttonB.isPressed { down.insert("circle") }
        if pad.buttonX.isPressed { down.insert("square") }
        if pad.buttonMenu.isPressed { down.insert("options") }
        let pressedNow = down.subtracting(lastButtons)
        lastButtons = down
        if pressedNow.contains("L1") { arm = "left" }
        if pressedNow.contains("R1") { arm = "right" }
        if pressedNow.contains("square") { precise.toggle() }
        if pressedNow.contains("triangle") { bridge.send("home") }
        if pressedNow.contains("circle") { bridge.send("stop") }
        if pressedNow.contains("options"), let status = bridge.status {
            bridge.send(status.demo.active ? "demo_stop" : "demo_start")
        }

        let lx = dz(pad.leftThumbstick.xAxis.value), ly = dz(pad.leftThumbstick.yAxis.value)
        let rx = dz(pad.rightThumbstick.xAxis.value), ry = dz(pad.rightThumbstick.yAxis.value)
        let wasDriving = driving
        driving = pad.buttonA.isPressed  // Cross
        if driving != wasDriving { updateLight() }
        if driving {
            return Jog(drive: SIMD2(ly, -lx), head: SIMD2(-rx, ry))
        }
        let dpad = Double(pad.dpad.up.value) - Double(pad.dpad.down.value)
        return Jog(move: SIMD3(lx, ly, ry), pitch: dpad, roll: rx,
                   grip: Double(pad.rightTrigger.value) - Double(pad.leftTrigger.value))
    }

    /// The DualSense light shows what the sticks move: blue the left arm,
    /// orange the right, green the base and head.
    private func updateLight() {
        guard enabled, let light = GCController.current?.light else { return }
        light.color = driving ? GCColor(red: 0.1, green: 0.9, blue: 0.3)
            : arm == "left" ? GCColor(red: 0.1, green: 0.45, blue: 1.0) : GCColor(red: 1.0, green: 0.5, blue: 0.1)
    }
}

// MARK: - The page

struct ManualControlView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var manual = model.manual
        let bridge = model.bridge
        ScrollView {
            VStack(spacing: 18) {
                VStack(alignment: .leading, spacing: 16) {
                    HStack(alignment: .center, spacing: 16) {
                        Image(systemName: "gamecontroller.fill").font(.system(size: 30)).foregroundStyle(.tint)
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Drive the robot from this Mac").font(.title3.weight(.semibold))
                            Text("With the keyboard or a PS5 controller, no headset needed. It drives whichever robot the session runs: the simulator or the real XLeRobot.")
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Toggle("", isOn: $manual.enabled).toggleStyle(.switch).controlSize(.large).labelsHidden()
                    }
                    HStack(spacing: 14) {
                        Picker("Arm", selection: $manual.arm) {
                            Text("Left arm").tag("left")
                            Text("Right arm").tag("right")
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 240)
                        Toggle("Precise (slower)", isOn: $manual.precise)
                        Spacer()
                        Chip(text: manual.keyboardReady ? "Keyboard ready" : "Keyboard: bring this or the simulator window to the front",
                             color: manual.enabled && manual.keyboardReady ? .green : .gray)
                        Chip(text: manual.controllerName.map { "\($0) connected" } ?? "No controller",
                             color: manual.controllerName != nil ? .green : .gray)
                    }
                    if bridge.phase != .running {
                        Note(text: "Start a session on the Teleop page first.", symbol: "exclamationmark.circle", color: .orange)
                    }
                }
                .panel()

                MetersPanel()

                HStack(alignment: .top, spacing: 18) {
                    KeyMap(title: "Keyboard", symbol: "keyboard", rows: [
                        ("W  S", "gripper forward, back"),
                        ("A  D", "gripper left, right"),
                        ("E  Q", "gripper up, down"),
                        ("↑  ↓", "tilt the gripper up, down"),
                        ("←  →", "roll the wrist"),
                        ("X  Z", "open, close the gripper"),
                        ("Tab", "switch arms"),
                        ("I  K  J  L", "drive forward, back, turn left, right"),
                        ("U  O  Y  H", "head left, right, up, down"),
                        ("Shift", "hold for slow, careful moves"),
                        ("Esc", "release both arms"),
                    ])
                    KeyMap(title: "PS5 controller", symbol: "gamecontroller", rows: [
                        ("Left stick", "gripper forward, back, left, right"),
                        ("Right stick", "up and down: gripper up, down; sideways: roll the wrist"),
                        ("D-pad ↑ ↓", "tilt the gripper"),
                        ("R2  L2", "open, close the gripper"),
                        ("L1  R1", "choose the left or right arm"),
                        ("Hold ✕", "sticks drive the base and turn the head"),
                        ("□", "precise mode on or off"),
                        ("△", "send the arms home"),
                        ("○", "release both arms"),
                        ("Options", "start or stop a demo video"),
                    ])
                }

                Note(text: "Directions are the robot's own: forward is away from it. Keys work while this window or the simulator window is in front; the controller works whatever is in front. If input stops, the robot holds still. An arm engaged from the Vision Pro follows your hand instead. The arms stay within their reach, above the table and clear of the robot itself, as with the headset.")
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(24)
        }
    }
}

struct MetersPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let jog = model.manual.current
        let arm = model.bridge.status?.arms[model.manual.arm]
        VStack(alignment: .leading, spacing: 12) {
            PanelTitle(title: "Input", symbol: "dial.medium", trailing: AnyView(
                HStack(spacing: 10) {
                    if model.manual.driving { Chip(text: "Driving the base", color: .green) }
                    if let arm, arm.limited, arm.manual == true { Chip(text: "At the edge of its reach", color: .orange) }
                    if let arm { Text("Gripper \(Int(arm.gripper))% open").foregroundStyle(.secondary).monospacedDigit() }
                }))
            Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 8) {
                GridRow {
                    Meter(label: "Forward", value: jog.move.y)
                    Meter(label: "Right", value: jog.move.x)
                    Meter(label: "Up", value: jog.move.z)
                }
                GridRow {
                    Meter(label: "Tilt", value: jog.pitch)
                    Meter(label: "Roll", value: jog.roll)
                    Meter(label: "Open", value: jog.grip)
                }
                GridRow {
                    Meter(label: "Drive", value: jog.drive.x)
                    Meter(label: "Turn", value: jog.drive.y)
                    Meter(label: "Head", value: abs(jog.head.x) > abs(jog.head.y) ? jog.head.x : jog.head.y)
                }
            }
        }
        .panel()
    }
}

/// A bar from the middle: left for negative, right for positive.
struct Meter: View {
    let label: String
    let value: Double

    var body: some View {
        HStack(spacing: 10) {
            Text(label).font(.callout).foregroundStyle(.secondary).frame(width: 58, alignment: .leading)
            GeometryReader { geometry in
                let half = geometry.size.width / 2
                ZStack(alignment: .leading) {
                    Capsule().fill(.quaternary)
                    Capsule()
                        .fill(Color.accentColor)
                        .frame(width: max(4, half * abs(value)))
                        .offset(x: value >= 0 ? half : half - half * abs(value))
                    Rectangle().fill(.secondary).frame(width: 1).offset(x: half)
                }
            }
            .frame(width: 150, height: 8)
            .animation(.linear(duration: 0.06), value: value)
        }
    }
}

struct KeyMap: View {
    let title: String
    let symbol: String
    let rows: [(String, String)]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PanelTitle(title: title, symbol: symbol)
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 7) {
                ForEach(rows, id: \.0) { keys, action in
                    GridRow {
                        Text(keys)
                            .font(.callout.monospaced().weight(.medium))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(.quaternary, in: .rect(cornerRadius: 6))
                        Text(action).font(.callout).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .panel()
        .frame(maxWidth: .infinity, alignment: .top)
    }
}
