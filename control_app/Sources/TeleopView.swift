// The Teleop page: start the bridge, see who is connected, and run the session.

import SwiftUI

struct TeleopView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(spacing: 18) {
                HeroPanel()
                if let problem = model.bridge.problem {
                    ProblemBanner(text: problem)
                }
                HStack(alignment: .top, spacing: 18) {
                    SessionPanel()
                    LivePanel()
                }
                if model.bridge.phase == .running {
                    ActionsPanel()
                }
            }
            .padding(24)
        }
    }
}

/// Mac, Vision Pro and robot, and the big button.
struct HeroPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let bridge = model.bridge
        let status = bridge.status
        VStack(spacing: 22) {
            HStack(spacing: 0) {
                Node(symbol: "laptopcomputer", title: "This Mac", detail: macDetail, state: macState)
                Link(active: bridge.phase == .running && status?.connected == true)
                Node(symbol: "visionpro", title: "Vision Pro", detail: headsetDetail, state: headsetState)
                Link(active: bridge.phase == .running)
                Node(symbol: model.settings.robot.isReal ? "gearshape.2" : "cube.transparent",
                     title: model.settings.robot.isReal ? "Robot" : "Simulator", detail: robotDetail, state: robotState)
            }
            HStack(spacing: 14) {
                StartButton()
                if let status, bridge.phase == .running, !status.connected {
                    Text("In XLeTeleop on the headset, choose this Mac, or type \(status.addresses.first ?? "this Mac's address") port \(String(status.port)).")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(24)
        .frame(maxWidth: .infinity)
        .glassEffect(.regular, in: .rect(cornerRadius: 26))
    }

    private var macState: Node.State {
        switch model.bridge.phase {
        case .running: .on
        case .starting, .stopping: .waiting
        case .stopped: .off
        }
    }

    private var macDetail: String {
        switch model.bridge.phase {
        case .running: "Bridge running" + (model.bridge.status.map { String(format: ", %.0f fps", $0.fps) } ?? "")
        case .starting: "Starting…"
        case .stopping: "Stopping…"
        case .stopped: "Bridge stopped"
        }
    }

    private var headsetState: Node.State {
        guard model.bridge.phase == .running else { return .off }
        return model.bridge.status?.connected == true ? .on : .waiting
    }

    private var headsetDetail: String {
        if let status = model.bridge.status, status.connected {
            return status.app?.simulated_hands == true ? "Connected, simulated hands" : "Connected"
        }
        if model.bridge.phase == .running { return "Waiting for the app" }
        return model.headsets.selected?.reachText ?? "Not found"
    }

    private var robotState: Node.State {
        switch model.bridge.phase {
        case .running: .on
        case .starting: .waiting
        default: .off
        }
    }

    private var robotDetail: String {
        let settings = model.settings
        let what = settings.robot.isReal ? settings.robot.title : "\(settings.scene.capitalized) scene"
        guard let status = model.bridge.status else { return what }
        let engaged = status.arms.values.filter(\.engaged).count
        return engaged == 0 ? what : "\(engaged == 2 ? "Both arms" : "One arm") engaged"
    }

    struct Node: View {
        enum State { case on, waiting, off }
        let symbol: String
        let title: String
        let detail: String
        let state: State

        var body: some View {
            VStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(color.opacity(state == .off ? 0.08 : 0.18))
                        .frame(width: 76, height: 76)
                    Image(systemName: symbol)
                        .font(.system(size: 30, weight: .medium))
                        .foregroundStyle(state == .off ? .secondary : color)
                        .symbolEffect(.pulse, isActive: state == .waiting)
                }
                Text(title).font(.headline)
                Text(detail).font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            .frame(width: 170)
        }

        private var color: Color {
            switch state {
            case .on: .green
            case .waiting: .orange
            case .off: .gray
            }
        }
    }

    struct Link: View {
        let active: Bool

        var body: some View {
            Capsule()
                .fill(active ? AnyShapeStyle(LinearGradient(colors: [.green.opacity(0.7), .mint], startPoint: .leading, endPoint: .trailing))
                             : AnyShapeStyle(Color.secondary.opacity(0.2)))
                .frame(height: 4)
                .frame(maxWidth: 140)
                .padding(.bottom, 44)
                .animation(.easeInOut, value: active)
        }
    }
}

struct StartButton: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let bridge = model.bridge
        Group {
            switch bridge.phase {
            case .stopped:
                Button { bridge.start(model.settings) } label: {
                    Label("Start", systemImage: "play.fill").frame(minWidth: 120)
                }
                .buttonStyle(.glassProminent)
                .keyboardShortcut("r", modifiers: .command)
            case .starting, .stopping:
                Button {} label: {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text(bridge.phase == .starting ? "Starting…" : "Stopping…")
                    }
                    .frame(minWidth: 120)
                }
                .buttonStyle(.glass)
                .disabled(true)
            case .running:
                Button { bridge.stop() } label: {
                    Label("Stop", systemImage: "stop.fill").frame(minWidth: 120)
                }
                .buttonStyle(.glassProminent)
                .tint(.red)
                .keyboardShortcut(".", modifiers: .command)
            }
        }
        .controlSize(.extraLarge)
    }
}

/// What the next session runs. Locked while the bridge runs, except the view.
struct SessionPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var settings = model.settings
        let locked = model.bridge.isActive
        VStack(alignment: .leading, spacing: 14) {
            PanelTitle(title: "Session", symbol: "slider.horizontal.3")
            Form {
                Picker("Robot", selection: $settings.robot) {
                    ForEach(RobotChoice.allCases) { Text($0.title).tag($0) }
                }
                .disabled(locked)
                if settings.robot.isReal {
                    LabeledContent("Motor ports") {
                        Text(settings.port1.isEmpty ? "Not set: see Robot setup" : "\(short(settings.port1)), \(short(settings.port2))")
                            .foregroundStyle(settings.port1.isEmpty ? .orange : .secondary)
                    }
                } else {
                    Picker("Scene", selection: $settings.scene) {
                        Text("Tidy table").tag("tidy")
                        Text("Towel").tag("towel")
                        Text("Empty").tag("empty")
                    }
                    .disabled(locked)
                    Toggle("Show the simulator on the Mac", isOn: $settings.showSimulatorWindow).disabled(locked)
                }
                Picker("View", selection: viewBinding) {
                    Text("Camera feeds").tag(false)
                    Text("3D, arms on yours").tag(true)
                }
                Toggle("Robot head follows your head", isOn: $settings.headTracking).disabled(locked)
                Toggle("Record a dataset", isOn: $settings.recordDataset).disabled(locked)
                if settings.recordDataset {
                    TextField("Dataset", text: $settings.datasetName).disabled(locked)
                    TextField("Task", text: $settings.task).disabled(locked)
                }
            }
            .formStyle(.columns)
        }
        .panel()
    }

    /// The view can change during a session: the headset switches with it.
    private var viewBinding: Binding<Bool> {
        Binding(
            get: { model.bridge.status.map(\.is3D) ?? model.settings.startIn3D },
            set: { value in
                model.settings.startIn3D = value
                if model.bridge.phase == .running { model.bridge.set("view", value ? "3d" : "camera") }
            })
    }

    private func short(_ port: String) -> String { port.replacingOccurrences(of: "/dev/tty.", with: "") }
}

/// The arms and the session's state, live.
struct LivePanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let status = model.bridge.status
        VStack(alignment: .leading, spacing: 14) {
            PanelTitle(title: "Live", symbol: "waveform.path.ecg")
            if let status {
                ForEach(["left", "right"], id: \.self) { side in
                    ArmRow(side: side, arm: status.arms[side] ?? BridgeStatus.Arm())
                }
                Divider()
                if status.is3D, let size = status.options.size {
                    LabeledContent("Robot size") {
                        HStack {
                            Text(String(format: "%.2f×", size)).monospacedDigit()
                            Stepper("", onIncrement: { model.bridge.set("size", min(size + 0.05, 2.5)) },
                                    onDecrement: { model.bridge.set("size", max(size - 0.05, 1.0)) })
                                .labelsHidden()
                        }
                    }
                }
                if let app = status.app, status.connected {
                    LabeledContent("Headset app", value: "\(app.app ?? "XLeTeleop") \(app.version ?? "") on \(app.device ?? "Vision Pro")")
                }
                LabeledContent("Address for the headset", value: "\(status.addresses.first ?? "?") : \(String(status.port))")
                if status.recording.enabled {
                    LabeledContent("Dataset") {
                        Text(status.recording.active ? "Recording episode \(status.recording.episode), \(status.recording.seconds.seconds)"
                                                     : "\(status.recording.saved) episodes saved")
                            .foregroundStyle(status.recording.active ? .red : .secondary)
                    }
                }
                if status.demo.active || status.demo.saving {
                    LabeledContent("Demo video") {
                        Text(status.demo.active ? "Recording, \(status.demo.seconds.seconds)" : "Saving…")
                            .foregroundStyle(status.demo.active ? .red : .secondary)
                    }
                }
            } else {
                Text(model.bridge.phase == .starting ? "Starting the bridge…" : "Press Start to begin a session.")
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: 120)
            }
        }
        .panel()
    }
}

struct ArmRow: View {
    let side: String
    let arm: BridgeStatus.Arm

    var body: some View {
        HStack(spacing: 12) {
            Text(side.capitalized + " arm").frame(width: 76, alignment: .leading)
            Chip(text: state.text, color: state.color)
            Spacer()
            if arm.limited && arm.engaged {
                Image(systemName: "arrow.up.and.down.and.arrow.left.and.right")
                    .foregroundStyle(.orange)
                    .help("The hand is beyond what the arm can reach.")
            }
            Image(systemName: "hand.pinch").foregroundStyle(.secondary)
            Gauge(value: arm.gripper, in: 0...100) {}
                .gaugeStyle(.accessoryLinearCapacity)
                .frame(width: 90)
                .help("Gripper \(Int(arm.gripper))% open")
        }
    }

    private var state: (text: String, color: Color) {
        if arm.manual == true { return ("Mac control", .purple) }
        if arm.engaged { return arm.tracked ? ("Following", .green) : ("Hand not seen", .orange) }
        return arm.tracked ? ("Ready", .blue) : ("Hand not seen", .gray)
    }
}

/// Buttons for a running session.
struct ActionsPanel: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let bridge = model.bridge
        let status = bridge.status ?? BridgeStatus()
        VStack(alignment: .leading, spacing: 14) {
            PanelTitle(title: "Session controls", symbol: "hand.tap")
            GlassEffectContainer {
                HStack(spacing: 10) {
                    if status.demo.active {
                        Button { bridge.send("demo_stop") } label: { Label("Stop demo video", systemImage: "stop.circle.fill") }
                            .buttonStyle(.glassProminent).tint(.red)
                    } else {
                        Button { bridge.send("demo_start") } label: { Label("Record demo video", systemImage: "record.circle") }
                            .buttonStyle(.glass)
                            .disabled(status.demo.saving)
                    }
                    if status.is3D {
                        Button { bridge.send("place") } label: { Label("Place on me", systemImage: "person.crop.circle.badge.checkmark") }
                            .buttonStyle(.glass)
                        Button { bridge.send("fit_size") } label: { Label("Fit size", systemImage: "arrow.up.left.and.arrow.down.right") }
                            .buttonStyle(.glass)
                    }
                    Button { bridge.send("home") } label: { Label("Home arms", systemImage: "house") }
                        .buttonStyle(.glass)
                        .disabled(status.arms.values.contains(where: \.engaged))
                    if status.simulated {
                        Button { bridge.send("reset_scene") } label: { Label("Reset scene", systemImage: "arrow.counterclockwise") }
                            .buttonStyle(.glass)
                    }
                    Spacer()
                    Button(role: .destructive) { bridge.send("stop") } label: { Label("Release arms", systemImage: "hand.raised.slash") }
                        .buttonStyle(.glass)
                }
            }
            if status.recording.enabled {
                HStack(spacing: 10) {
                    Text("Dataset").foregroundStyle(.secondary)
                    if status.recording.active {
                        Button { bridge.send("record_save") } label: { Label("Save episode", systemImage: "checkmark.circle.fill") }
                            .buttonStyle(.glassProminent).tint(.green)
                        Button { bridge.send("record_discard") } label: { Label("Discard", systemImage: "trash") }
                            .buttonStyle(.glass)
                    } else {
                        Button { bridge.send("record_start") } label: { Label("Record episode", systemImage: "record.circle.fill") }
                            .buttonStyle(.glass)
                            .disabled(status.recording.busy)
                    }
                }
            }
        }
        .panel()
    }
}
