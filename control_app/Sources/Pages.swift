// The Vision Pro, Robot setup, Demos and Log pages, and Settings.

import AppKit
import SwiftUI

struct HeadsetView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let headsets = model.headsets
        ScrollView {
            VStack(spacing: 18) {
                VStack(alignment: .leading, spacing: 12) {
                    PanelTitle(title: "Headsets", symbol: "visionpro", trailing: AnyView(
                        Button { headsets.refresh() } label: {
                            if headsets.refreshing { ProgressView().controlSize(.small) } else { Label("Refresh", systemImage: "arrow.clockwise") }
                        }
                        .buttonStyle(.glass)))
                    if headsets.headsets.isEmpty {
                        Note(text: headsets.refreshing ? "Looking for paired headsets…"
                                                       : "No paired Vision Pro found. Pair it in Xcode (Window > Devices and Simulators) first.")
                    }
                    ForEach(headsets.headsets) { headset in
                        HeadsetRow(headset: headset, selected: headset.id == headsets.selected?.id) {
                            headsets.selectedID = headset.id
                        }
                    }
                }
                .panel()

                VStack(alignment: .leading, spacing: 12) {
                    PanelTitle(title: "XLeTeleop app", symbol: "app.badge")
                    Text("Install the app after it changes, then open it. Installing builds it with Xcode, which takes about a minute. The headset must be awake and unlocked.")
                        .foregroundStyle(.secondary)
                    GlassEffectContainer {
                        HStack(spacing: 10) {
                            Button { headsets.installApp() } label: { Label("Install or update", systemImage: "arrow.down.app") }
                                .buttonStyle(.glassProminent)
                            Button { headsets.openApp() } label: { Label("Open on headset", systemImage: "play.rectangle") }
                                .buttonStyle(.glass)
                        }
                    }
                    .disabled(headsets.busy != nil || headsets.selected == nil)
                    if let busy = headsets.busy {
                        HStack(spacing: 8) { ProgressView().controlSize(.small); Text(busy + "…") }
                            .foregroundStyle(.secondary)
                    }
                    if let result = headsets.lastResult { Note(text: result, symbol: "checkmark.circle") }
                }
                .panel()

                VStack(alignment: .leading, spacing: 12) {
                    PanelTitle(title: "Connecting", symbol: "network")
                    if let status = model.bridge.status, status.connected {
                        LabeledContent("Connected", value: "\(status.app?.device ?? "Vision Pro") from \(status.peer ?? "?")")
                    }
                    Note(text: "Start the bridge on the Teleop page. In XLeTeleop, choose this Mac from the list, or type its address and port 8765. The Mac and the headset must be on the same network.")
                    Note(text: "Hand prediction, the setting that hides the delay, is in the app's launch window: lower it if fast moves overshoot.", symbol: "hand.raised")
                }
                .panel()
            }
            .padding(24)
        }
        .onAppear { headsets.refresh() }
    }
}

struct HeadsetRow: View {
    let headset: Headset
    let selected: Bool
    let choose: () -> Void

    var body: some View {
        Button(action: choose) {
            HStack(spacing: 12) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(selected ? Color.accentColor : .secondary)
                VStack(alignment: .leading, spacing: 2) {
                    Text(headset.name).font(.body.weight(.medium))
                    Text("visionOS \(headset.os)").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Chip(text: headset.reachText, color: headset.reach == .away ? .gray : (headset.reach == .connected ? .green : .blue))
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .padding(.vertical, 4)
    }
}

struct RobotSetupView: View {
    @Environment(AppModel.self) private var model
    @State private var ports: [String] = RobotSetup.serialPorts()
    @State private var cameras: [String] = RobotSetup.cameras()
    @State private var showCalibration = false

    var body: some View {
        @Bindable var settings = model.settings
        ScrollView {
            VStack(spacing: 18) {
                Note(text: "For the real XLeRobot. Do these once after building it, then choose XLeRobot on the Teleop page and press Start. The simulator needs none of this.")
                    .frame(maxWidth: .infinity, alignment: .leading)

                Step(number: 1, title: "Connect the motor boards") {
                    Text("Plug both of the robot's motor boards into this Mac by USB, and turn the robot on.").foregroundStyle(.secondary)
                    Picker("Base", selection: $settings.robot) {
                        Text("Two wheels (the kit's base)").tag(RobotChoice.xlerobot2Wheels)
                        Text("Three omni wheels").tag(RobotChoice.xlerobot)
                        Text("Simulator").tag(RobotChoice.simulator)
                    }
                    .frame(maxWidth: 380)
                    if settings.robot == .xlerobot2Wheels {
                        Toggle("Wheels connected", isOn: $settings.wheels)
                        if !settings.wheels {
                            Note(text: "Arms and head only: the wheel servos (9 and 10) can stay unplugged, and driving does nothing. Calibrate again after you connect the wheels.",
                                 symbol: "info.circle")
                        }
                    }
                    HStack {
                        portPicker("Left arm and head", selection: $settings.port1)
                        portPicker(settings.armsOnly ? "Right arm" : "Right arm and wheels", selection: $settings.port2)
                        Button { ports = RobotSetup.serialPorts() } label: { Label("Refresh", systemImage: "arrow.clockwise") }
                            .buttonStyle(.glass)
                    }
                    if ports.isEmpty { Note(text: "No USB motor boards found yet.", symbol: "cable.connector", color: .orange) }
                    Note(text: "Each board drives the motors named next to it. If the arms come out swapped, swap the two ports.")
                }

                Step(number: 2, title: "Calibrate the motors") {
                    Text("The app learns where each joint's middle and end stops are: you hold each arm in a pose, then move each joint from stop to stop. The bridge won't start a real robot until this is done.").foregroundStyle(.secondary)
                    HStack(spacing: 12) {
                        Button { showCalibration = true } label: { Label("Calibrate…", systemImage: "scope") }
                            .buttonStyle(.glassProminent)
                            .disabled(!settings.robot.isReal || settings.port1.isEmpty || settings.port2.isEmpty || model.bridge.isActive)
                        Button { RobotSetup.calibrate(settings) } label: { Label("In Terminal", systemImage: "terminal") }
                            .buttonStyle(.glass)
                            .disabled(!settings.robot.isReal || settings.port1.isEmpty || settings.port2.isEmpty)
                        if settings.robot.isReal {
                            let done = RobotSetup.isCalibrated(settings.robot)
                            Chip(text: done ? "Calibrated" : "Not calibrated yet", color: done ? .green : .orange)
                        }
                    }
                    if model.bridge.isActive {
                        Note(text: "Stop the teleop session first: it uses the motor boards.", symbol: "exclamationmark.triangle", color: .orange)
                    }
                }
                .sheet(isPresented: $showCalibration) {
                    CalibrationView().environment(model)
                }

                Step(number: 3, title: "Check that every joint turns the right way") {
                    Text("A window shows the simulated robot copying the real one. Move each joint and watch that the simulated one moves the same way. The head has no shape in the simulator: watch its numbers in the window's text.")
                        .foregroundStyle(.secondary)
                    HStack {
                        Button { RobotSetup.checkJoints(settings, torqueOff: false, log: model.log) } label: { Label("Open joint check", systemImage: "figure.arms.open") }
                            .buttonStyle(.glass)
                        Button { RobotSetup.checkJoints(settings, torqueOff: true, log: model.log) } label: { Label("With motors off", systemImage: "hand.raised") }
                            .buttonStyle(.glass)
                    }
                    .disabled(!settings.robot.isReal || settings.port1.isEmpty)
                    Note(text: "With the motors off, hold the arms first: they fall under their own weight. If a joint moves the wrong way, fix its sign in CONVENTIONS in lerobot_format.py.",
                         symbol: "exclamationmark.triangle", color: .orange)
                }

                Step(number: 4, title: "Cameras") {
                    Text("The robot's cameras, by OpenCV number. Leave a box empty for no camera.").foregroundStyle(.secondary)
                    HStack(spacing: 14) {
                        TextField("Head", text: $settings.headCamera).frame(width: 110)
                        TextField("Left wrist", text: $settings.leftWristCamera).frame(width: 110)
                        TextField("Right wrist", text: $settings.rightWristCamera).frame(width: 110)
                        Button { RobotSetup.findCameras(log: model.log) } label: { Label("Find cameras", systemImage: "camera.viewfinder") }
                            .buttonStyle(.glass)
                    }
                    .textFieldStyle(.roundedBorder)
                    if !cameras.isEmpty {
                        Note(text: "This Mac sees: " + cameras.enumerated().map { "\($0.offset): \($0.element)" }.joined(separator: ", ")
                             + ". Find cameras lists what OpenCV sees, with its numbers, on the Log page.", symbol: "camera")
                    }
                }

                Step(number: 5, title: "Safety") {
                    Toggle("Keep the grippers above a table", isOn: $settings.useTableHeight)
                    if settings.useTableHeight {
                        HStack {
                            Text("Table height")
                            Slider(value: $settings.tableHeight, in: 0.4...1.1, step: 0.01).frame(width: 220)
                            Text(String(format: "%.2f m from the floor", settings.tableHeight)).monospacedDigit().foregroundStyle(.secondary)
                        }
                    }
                    HStack {
                        Text("Most a joint may move per step")
                        Stepper(value: $settings.maxStepDegrees, in: 1...20, step: 1) {
                            Text("\(Int(settings.maxStepDegrees))°").monospacedDigit()
                        }
                    }
                    Note(text: "Real arms also move at most 3 rad/s, start slowly when engaged, and go back to where they started before the bridge stops, so they don't drop. Keep a hand on the power switch for the first runs.",
                         symbol: "shield.lefthalf.filled")
                }
            }
            .padding(24)
        }
    }

    private func portPicker(_ title: String, selection: Binding<String>) -> some View {
        Picker(title, selection: selection) {
            Text("Choose…").tag("")
            ForEach(Array(Set(ports + [selection.wrappedValue].filter { !$0.isEmpty })).sorted(), id: \.self) { port in
                Text(port.replacingOccurrences(of: "/dev/", with: "")).tag(port)
            }
        }
        .frame(maxWidth: 280)
    }
}

struct DemosView: View {
    @Environment(AppModel.self) private var model
    private let columns = [GridItem(.adaptive(minimum: 320, maximum: 480), spacing: 18)]

    var body: some View {
        let library = model.demos
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Note(text: "Record a demo from the Teleop page or the headset. Each video shows the headset view, you, and the robot.")
                    Spacer()
                    Button { NSWorkspace.shared.open(Workspace.results) } label: { Label("Results folder", systemImage: "folder") }
                        .buttonStyle(.glass)
                    Button { library.reload() } label: { Label("Reload", systemImage: "arrow.clockwise") }
                        .buttonStyle(.glass)
                }
                if library.demos.isEmpty {
                    Text("No demos yet.").foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 200)
                }
                LazyVGrid(columns: columns, spacing: 18) {
                    ForEach(library.demos) { demo in DemoCard(demo: demo) }
                }
            }
            .padding(24)
        }
        .onAppear { library.reload() }
    }
}

struct DemoCard: View {
    @Environment(AppModel.self) private var model
    let demo: Demo

    var body: some View {
        let library = model.demos
        VStack(alignment: .leading, spacing: 10) {
            ZStack {
                Rectangle().fill(.black.opacity(0.25))
                if let image = library.thumbnails[demo.id] {
                    Image(nsImage: image).resizable().aspectRatio(contentMode: .fill)
                } else {
                    Image(systemName: "film").font(.largeTitle).foregroundStyle(.secondary)
                }
                Button { library.play(demo) } label: {
                    Image(systemName: "play.fill").font(.title2).padding(14)
                }
                .buttonStyle(.glass)
                .clipShape(Circle())
            }
            .frame(height: 130)
            .clipShape(.rect(cornerRadius: 14))
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(demo.date.formatted(date: .abbreviated, time: .shortened)).font(.headline)
                    Text(library.durations[demo.id].map(\.seconds) ?? " ").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if library.rebuilding.contains(demo.id) { ProgressView().controlSize(.small) }
                Menu {
                    Button("Show in Finder") { library.reveal(demo) }
                    if demo.hasViews { Button("Open the separate views") { library.openViews(demo) } }
                    if demo.hasCamera { Button("Rebuild with the latest fixes") { library.rebuild(demo) } }
                } label: { Image(systemName: "ellipsis.circle") }
                .menuStyle(.borderlessButton)
                .fixedSize()
            }
        }
        .panel(padding: 12)
    }
}

struct LogView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let log = model.log
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(log.lines) { line in
                        HStack(alignment: .top, spacing: 8) {
                            Text(line.time.formatted(date: .omitted, time: .standard)).foregroundStyle(.tertiary)
                            Text(line.source).foregroundStyle(.secondary).frame(width: 64, alignment: .leading)
                            Text(line.text).textSelection(.enabled)
                        }
                        .font(.system(.caption, design: .monospaced))
                        .id(line.id)
                    }
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .onChange(of: log.lines.last?.id) { _, last in
                if let last { proxy.scrollTo(last, anchor: .bottom) }
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(log.text, forType: .string) } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                }
                Button { log.clear() } label: { Label("Clear", systemImage: "trash") }
            }
        }
    }
}

struct SettingsView: View {
    @Environment(AppModel.self) private var model
    @AppStorage("workspacePath") private var workspacePath = NSHomeDirectory() + "/Documents/XLeRobot/workspace.nosync"

    var body: some View {
        @Bindable var settings = model.settings
        Form {
            Section("Workspace") {
                HStack {
                    TextField("Folder", text: $workspacePath)
                    Button("Choose…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        if panel.runModal() == .OK, let url = panel.url { workspacePath = url.path }
                    }
                }
                Text("The folder with the Python environment (.venv), the code and the demos.").foregroundStyle(.secondary)
            }
            Section("Demo videos") {
                Toggle("Blur the room behind you", isOn: $settings.blurBackground)
                TextField("Mac camera (number or name)", text: $settings.demoCamera)
                Button("Ask for camera access again") { RobotSetup.requestCameraAccess(log: model.log) }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520, height: 340)
    }
}
