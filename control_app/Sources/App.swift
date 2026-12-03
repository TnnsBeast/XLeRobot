// The app: its window, menu bar item and settings, plus two modes for
// checking it without the window (--snapshot and --selftest).

import AppKit
import SwiftUI

enum Page: String, CaseIterable, Identifiable {
    case teleop, manual, headset, robot, demos, log
    var id: String { rawValue }
    var title: String {
        switch self {
        case .teleop: "Teleop"
        case .manual: "Mac control"
        case .headset: "Vision Pro"
        case .robot: "Robot setup"
        case .demos: "Demos"
        case .log: "Log"
        }
    }
    var symbol: String {
        switch self {
        case .teleop: "dot.radiowaves.left.and.right"
        case .manual: "gamecontroller"
        case .headset: "visionpro"
        case .robot: "wrench.and.screwdriver"
        case .demos: "film.stack"
        case .log: "text.alignleft"
        }
    }
}

@MainActor @Observable final class AppModel {
    let log = LogStore()
    let settings = BridgeSettings()
    let bridge: BridgeController
    let headsets: HeadsetController
    let demos: DemoLibrary
    let manual: ManualControl
    let calibration: CalibrationController
    var page: Page = .teleop

    init() {
        bridge = BridgeController(log: log)
        manual = ManualControl(bridge: bridge)
        headsets = HeadsetController(log: log)
        demos = DemoLibrary(log: log)
        calibration = CalibrationController(log: log)
    }
}

struct ContentView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        NavigationSplitView {
            List(Page.allCases, selection: $model.page) { page in
                Label(page.title, systemImage: page.symbol).tag(page)
            }
            .navigationSplitViewColumnWidth(min: 180, ideal: 200)
            .safeAreaInset(edge: .bottom) { SidebarStatus().padding(12) }
        } detail: {
            Group {
                switch model.page {
                case .teleop: TeleopView()
                case .manual: ManualControlView()
                case .headset: HeadsetView()
                case .robot: RobotSetupView()
                case .demos: DemosView()
                case .log: LogView()
                }
            }
            .navigationTitle(model.page.title)
            .overlay(alignment: .top) {
                if let toast = model.bridge.toast {
                    ToastView(toast: toast)
                        .padding(.top, 12)
                        .transition(.move(edge: .top).combined(with: .opacity))
                        .onTapGesture { model.bridge.dismissToast() }
                }
            }
            .animation(.spring(duration: 0.35), value: model.bridge.toast)
        }
        .onAppear {
            model.headsets.refresh()
            model.demos.reload()
        }
    }
}

/// The bridge's state at the bottom of the sidebar, with a quick start button.
struct SidebarStatus: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        let bridge = model.bridge
        HStack(spacing: 10) {
            Circle()
                .fill(bridge.phase == .running ? (bridge.status?.connected == true ? .green : .orange) : .gray)
                .frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 1) {
                Text(bridge.phase == .running ? "Running" : bridge.phase == .stopped ? "Stopped" : "…").font(.callout.weight(.medium))
                Text(bridge.status?.connected == true ? "Vision Pro connected" : model.settings.robot.title)
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(10)
        .glassEffect(.regular, in: .rect(cornerRadius: 14))
    }
}

struct MenuBarContent: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        let bridge = model.bridge
        Text(bridge.phase == .running
             ? (bridge.status?.connected == true ? "Running, Vision Pro connected" : "Running, waiting for the Vision Pro")
             : "Bridge stopped")
        Divider()
        if bridge.phase == .stopped {
            Button("Start \(model.settings.robot.title)") { bridge.start(model.settings) }
        } else {
            Button("Stop") { bridge.stop() }
        }
        if bridge.phase == .running, let status = bridge.status {
            Button(status.demo.active ? "Stop demo video" : "Record demo video") {
                bridge.send(status.demo.active ? "demo_stop" : "demo_start")
            }
            Button("Release arms") { bridge.send("stop") }
        }
        Divider()
        Button("Open XLeRobot Control") {
            openWindow(id: "main")
            NSApp.activate()
        }
        Button("Quit") { NSApp.terminate(nil) }
    }
}

struct XLeRobotControlApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        Window("XLeRobot Control", id: "main") {
            ContentView()
                .environment(model)
                .frame(minWidth: 960, minHeight: 680)
        }
        .defaultSize(width: 1120, height: 800)
        .commands {
            CommandMenu("Session") {
                Button(model.bridge.phase == .stopped ? "Start" : "Stop") {
                    model.bridge.phase == .stopped ? model.bridge.start(model.settings) : model.bridge.stop()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
            }
        }

        MenuBarExtra {
            MenuBarContent().environment(model)
        } label: {
            Image(systemName: model.bridge.phase == .running ? "visionpro.fill" : "visionpro")
        }

        Settings {
            SettingsView().environment(model)
        }
    }
}

@main
enum Main {
    static func main() {
        let arguments = CommandLine.arguments
        if let i = arguments.firstIndex(of: "--snapshot"), i + 1 < arguments.count {
            MainActor.assumeIsolated { Snapshot.run(folder: URL(fileURLWithPath: arguments[i + 1])) }
            return
        }
        if let i = arguments.firstIndex(of: "--icon"), i + 1 < arguments.count {
            MainActor.assumeIsolated { Snapshot.icon(to: URL(fileURLWithPath: arguments[i + 1])) }
            return
        }
        if arguments.contains("--selftest") {
            MainActor.assumeIsolated { SelfTest.run() }
            return
        }
        XLeRobotControlApp.main()
    }
}
