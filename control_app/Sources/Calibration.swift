// Motor calibration inside the app: pictures of the pose, live range bars for
// each joint, and the Python tool (python -m xlerobot_rl.calibrate) doing the
// motor work. It writes the same file lerobot-calibrate writes.

import AppKit
import SwiftUI

/// One joint's live reading, in raw motor steps (4096 per turn; 2047 is the middle once recorded).
struct JointReading: Equatable {
    var pos = 2047
    var min = 2047
    var max = 2047
    var degreesCovered: Double { Double(max - min) * 360 / 4096 }
}

struct CalibrationGroup: Identifiable, Equatable {
    let id: String
    let title: String
    let motors: [String]
}

/// Names, numbers and pictures for each motor, matching the pictures' numbering.
enum JointInfo {
    private static let table: [(suffix: String, number: Int, name: String, pose: String)] = [
        ("shoulder_pan", 1, "Shoulder pan", "Turn the arm so it faces straight forward."),
        ("shoulder_lift", 2, "Shoulder lift", "The upper arm points straight up."),
        ("elbow_flex", 3, "Elbow", "The forearm points straight forward, level."),
        ("wrist_flex", 4, "Wrist flex", "The wrist is straight, in line with the forearm."),
        ("wrist_roll", 5, "Wrist roll", "Halfway between its two stops."),
        ("gripper", 6, "Gripper", "Half open."),
        ("head_motor_1", 7, "Head pan", "The head faces straight forward."),
        ("head_motor_2", 8, "Head tilt", "The head is level."),
    ]
    private static func row(_ motor: String) -> (suffix: String, number: Int, name: String, pose: String)? {
        table.first { motor.hasSuffix($0.suffix) }
    }
    static func number(_ motor: String) -> Int { row(motor)?.number ?? 0 }
    static func name(_ motor: String) -> String { row(motor)?.name ?? motor }
    static func pose(_ motor: String) -> String { row(motor)?.pose ?? "" }
    static func image(_ motor: String) -> String { "joint_\(number(motor))" }
}

@MainActor @Observable final class CalibrationController {
    enum Phase: Equatable { case idle, connecting, working, saving, saved, failed }
    /// pose: the motors are still on. middle: they're off, waiting for the pose. range: recording ranges.
    enum Step: Equatable { case pose, middle, range }

    private(set) var phase: Phase = .idle
    private(set) var step: Step = .pose
    private(set) var groups: [CalibrationGroup] = []
    private(set) var groupIndex = 0
    private(set) var joints: [String: JointReading] = [:]
    private(set) var message: String?
    private(set) var file: String?
    private var runner: LineProcess?
    private var stopping = false
    private let log: LogStore

    init(log: LogStore) { self.log = log }

    var group: CalibrationGroup? { groups.indices.contains(groupIndex) ? groups[groupIndex] : nil }
    var isRunning: Bool { runner?.isRunning ?? false }

    /// A joint counts as moved enough to finish once it has covered this much.
    static let minimumDegrees = 10.0
    /// A joint's range looks complete from this much (a hint, not a rule).
    static let goodDegrees = 45.0

    var canFinish: Bool {
        guard step == .range, let group else { return false }
        return group.motors.allSatisfy { (joints[$0]?.degreesCovered ?? 0) >= Self.minimumDegrees }
    }

    func start(_ settings: BridgeSettings) {
        guard !isRunning else { return }
        reset()
        stopping = false
        phase = .connecting
        let arguments = ["-u", "-m", "xlerobot_rl.calibrate", "--robot-type", settings.robot.robotType,
                         "--robot-kwargs", json(settings.robotConfig)]
        log.add("$ python " + arguments.joined(separator: " "), source: "calibrate")
        let runner = LineProcess(Workspace.python, arguments,
                                 onLine: { [weak self] line in self?.handle(line) },
                                 onExit: { [weak self] status in self?.exited(status) })
        do {
            try runner.start()
            self.runner = runner
        } catch {
            fail("Couldn't start the calibration tool: \(error.localizedDescription)")
        }
    }

    func motorsOff() {
        guard let group else { return }
        message = nil
        send(["action": "begin", "group": group.id])
        step = .middle
    }

    func recordMiddle() {
        message = nil
        send(["action": "middle"])
        step = .range
        joints = [:]
    }

    func redo() {
        message = nil
        send(["action": "redo"])
        step = .middle
        joints = [:]
    }

    func finishGroup() {
        message = nil
        send(["action": "finish"])
    }

    /// A fresh start when the page opens, unless a calibration is still running.
    func prepare() {
        guard !isRunning else { return }
        reset()
    }

    /// Ends the tool. The motors stay off (limp), as after any calibration.
    func stop() {
        stopping = true
        send(["action": "quit"])
        let runner = runner
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(3))
            runner?.terminate()
        }
    }

    /// Sets the state directly, for --snapshot pictures.
    func preview(phase: Phase, step: Step = .pose, groups: [CalibrationGroup] = [], groupIndex: Int = 0,
                 joints: [String: JointReading] = [:], message: String? = nil) {
        self.phase = phase
        self.step = step
        self.groups = groups
        self.groupIndex = groupIndex
        self.joints = joints
        self.message = message
        self.file = phase == .saved ? "~/.cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/xlerobot.json" : nil
    }

    private func reset() {
        phase = .idle
        step = .pose
        groups = []
        groupIndex = 0
        joints = [:]
        message = nil
        file = nil
    }

    private func send(_ command: [String: Any]) { runner?.send(json(command)) }

    private func fail(_ text: String) {
        message = text
        phase = .failed
    }

    private func handle(_ line: String) {
        guard line.hasPrefix("@calib "), let data = line.dropFirst(7).data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let event = object["event"] as? String else {
            if !line.trimmingCharacters(in: .whitespaces).isEmpty { log.add(line, source: "calibrate") }
            return
        }
        switch event {
        case "ready":
            groups = (object["groups"] as? [[String: Any]] ?? []).map { group in
                CalibrationGroup(id: group["id"] as? String ?? "", title: group["title"] as? String ?? "",
                                 motors: (group["joints"] as? [[String: Any]] ?? []).compactMap { $0["motor"] as? String })
            }
            groupIndex = 0
            step = .pose
            phase = .working
        case "joints":
            guard object["group"] as? String == group?.id, step != .pose else { return }
            if (object["step"] as? String) != (step == .range ? "range" : "middle") { return }  // a reading from before the last command
            for (motor, value) in object["joints"] as? [String: [String: Int]] ?? [:] {
                joints[motor] = JointReading(pos: value["pos"] ?? 2047, min: value["min"] ?? 2047, max: value["max"] ?? 2047)
            }
        case "group_done":
            joints = [:]
            if groupIndex + 1 < groups.count {
                groupIndex += 1
                step = .pose
            } else {
                phase = .saving
                send(["action": "save"])
            }
        case "saved":
            file = object["file"] as? String
            phase = .saved
            log.add("Calibration saved to \(file ?? "?").", source: "calibrate")
            stop()
        case "error":
            let text = object["message"] as? String ?? "Something went wrong."
            log.add(text, source: "calibrate")
            if phase == .connecting || phase == .saving { fail(text) } else { message = text }
        default:
            break
        }
    }

    private func exited(_ status: Int32) {
        runner = nil
        if !stopping && phase != .saved && phase != .failed {
            fail(message ?? "The calibration tool stopped (status \(status)). The log page has its messages.")
        }
    }
}

// MARK: - The page

struct CalibrationView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    var closable = true
    var resetsOnAppear = true  // off for --snapshot pictures, which set the state first

    private var calibration: CalibrationController { model.calibration }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Calibrate the motors").font(.title2.weight(.semibold))
                Spacer()
                if closable {
                    Button(calibration.phase == .saved ? "Done" : "Cancel") {
                        if calibration.isRunning { calibration.stop() }
                        dismiss()
                    }
                    .keyboardShortcut(calibration.phase == .saved ? .defaultAction : .cancelAction)
                }
            }
            .padding(20)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    content
                }
                .padding(22)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .frame(width: 900, height: 760)
        .onAppear { if resetsOnAppear { calibration.prepare() } }
    }

    @ViewBuilder private var content: some View {
        switch calibration.phase {
        case .idle:
            intro
        case .connecting:
            ProgressView("Connecting to the motor boards…").frame(maxWidth: .infinity, minHeight: 300)
        case .failed:
            ProblemBanner(text: calibration.message ?? "Calibration stopped.")
            Button { calibration.start(model.settings) } label: { Label("Try again", systemImage: "arrow.clockwise") }
                .buttonStyle(.glassProminent)
        case .working:
            if let group = calibration.group { working(group) }
        case .saving:
            ProgressView("Saving the calibration…").frame(maxWidth: .infinity, minHeight: 300)
        case .saved:
            saved
        }
    }

    private var intro: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Calibration tells the app where each joint's middle and end stops are, so it can move the joints by angle and never push one into its stop. It isn't the headset's hand mapping.")
                .fixedSize(horizontal: false, vertical: true)
            Text("For each motor board, you hold the arm in a pose, then move each joint from stop to stop. It takes a few minutes, and you only do it once.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(alignment: .top, spacing: 20) {
                CalibrationImage(name: "arm_pose").frame(width: 330, height: 330)
                VStack(alignment: .leading, spacing: 8) {
                    Text("You'll do this twice").font(.headline)
                    Label("Left arm and head (the left board)", systemImage: "1.circle")
                    Label(model.settings.armsOnly ? "Right arm (the right board)" : "Right arm (the right board, with the wheels)",
                          systemImage: "2.circle")
                    Note(text: "The motors turn off during calibration, so each arm goes limp. You'll be told before it happens.",
                         symbol: "hand.raised", color: .orange)
                        .padding(.top, 6)
                }
            }
            Button { calibration.start(model.settings) } label: { Label("Start", systemImage: "play.fill") }
                .buttonStyle(.glassProminent)
                .controlSize(.large)
        }
    }

    @ViewBuilder private func working(_ group: CalibrationGroup) -> some View {
        HStack(spacing: 10) {
            Chip(text: "Board \(calibration.groupIndex + 1) of \(calibration.groups.count)", color: .accentColor)
            Text(group.title).font(.title3.weight(.semibold))
            Spacer()
            StepDots(step: calibration.step)
        }
        if let message = calibration.message { ProblemBanner(text: message) }
        if calibration.step == .range {
            rangeStep(group)
        } else {
            poseStep(group)
        }
    }

    private func poseStep(_ group: CalibrationGroup) -> some View {
        let hasHead = group.motors.contains { $0.hasPrefix("head") }
        return VStack(alignment: .leading, spacing: 16) {
            Text("1. Hold the arm in this pose").font(.headline)
            HStack(alignment: .top, spacing: 18) {
                CalibrationImage(name: "arm_pose").frame(width: 300, height: 300)
                if hasHead { CalibrationImage(name: "head_pose").frame(width: 240, height: 240) }
                VStack(alignment: .leading, spacing: 9) {
                    ForEach(group.motors, id: \.self) { motor in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            NumberBadge(number: JointInfo.number(motor))
                            VStack(alignment: .leading, spacing: 1) {
                                Text(JointInfo.name(motor)).font(.callout.weight(.semibold))
                                Text(JointInfo.pose(motor)).font(.callout).foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }
            }
            Text("About right is fine: within a few degrees. The joint check afterwards shows any offset.")
                .font(.callout).foregroundStyle(.secondary)
            if calibration.step == .pose {
                Note(text: "The next button turns this board's motors off, so the arm\(hasHead ? " and head go" : " goes") limp. Hold the arm first.",
                     symbol: "exclamationmark.triangle", color: .orange)
                Button { calibration.motorsOff() } label: { Label("Turn the motors off", systemImage: "power") }
                    .buttonStyle(.glassProminent)
                    .controlSize(.large)
            } else {
                Note(text: "The motors are off. Hold the arm in the pose above, then record it.", symbol: "hand.raised.fill", color: .orange)
                Button { calibration.recordMiddle() } label: { Label("Record this pose", systemImage: "scope") }
                    .buttonStyle(.glassProminent)
                    .controlSize(.large)
            }
        }
    }

    private func rangeStep(_ group: CalibrationGroup) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("2. Move each joint from stop to stop").font(.headline)
            Text("One joint at a time, slowly, all the way to each end. Each bar fills in as you go; the dot is where the joint is now.")
                .foregroundStyle(.secondary)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 14), GridItem(.flexible(), spacing: 14)], spacing: 14) {
                ForEach(group.motors, id: \.self) { motor in
                    JointCard(motor: motor, reading: calibration.joints[motor])
                }
            }
            HStack(spacing: 12) {
                Button { calibration.finishGroup() } label: {
                    Label(calibration.groupIndex + 1 < calibration.groups.count ? "Done: next board" : "Done: save", systemImage: "checkmark")
                }
                .buttonStyle(.glassProminent)
                .controlSize(.large)
                .disabled(!calibration.canFinish)
                Button { calibration.redo() } label: { Label("Record the pose again", systemImage: "arrow.uturn.backward") }
                    .buttonStyle(.glass)
                if !calibration.canFinish {
                    Text("Move every joint to finish.").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var saved: some View {
        VStack(spacing: 14) {
            Image(systemName: "checkmark.circle.fill").font(.system(size: 54)).foregroundStyle(.green)
            Text("Calibration saved").font(.title2.weight(.semibold))
            if let file = calibration.file {
                Text(file).font(.caption.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
            }
            Text("Next, check that every joint turns the right way: step 3 on the Robot setup page.")
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, minHeight: 360)
    }
}

/// Which of the two steps this board is on.
private struct StepDots: View {
    let step: CalibrationController.Step

    var body: some View {
        HStack(spacing: 6) {
            dot("Pose", on: step != .range)
            Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.tertiary)
            dot("Move joints", on: step == .range)
        }
    }

    private func dot(_ text: String, on: Bool) -> some View {
        Text(text).font(.caption.weight(.medium))
            .padding(.horizontal, 9).padding(.vertical, 4)
            .background((on ? Color.accentColor : Color.secondary).opacity(on ? 0.22 : 0.10), in: Capsule())
            .foregroundStyle(on ? .primary : .secondary)
    }
}

private struct NumberBadge: View {
    let number: Int

    var body: some View {
        Text("\(number)")
            .font(.caption.weight(.bold).monospacedDigit())
            .foregroundStyle(.black)
            .frame(width: 20, height: 20)
            .background(Color(red: 1, green: 0.55, blue: 0.1), in: Circle())
    }
}

private struct JointCard: View {
    let motor: String
    let reading: JointReading?

    var body: some View {
        let covered = reading?.degreesCovered ?? 0
        HStack(spacing: 12) {
            CalibrationImage(name: JointInfo.image(motor)).frame(width: 92, height: 92)
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 6) {
                    NumberBadge(number: JointInfo.number(motor))
                    Text(JointInfo.name(motor)).font(.callout.weight(.semibold))
                    Spacer()
                    if covered >= CalibrationController.goodDegrees {
                        Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    }
                }
                RangeBar(reading: reading)
                Text(reading == nil ? "Waiting for the motor…" : String(format: "%.0f° covered", covered))
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 14))
    }
}

/// A whole turn, with the recorded range filled in and a dot at the present position.
private struct RangeBar: View {
    let reading: JointReading?

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            let x = { (raw: Int) in CGFloat(Swift.min(Swift.max(raw, 0), 4095)) / 4095 * width }
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Rectangle().fill(.secondary.opacity(0.5)).frame(width: 1.5, height: 14).offset(x: x(2047))
                if let reading {
                    Capsule().fill(Color(red: 1, green: 0.55, blue: 0.1))
                        .frame(width: Swift.max(x(reading.max) - x(reading.min), 4))
                        .offset(x: x(reading.min))
                    Circle().fill(.white).overlay(Circle().stroke(.black.opacity(0.35), lineWidth: 1))
                        .frame(width: 12, height: 12)
                        .offset(x: x(reading.pos) - 6)
                }
            }
        }
        .frame(height: 12)
    }
}

/// A picture from Resources/Calibration in the app bundle.
struct CalibrationImage: View {
    let name: String

    var body: some View {
        if let image = Self.load(name) {
            Image(nsImage: image).resizable().interpolation(.high).aspectRatio(contentMode: .fit)
        } else {
            RoundedRectangle(cornerRadius: 12).fill(.quaternary)
                .overlay(Text(name).font(.caption).foregroundStyle(.secondary))
        }
    }

    private static var cache: [String: NSImage] = [:]

    static func load(_ name: String) -> NSImage? {
        if let image = cache[name] { return image }
        let url = Bundle.main.url(forResource: name, withExtension: "png", subdirectory: "Calibration")
        guard let url, let image = NSImage(contentsOf: url) else { return nil }
        cache[name] = image
        return image
    }
}
