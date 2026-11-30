// Where everything lives, and running command-line tools.

import AppKit
import Foundation

enum Workspace {
    /// The Python workspace (venv, code, demos, datasets). Settings can change it.
    static var root: URL {
        let saved = UserDefaults.standard.string(forKey: "workspacePath")
        return URL(fileURLWithPath: saved ?? NSHomeDirectory() + "/Documents/XLeRobot/workspace.nosync")
    }
    static var python: URL { root.appendingPathComponent(".venv/bin/python") }
    static var tools: URL { root.appendingPathComponent(".venv/bin") }
    static var demos: URL { root.appendingPathComponent("demos") }
    static var datasets: URL { root.appendingPathComponent("datasets") }
    static var results: URL { root.deletingLastPathComponent().appendingPathComponent("2 Sim and Training/Results") }
    static var developer: URL { URL(fileURLWithPath: NSHomeDirectory() + "/Developer/XLeRobot") }
    static var visionProject: URL { developer.appendingPathComponent("visionos") }
    static var installScript: URL { visionProject.appendingPathComponent("scripts/install_on_vision_pro.sh") }
    static var cameraHelper: URL {
        developer.appendingPathComponent("camera_helper/XLeRobot Camera.app/Contents/MacOS/XLeRobotCamera")
    }
    static let headsetAppID = "com.neilchulani.XLeTeleop"
    static let robotID = "xlerobot"  // the name LeRobot files the motor calibration under

    /// An app opened from Finder gets a short PATH; the tools need Homebrew's ffmpeg.
    static var environment: [String: String] {
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        environment["PYTHONUNBUFFERED"] = "1"
        return environment
    }

    static func problems() -> [String] {
        var problems: [String] = []
        if !FileManager.default.fileExists(atPath: python.path) {
            problems.append("No Python environment at \(python.path). Set the workspace in Settings.")
        }
        return problems
    }
}

/// Runs a command and hands back its output line by line, on the main thread.
final class LineProcess: @unchecked Sendable {
    let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let errors = Pipe()
    private var pending: [ObjectIdentifier: Data] = [:]
    private let lock = NSLock()
    private let onLine: @MainActor (String) -> Void
    private let onExit: @MainActor (Int32) -> Void

    init(_ executable: URL, _ arguments: [String], directory: URL? = Workspace.root,
         onLine: @escaping @MainActor (String) -> Void, onExit: @escaping @MainActor (Int32) -> Void) {
        self.onLine = onLine
        self.onExit = onExit
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = directory
        process.environment = Workspace.environment
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errors
    }

    func start() throws {
        for pipe in [output, errors] {
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                self?.receive(handle.availableData, from: pipe)
            }
        }
        process.terminationHandler = { [weak self] process in
            guard let self else { return }
            for pipe in [self.output, self.errors] {
                pipe.fileHandleForReading.readabilityHandler = nil
                self.receive(pipe.fileHandleForReading.readDataToEndOfFile(), from: pipe)
                self.flush(pipe)
            }
            let status = process.terminationStatus
            DispatchQueue.main.async { MainActor.assumeIsolated { self.onExit(status) } }
        }
        try process.run()
    }

    var isRunning: Bool { process.isRunning }

    /// Writes one line to the command's standard input.
    func send(_ line: String) {
        guard process.isRunning else { return }
        try? input.fileHandleForWriting.write(contentsOf: Data((line + "\n").utf8))
    }

    /// Like pressing Ctrl+C in a terminal: the command can finish cleanly.
    func interrupt() { if process.isRunning { process.interrupt() } }
    func terminate() { if process.isRunning { process.terminate() } }

    private func receive(_ data: Data, from pipe: Pipe) {
        guard !data.isEmpty else { return }
        var lines: [String] = []
        lock.withLock {
            var buffer = pending[ObjectIdentifier(pipe), default: Data()] + data
            while let newline = buffer.firstIndex(of: 0x0A) {
                lines.append(String(decoding: buffer[buffer.startIndex..<newline], as: UTF8.self))
                buffer = Data(buffer[buffer.index(after: newline)...])
            }
            pending[ObjectIdentifier(pipe)] = buffer
        }
        deliver(lines)
    }

    private func flush(_ pipe: Pipe) {
        let rest = lock.withLock { pending.removeValue(forKey: ObjectIdentifier(pipe)) }
        if let rest, !rest.isEmpty { deliver([String(decoding: rest, as: UTF8.self)]) }
    }

    private func deliver(_ lines: [String]) {
        guard !lines.isEmpty else { return }
        DispatchQueue.main.async { MainActor.assumeIsolated { lines.forEach(self.onLine) } }
    }
}

/// Everything the tools print, for the Log page.
@MainActor @Observable final class LogStore {
    struct Line: Identifiable {
        let id: Int
        let time: Date
        let source: String
        let text: String
    }

    private(set) var lines: [Line] = []
    private var next = 0
    private let limit = 4000

    func add(_ text: String, source: String) {
        lines.append(Line(id: next, time: Date(), source: source, text: text))
        next += 1
        if lines.count > limit { lines.removeFirst(lines.count - limit) }
    }

    func clear() { lines.removeAll() }

    var text: String { lines.map { "[\($0.source)] \($0.text)" }.joined(separator: "\n") }
}

/// Runs a one-off tool (install, calibration check, rebuild) and logs its output.
@MainActor func runTool(_ executable: URL, _ arguments: [String], source: String, log: LogStore,
                        directory: URL? = Workspace.root, done: (@MainActor (Int32) -> Void)? = nil) {
    log.add("$ \(([executable.lastPathComponent] + arguments).joined(separator: " "))", source: source)
    let runner = LineProcess(executable, arguments, directory: directory,
                             onLine: { log.add($0, source: source) },
                             onExit: { status in
                                 log.add(status == 0 ? "Done." : "Stopped with exit code \(status).", source: source)
                                 done?(status)
                             })
    do {
        try runner.start()
        RunningTools.keep(runner)
    } catch {
        log.add("Couldn't start: \(error.localizedDescription)", source: source)
        done?(-1)
    }
}

/// Keeps one-off tools alive until they finish.
enum RunningTools {
    nonisolated(unsafe) private static var runners: [LineProcess] = []
    static func keep(_ runner: LineProcess) {
        runners.removeAll { !$0.isRunning }
        runners.append(runner)
    }
}

/// Opens a script in Terminal, for tools that ask questions (motor calibration).
func openInTerminal(_ script: String, name: String) {
    let folder = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("XLeRobotControl", isDirectory: true)
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let file = folder.appendingPathComponent("\(name).command")
    try? ("#!/bin/zsh\n" + script + "\n").write(to: file, atomically: true, encoding: .utf8)
    try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: file.path)
    NSWorkspace.shared.open(file)
}

func shellQuote(_ text: String) -> String { "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'" }
