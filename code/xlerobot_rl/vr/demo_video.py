"""Record a demo video: what you see in the headset, you in real life, and the simulator.

Three recordings run at once:

- headset.mp4: the Vision Pro's own view, recorded over the cable or Wi-Fi
  (`devicectl device capture screenrecording`);
- camera.mp4: you, from the Mac's camera (or an iPhone through Continuity
  Camera), with the microphone, so you can talk over it;
- simulator.mp4: the simulated robot from an outside view, rendered by the
  bridge (for a real robot, its head camera instead).

When recording stops, they are lined up in time and put side by side in
demo.mp4: the headset view large on the left, you and the simulator stacked
on the right, each labeled. The headset's start time is only known roughly
(see MAX_HEADSET_ERROR), so it is lined up with the camera by matching
motion. `python -m xlerobot_rl.vr.demo_video rebuild demos/<time>` puts a
saved demo together again with the current fixes. The recordings go to workspace.nosync/demos/
<time>/, and demo.mp4 is also copied to the synced Results folder.

The bridge runs this: start it with --demo to record from the start, or
press Record demo in the headset's control panel.
"""

import json
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xlerobot_rl.model import WORKSPACE

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
# The helper app that films you (~/Developer/XLeRobot/camera_helper). macOS
# credits a command-line tool's camera use to the app it runs in, and the
# terminal the bridge runs in doesn't declare the camera, so macOS stopped
# ffmpeg there without asking. The helper declares the camera and asks for
# access as itself, even when the bridge starts it.
CAMERA_APP = Path.home() / "Developer" / "XLeRobot" / "camera_helper" / "XLeRobot Camera.app"
CAMERA_HELPER = CAMERA_APP / "Contents" / "MacOS" / "XLeRobotCamera"
# The tool that blurs the room behind you in the camera view, using Apple's
# person segmentation (~/Developer/XLeRobot/blur_background). It takes
# about as long as the video.
BLUR_TOOL = Path.home() / "Developer" / "XLeRobot" / "blur_background" / "blur_background"
DEMOS = WORKSPACE / "demos"
RESULTS = WORKSPACE.parent / "2 Sim and Training" / "Results"
SIM_SIZE = (960, 540)
FPS = 30


class DemoRecorder:
    def __init__(self, camera: str = "0", microphone: str = "0", headset: str | None = None,
                 blur_background: bool = True):
        """camera is a camera's number or part of its name (the camera
        helper's --list shows them). microphone is "none" for no sound; the
        helper records the Mac's default microphone otherwise. headset is a
        devicectl device id; by default the paired Vision Pro.
        blur_background blurs the room behind you in the camera view."""
        self.camera, self.microphone, self.headset = camera, microphone, headset
        self.blur_background = blur_background
        self.folder: Path | None = None
        self.active = False
        self.started = 0.0
        self._processes = {}
        self._starts = {}  # stream name to the wall-clock time its first frame was captured
        self._sim_frames = 0
        self._last_frame = None
        self._files = {}  # stream name to its recording
        self._camera_error = None

    @property
    def seconds(self) -> float:
        return time.time() - self.started if self.active else 0.0

    # Starting and stopping

    def start(self) -> str:
        if self.active:
            return "A demo is already recording."
        self.folder = DEMOS / time.strftime("%Y%m%d-%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.active = True
        self._starts.clear()
        self._sim_frames = 0
        self._camera_error = None
        self._files = {name: self.folder / f"{name}.mp4" for name in ("headset", "camera", "simulator")}
        notes = []
        device = self.headset or find_vision_pro()
        if device:
            self._launch("headset", ["xcrun", "devicectl", "device", "capture", "screenrecording", "--device", device,
                                     "--destination", str(self.folder / "headset.mp4")], self._watch_headset)
        else:
            notes.append("no Vision Pro found, so no headset view")
        if CAMERA_HELPER.exists():
            self._files["camera"] = self.folder / "camera.mov"
            command = [str(CAMERA_HELPER), "--output", str(self._files["camera"]), "--camera", str(self.camera)]
            if self.microphone == "none":
                command.append("--no-microphone")
            # The helper logs to ~/Library/Logs/XLeRobot Camera.log.
            self._processes["camera"] = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                                         stderr=subprocess.DEVNULL)
            threading.Thread(target=self._watch_camera_app, daemon=True).start()
        else:
            self._launch("camera", [FFMPEG, "-hide_banner", "-f", "avfoundation", "-framerate", str(FPS),
                                    "-video_size", "1280x720", "-i", f"{self.camera}:{self.microphone}",
                                    "-c:v", "h264_videotoolbox", "-b:v", "8M", "-c:a", "aac", "-y",
                                    str(self._files["camera"])], self._watch_ffmpeg, stdin=subprocess.PIPE)
        self._processes["simulator"] = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{SIM_SIZE[0]}x{SIM_SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "h264_videotoolbox",
             "-b:v", "8M", "-pix_fmt", "yuv420p", "-y", str(self.folder / "simulator.mp4")],
            stdin=subprocess.PIPE)
        return "Recording a demo." + (f" ({'; '.join(notes)})" if notes else "")

    def add_frame(self, image: np.ndarray):
        """Add the simulator view (any size; it's scaled to SIM_SIZE). Call it
        often; frames are repeated or skipped to keep 30 a second."""
        if not self.active:
            return
        process = self._processes.get("simulator")
        if process is None or process.poll() is not None:
            return
        if image.shape[1] != SIM_SIZE[0] or image.shape[0] != SIM_SIZE[1]:
            image = np.asarray(Image.fromarray(image).resize(SIM_SIZE))
        now = time.time()
        if "simulator" not in self._starts:
            self._starts["simulator"] = now
        due = int((now - self._starts["simulator"]) * FPS) + 1
        data = np.ascontiguousarray(image, dtype=np.uint8).tobytes()
        try:
            while self._sim_frames < due:
                process.stdin.write(data)
                self._sim_frames += 1
        except BrokenPipeError:
            pass

    def stop(self) -> str:
        """Stop the recordings and put the demo video together. Takes a few seconds."""
        if not self.active:
            return "No demo is recording."
        self.active = False
        camera = self._processes.get("camera")
        if camera is not None and camera.poll() is None and camera.stdin is not None:  # ffmpeg: ask it to stop
            try:
                camera.stdin.write(b"q")
                camera.stdin.flush()
            except BrokenPipeError:
                pass
        movie = self._files.get("camera")
        if movie is not None and movie.suffix == ".mov":  # the helper app: ask it to stop
            Path(str(movie) + ".stop").touch()
        headset = self._processes.get("headset")
        if headset is not None and headset.poll() is None:
            headset.send_signal(signal.SIGINT)
        simulator = self._processes.get("simulator")
        if simulator is not None:
            simulator.stdin.close()
        for name, process in self._processes.items():
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
        self._processes.clear()
        if movie is not None and movie.suffix == ".mov":
            done = Path(str(movie) + ".done")
            for _ in range(200):  # up to 20 s for the movie to finish
                if done.exists() or Path(str(movie) + ".error").exists():
                    break
                time.sleep(0.1)
        self._blur_camera()
        return self.compose()

    def _blur_camera(self):
        """Blur the background of the camera recording, and use that in the demo."""
        movie = self._files.get("camera")
        if not self.blur_background or movie is None or not movie.exists() or not BLUR_TOOL.exists():
            return
        blurred = movie.with_name("camera_blurred.mov")
        if blurred.exists() and blurred.stat().st_mtime > movie.stat().st_mtime:  # already done
            self._files["camera"] = blurred
            return
        result = subprocess.run([str(BLUR_TOOL), str(movie), str(blurred)], capture_output=True, text=True)
        if result.returncode == 0 and blurred.exists():
            self._files["camera"] = blurred
        else:
            print(f"[demo] couldn't blur the background, so the demo shows it: {result.stderr.strip()[-200:]}")

    def _watch_camera_app(self):
        """Wait for the helper app to report that it started, or why it couldn't."""
        movie = self._files["camera"]
        for _ in range(300):  # up to 30 s, enough to answer a permission prompt
            started, error = Path(str(movie) + ".started"), Path(str(movie) + ".error")
            if started.exists():
                try:
                    self._starts["camera"] = float(started.read_text().strip())
                except ValueError:
                    pass
                return
            if error.exists():
                self._camera_error = error.read_text().strip()
                print(f"[demo] camera: {self._camera_error}")
                return
            time.sleep(0.1)

    # Putting the video together

    def compose(self, output: Path | None = None, copy_to_results: bool = True) -> str:
        files = self._files or {name: self.folder / f"{name}.mp4" for name in ("headset", "camera", "simulator")}
        streams = [name for name in ("headset", "camera", "simulator")
                   if files[name].exists() and files[name].stat().st_size > 1000 and name in self._starts]
        if not streams:
            return f"The demo recordings failed; see {self.folder}."
        if "headset" in streams and "camera" in streams:
            self._sync_headset(files["headset"], files["camera"])
        # Each recording's start, as a wall-clock time; saved so the demo can be rebuilt later.
        (self.folder / "starts.json").write_text(json.dumps({name: self._starts[name] for name in streams}, indent=2))
        # Start when the last recording started, so no corner begins black.
        common_start = max(self._starts[name] for name in streams)
        labels = {"headset": "What I see (Vision Pro)", "camera": "Me", "simulator": "The robot (simulator)"}
        sizes = {"headset": (1280, 720), "camera": (640, 360), "simulator": (640, 360)}
        positions = {"headset": (0, 0), "camera": (1280, 0), "simulator": (1280, 360)}
        inputs, filters, last = [], [f"color=c=black:s=1920x720:r={FPS}[base]"], "base"
        for i, name in enumerate(streams):
            inputs += ["-ss", f"{common_start - self._starts[name]:.3f}", "-i", str(files[name])]
        label_inputs = []
        for name in streams:
            path = self.folder / f"label_{name}.png"
            make_label(labels[name], path)
            label_inputs += ["-i", str(path)]
        n = len(streams)
        for i, name in enumerate(streams):
            w, h = sizes[name]
            x, y = positions[name]
            filters.append(f"[{i}:v]fps={FPS},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                           f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2[v{i}]")
            filters.append(f"[{last}][v{i}]overlay={x}:{y}:shortest=0[o{i}]")
            filters.append(f"[o{i}][{n + i}:v]overlay={x + 12}:{y + 12}[l{i}]")
            last = f"l{i}"
        output = output or self.folder / "demo.mp4"
        command = [FFMPEG, "-hide_banner", "-loglevel", "error", *inputs, *label_inputs,
                   "-filter_complex", ";".join(filters), "-map", f"[{last}]"]
        if "camera" in streams:
            command += ["-map", f"{streams.index('camera')}:a?", "-c:a", "aac"]
        duration = min(self._duration(name) - (common_start - self._starts[name]) for name in streams)
        command += ["-t", f"{max(duration, 1.0):.2f}", "-c:v", "h264_videotoolbox", "-b:v", "10M",
                    "-pix_fmt", "yuv420p", "-y", str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            return f"Couldn't put the demo video together: {result.stderr.strip()[-300:]}"
        export_views(self.folder, {name: files[name] for name in streams}, self._starts)
        copy = None
        if copy_to_results and RESULTS.exists():
            copy = RESULTS / f"Demo {self.folder.name}.mp4"
            shutil.copy2(output, copy)
        missing = {"headset", "camera", "simulator"} - set(streams)
        hints = {
            "headset": "the headset view needs the Vision Pro on your head, with its display on",
            "camera": self._camera_error or "the camera didn't record; see ~/Library/Logs/XLeRobot Camera.log",
            "simulator": "the simulator view had no frames",
        }
        note = f" Missing: {'; '.join(hints[m] for m in sorted(missing))}." if missing else ""
        return f"Demo saved: {copy or output}.{note}"

    def _sync_headset(self, headset: Path, camera: Path):
        """Correct the headset's start time by lining its motion up with the camera's."""
        guess = self._starts["headset"] - self._starts["camera"]  # s, from the start times
        shift, match = best_shift(motion_energy(camera), motion_energy(headset),
                                  around=round(guess * FPS), spread=round(MAX_HEADSET_ERROR * FPS))
        if match >= MIN_MOTION_MATCH:
            self._starts["headset"] = self._starts["camera"] + shift / FPS
            print(f"[demo] headset view moved {1000 * (shift / FPS - guess):+.0f} ms to line up with the camera "
                  f"(motion match {match:.2f}).")
        else:
            print(f"[demo] couldn't line the headset view up with the camera (motion match {match:.2f}); "
                  f"it may be a little early.")

    def _duration(self, name: str) -> float:
        return self._probe_duration((self._files or {}).get(name, self.folder / f"{name}.mp4"))

    @staticmethod
    def _probe_duration(path: Path) -> float:
        result = subprocess.run([shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe", "-v", "error",
                                 "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True)
        try:
            return float(result.stdout.strip())
        except ValueError:
            return 0.0

    # Watching the recorders, to learn when each really started

    def _launch(self, name, command, watcher, stdin=None):
        process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        self._processes[name] = process
        threading.Thread(target=watcher, args=(name, process), daemon=True).start()

    def _watch_headset(self, name, process):
        for line in process.stdout:
            if "Recording started" in line and name not in self._starts:
                self._starts[name] = time.time()
            if "ERROR" in line:
                print(f"[demo] headset recording: {line.strip()}")

    def _watch_ffmpeg(self, name, process):
        # ffmpeg reports progress as "frame=  123 ..." about twice a second;
        # the first report, less the frames so far, is when capture began.
        for line in process.stdout:
            match = re.search(r"frame=\s*(\d+)", line)
            if match and name not in self._starts:
                self._starts[name] = time.time() - int(match.group(1)) / FPS
            if "Error" in line or "error" in line:
                print(f"[demo] camera recording: {line.strip()}")


# Lining up the headset view.
#
# devicectl prints "Recording started" before the Vision Pro captures its
# first frame, by a different amount each time: in three demos the headset
# view came out 0.30, 0.47 and 0.73 s ahead of the camera. Both views show
# the person moving (the headset view turns with the head), so their motion
# lines them up: the camera's start time is exact, as the helper app writes
# it when it begins recording.
MAX_HEADSET_ERROR = 1.5  # s searched either side of the start-time guess
MIN_MOTION_MATCH = 0.2  # the lowest correlation trusted; the demos matched at 0.42 to 0.47


def motion_energy(path: Path, crop: str | None = None) -> np.ndarray:
    """How much the picture changes from one frame to the next, FPS times a
    second. crop is an ffmpeg crop (w:h:x:y), to use part of the picture."""
    size = (64, 36)
    filters = (f"crop={crop}," if crop else "") + f"fps={FPS},scale={size[0]}:{size[1]}"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", filters, "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8)[: len(raw) // (size[0] * size[1]) * size[0] * size[1]]
    frames = frames.reshape(-1, size[1], size[0]).astype(np.float32)
    return np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)) if len(frames) > 1 else np.zeros(0)


def best_shift(reference: np.ndarray, other: np.ndarray, around: int = 0, spread: int = 45) -> tuple[int, float]:
    """The shift s (frames), within `spread` of `around`, at which
    other[k] best matches reference[k + s], and how well (correlation, -1 to 1)."""
    def normal(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    best = (around, -1.0)
    for s in range(around - spread, around + spread + 1):
        lo, hi = max(0, -s), min(len(other), len(reference) - s)
        if hi - lo < 3 * FPS:  # need at least 3 s of overlap
            continue
        match = float(np.mean(normal(reference[lo + s: hi + s]) * normal(other[lo:hi])))
        if match > best[1]:
            best = (s, match)
    return best


def export_views(folder: Path, files: dict, starts: dict) -> Path:
    """Write each view as its own video in <folder>/views/ (headset.mp4,
    camera.mp4 with the sound, simulator.mp4), trimmed to start and end with
    demo.mp4, for editing the views separately."""
    common_start = max(starts[name] for name in files)
    duration = min(DemoRecorder._probe_duration(path) - (common_start - starts[name]) for name, path in files.items())
    views = folder / "views"
    views.mkdir(exist_ok=True)
    bit_rates = {"headset": "16M", "camera": "8M", "simulator": "6M"}
    for name, path in files.items():
        command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", f"{common_start - starts[name]:.3f}",
                   "-i", str(path), "-t", f"{max(duration, 1.0):.3f}", "-vf", f"fps={FPS}",
                   "-c:v", "h264_videotoolbox", "-b:v", bit_rates[name], "-pix_fmt", "yuv420p"]
        command += ["-c:a", "aac"] if name == "camera" else ["-an"]
        result = subprocess.run(command + ["-y", str(views / f"{name}.mp4")], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[demo] couldn't save the separate {name} view: {result.stderr.strip()[-200:]}")
    return views


def thumbnails(path: Path, crop: str | None = None, size: tuple[int, int] = (48, 27)) -> np.ndarray:
    """Small grayscale copies of each frame, FPS a second."""
    filters = (f"crop={crop}," if crop else "") + f"fps={FPS},scale={size[0]}:{size[1]}"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-vf", filters, "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True).stdout
    frame = size[0] * size[1]
    return np.frombuffer(raw, np.uint8)[: len(raw) // frame * frame].reshape(-1, size[1], size[0]).astype(np.float32)


def picture_shift(recording: Path, video: Path, crop: str, lowest: float = -3.0, highest: float = 13.0) -> tuple[int, float]:
    """Where a recording sits in part of a finished video: the shift s
    (frames) at which recording frame k + s looks most like video frame k,
    and how different they still look (mean gray level difference, 0 to 255).
    Pictures, not motion, because the simulator view can sit still for long
    stretches, and then motion has nothing to match."""
    a, b = thumbnails(recording), thumbnails(video, crop)
    best = (0, float("inf"))
    for s in range(round(lowest * FPS), round(highest * FPS) + 1):
        start_a, start_b = max(0, s), max(0, -s)
        n = min(len(a) - start_a, len(b) - start_b)
        if n < 3 * FPS:
            continue
        difference = float(np.mean(np.abs(a[start_a:start_a + n] - b[start_b:start_b + n])))
        if difference < best[1]:
            best = (s, difference)
    return best


# Demos saved before 2026-11-29 timed the camera from when its first frame
# reached the file, not when it was taken: 205 ms later, measured with the
# helper app, which now writes the capture time itself.
OLD_CAMERA_START_DELAY = 0.205  # s


def rebuild(folder: Path) -> str:
    """Put a saved demo together again from its recordings, with the current
    timing fixes, background blur and start (when all three have begun).

    It uses the start times in starts.json. A demo saved before starts.json
    existed gets them from its first demo.mp4 instead: each recording is
    matched to its corner of that video, and the camera's start is corrected
    by OLD_CAMERA_START_DELAY. That first video is kept as demo_original.mp4.
    The new demo.mp4 replaces the copy in Results if there was one.
    """
    folder = Path(folder)
    files = {"headset": folder / "headset.mp4", "camera": folder / "camera.mov", "simulator": folder / "simulator.mp4"}
    files = {name: path for name, path in files.items() if path.exists()}
    if "camera" not in files:
        return f"{folder.name}: no camera recording, nothing to fix."
    original = folder / "demo_original.mp4"
    if not original.exists() and (folder / "demo.mp4").exists() and not (folder / "starts.json").exists():
        (folder / "demo.mp4").rename(original)
    if (folder / "starts.json").exists():
        starts = json.loads((folder / "starts.json").read_text())
    elif original.exists():
        corners = {"headset": "1280:720:0:0", "camera": "640:360:1280:0", "simulator": "640:360:1280:360"}
        offsets = {}  # each recording's time at the first video's start
        for name, path in files.items():
            shift, difference = picture_shift(path, original, corners[name])
            if difference > 10:
                return f"{folder.name}: couldn't find the {name} recording in demo_original.mp4."
            offsets[name] = shift / FPS
        callback = float((folder / "camera.mov.started").read_text())
        first_start = callback + offsets["camera"]  # the first video's start, as a wall-clock time
        starts = {name: first_start - offset for name, offset in offsets.items()}
        starts["camera"] = callback - OLD_CAMERA_START_DELAY
    else:
        return f"{folder.name}: needs starts.json or the first demo.mp4."
    recorder = DemoRecorder()
    recorder.folder = folder
    recorder._files = dict(files)
    recorder._starts = dict(starts)
    recorder._blur_camera()
    text = recorder.compose(output=folder / "demo.mp4", copy_to_results=False)
    if not text.startswith("Demo saved"):
        return f"{folder.name}: {text}"
    note = ""
    copy = RESULTS / f"Demo {folder.name}.mp4"
    if copy.exists():
        shutil.copy2(folder / "demo.mp4", copy)
        note = f" Replaced {copy.name} in Results."
    return f"{folder.name}: rebuilt demo.mp4.{note}"


def find_vision_pro() -> str | None:
    """The paired Vision Pro's device id, from devicectl, or None."""
    try:
        result = subprocess.run(["xcrun", "devicectl", "list", "devices"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in result.stdout.splitlines():
        if "vision pro" in line.lower() and "simulated" not in line.lower() and \
                ("available (paired)" in line or "connected" in line):
            match = re.search(r"[0-9A-F]{8}-[0-9A-F]{16}", line)
            if match:
                return match.group(0)
    return None


def make_label(text: str, path: Path):
    """A small dark label with white text, as a PNG to overlay on the video."""
    font = ImageFont.load_default(size=26)
    width = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=font)) + 28
    label = Image.new("RGBA", (width, 44), (0, 0, 0, 160))
    ImageDraw.Draw(label).text((14, 7), text, font=font, fill=(255, 255, 255, 255))
    label.save(path)


def main():
    import argparse

    p = argparse.ArgumentParser(description="Demo video tools.")
    p.add_argument("command", choices=["rebuild"],
                   help="rebuild: put saved demos together again with the current timing fixes and blur")
    p.add_argument("folders", nargs="+", type=Path, help="demo folders (workspace.nosync/demos/<time>)")
    args = p.parse_args()
    for folder in args.folders:
        print(rebuild(folder))


if __name__ == "__main__":
    main()
