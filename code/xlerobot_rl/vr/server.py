"""The TCP server the Vision Pro app connects to.

The server runs an asyncio event loop in its own thread, so the robot's
control loop can stay a plain loop. The control loop reads the newest hand
data and the queued button presses, and sends camera frames and status
through these thread-safe methods:

    latest_hands(), pop_commands(), latest_drive(), send_json(), send_frame()

One app is connected at a time. A new connection replaces the old one. The
server also advertises itself with Bonjour, using the dns-sd tool that comes
with macOS, so the app finds the Mac without typing an address.
"""

import asyncio
import collections
import json
import shutil
import socket
import subprocess
import threading
import time

from xlerobot_rl.vr import protocol

# Drop a video frame when this many bytes are still waiting to go out. Over a
# slow link, sending every frame would queue them and the delay would grow.
MAX_SEND_BUFFER = 256 * 1024


class TeleopServer:
    def __init__(self, port: int = protocol.PORT, host: str = "0.0.0.0", bonjour: bool = True,
                 name: str | None = None, verbose: bool = True):
        self.port = port
        self.host = host
        self.bonjour = bonjour
        self.name = name or f"XLeRobot on {socket.gethostname().split('.')[0]}"
        self.verbose = verbose
        # Sent to each app right after its hello. The control loop sets it
        # before start().
        self.welcome: dict = {"type": "welcome", "version": protocol.VERSION}

        self._lock = threading.Lock()
        self._hands = None  # (message, time received)
        self._drive = (0.0, 0.0, 0.0)  # forward, turn, time received
        self._commands = collections.deque()
        self._hello = None
        self._peer: str | None = None  # the connected app's address
        self._writer = None
        self._connection_id = 0
        self._loop = None
        self._thread = None
        self._bonjour_process = None
        self._ready = threading.Event()
        self._start_error = None
        self.frames_sent = 0
        self.frames_dropped = 0
        self._listen = True

    # Starting and stopping

    def start(self, listen: bool = True) -> None:
        """Start the event loop thread. With listen=False, don't open the TCP
        port; tests then hand the server a connected socket with attach()."""
        self._listen = listen
        self._thread = threading.Thread(target=self._run, name="teleop-server", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5)
        if self._start_error is not None:
            raise self._start_error
        if self.bonjour and listen:
            self._start_bonjour()

    def attach(self, sock: socket.socket) -> None:
        """Serve an already connected socket, as if the app had connected to it."""
        async def serve():
            reader, writer = await asyncio.open_connection(sock=sock)
            await self._handle_client(reader, writer)

        asyncio.run_coroutine_threadsafe(serve(), self._loop)

    def stop(self) -> None:
        if self._bonjour_process is not None:
            self._bonjour_process.terminate()
            self._bonjour_process = None
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=2)

    # Thread-safe access for the control loop

    @property
    def connected(self) -> bool:
        return self._writer is not None

    @property
    def connection_id(self) -> int:
        """Goes up by one with every new connection, so the caller can spot reconnects."""
        return self._connection_id

    @property
    def hello(self) -> dict | None:
        return self._hello

    @property
    def peer(self) -> str | None:
        """The connected app's address and port, or None."""
        return self._peer if self._writer is not None else None

    def add_command(self, command: dict) -> None:
        """Queue a command as if the app had sent it (for a control app on the Mac)."""
        with self._lock:
            self._commands.append({"type": "command", **command})

    def latest_hands(self, max_age: float = 0.25) -> dict | None:
        """The newest hands message, or None if there is none newer than max_age seconds."""
        with self._lock:
            if self._hands is None or time.monotonic() - self._hands[1] > max_age:
                return None
            return self._hands[0]

    def latest_drive(self, max_age: float = 0.3) -> tuple[float, float]:
        """The joystick's forward and turn values, or zeros if the last message is stale."""
        with self._lock:
            forward, turn, received = self._drive
        if time.monotonic() - received > max_age:
            return 0.0, 0.0
        return forward, turn

    def pop_commands(self) -> list[dict]:
        with self._lock:
            commands = list(self._commands)
            self._commands.clear()
        return commands

    def send_json(self, message: dict) -> None:
        if self._loop is not None and self._writer is not None:
            self._loop.call_soon_threadsafe(self._write, protocol.encode_json(message), False)

    def send_raw(self, data: bytes) -> None:
        """Send an already framed message, such as mesh data. Never dropped."""
        if self._loop is not None and self._writer is not None:
            self._loop.call_soon_threadsafe(self._write, data, False)

    def send_frame(self, camera: str, jpeg: bytes, width: int, height: int, seq: int, t: float) -> None:
        if self._loop is not None and self._writer is not None:
            data = protocol.encode_video(camera, seq, jpeg, width, height, t)
            self._loop.call_soon_threadsafe(self._write, data, True)

    # The event loop thread

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        server = None
        if self._listen:
            try:
                server = self._loop.run_until_complete(
                    asyncio.start_server(self._handle_client, self.host, self.port)
                )
            except OSError as error:
                self._start_error = error
                self._ready.set()
                return
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            if server is not None:
                server.close()
            self._loop.close()

    def _write(self, data: bytes, droppable: bool):
        writer = self._writer
        if writer is None or writer.is_closing():
            return
        if droppable:
            if writer.transport.get_write_buffer_size() > MAX_SEND_BUFFER:
                self.frames_dropped += 1
                return
            self.frames_sent += 1
        writer.write(data)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        peer = writer.get_extra_info("peername")
        peer = f"{peer[0]}:{peer[1]}" if isinstance(peer, tuple) else "a local socket"
        sock = writer.get_extra_info("socket")
        if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._writer is not None:
            self._log(f"New connection from {peer}; closing the old one.")
            self._writer.close()
        self._writer = writer
        self._peer = peer
        self._connection_id += 1
        my_id = self._connection_id
        self._log(f"Vision Pro connected from {peer}.")
        try:
            while True:
                kind, payload = await protocol.read_message(reader)
                if kind != protocol.KIND_JSON:
                    continue  # the app sends only JSON
                self._dispatch(json.loads(payload), writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except (protocol.ProtocolError, json.JSONDecodeError, UnicodeDecodeError) as error:
            self._log(f"Closing the connection after a bad message: {error}")
        finally:
            writer.close()
            if self._connection_id == my_id:
                self._writer = None
                with self._lock:
                    self._hands = None
                    self._drive = (0.0, 0.0, 0.0)
                    # The control loop sees this and disengages both arms.
                    self._commands.append({"type": "command", "action": "stop", "reason": "disconnected"})
                self._log("Vision Pro disconnected.")

    def _dispatch(self, message: dict, writer: asyncio.StreamWriter):
        kind = message.get("type")
        now = time.monotonic()
        if kind == "hands":
            with self._lock:
                self._hands = (message, now)
        elif kind == "command":
            with self._lock:
                self._commands.append(message)
        elif kind == "drive":
            forward = float(message.get("forward", 0.0))
            turn = float(message.get("turn", 0.0))
            with self._lock:
                self._drive = (max(-1.0, min(1.0, forward)), max(-1.0, min(1.0, turn)), now)
        elif kind == "ping":
            writer.write(protocol.encode_json({"type": "pong", "id": message.get("id"), "t": message.get("t")}))
        elif kind == "hello":
            self._hello = message
            simulated = " with simulated hands" if message.get("simulated_hands") else ""
            self._log(f"App: {message.get('app')} {message.get('version')} on {message.get('device')}{simulated}.")
            writer.write(protocol.encode_json(self.welcome))

    # Bonjour

    def _start_bonjour(self):
        if shutil.which("dns-sd") is None:
            self._log("dns-sd not found, so the app won't find this Mac by itself. Type the address instead.")
            return
        self._bonjour_process = subprocess.Popen(
            ["dns-sd", "-R", self.name, protocol.SERVICE_TYPE, "local", str(self.port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _log(self, text: str):
        if self.verbose:
            print(f"[teleop server] {text}", flush=True)


def local_addresses() -> list[str]:
    """This Mac's IPv4 addresses on the local network, to type into the app."""
    addresses = []
    for interface in ("en0", "en1", "en2", "bridge100"):
        try:
            result = subprocess.run(["ipconfig", "getifaddr", interface], capture_output=True, text=True, timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            continue
        address = result.stdout.strip()
        if address and address not in addresses:
            addresses.append(address)
    return addresses
