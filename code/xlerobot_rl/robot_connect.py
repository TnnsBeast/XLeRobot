"""Connect to a real robot without questions in the terminal.

XLeRobot's connect() asks in the terminal whether to restore the motor
calibration from its file, and runs the interactive calibration when there
is no file. Tools started from XLeRobot Control have no terminal to answer
in (their input is the app's command stream), so they would wait forever.

connect_robot() answers "restore from file" itself, and refuses to start
when there is no calibration file: calibrating needs a person moving the
joints, so it runs on its own (lerobot-calibrate, or Robot setup in the app).
"""

import builtins
from contextlib import contextmanager
from pathlib import Path


class NotCalibratedError(RuntimeError):
    pass


def connect_robot(robot) -> None:
    calibration = getattr(robot, "calibration_fpath", None)
    if calibration is None or hasattr(robot, "world"):  # simulated robots have nothing to calibrate
        robot.connect()
        return
    if not Path(calibration).is_file():
        raise NotCalibratedError(
            f"The robot's motors aren't calibrated yet: there is no {calibration}. Calibrate them first, "
            f"with Robot setup > Calibrate in XLeRobot Control or lerobot-calibrate, using the same robot id.")
    with _answer_prompts(""):
        robot.connect()


@contextmanager
def _answer_prompts(answer: str):
    """Answer input() prompts with `answer` (Return: restore the calibration from its file)."""
    original = builtins.input

    def automatic(prompt: str = "") -> str:
        print(f"{prompt}(answered automatically: restore from file)", flush=True)
        return answer

    builtins.input = automatic
    try:
        yield
    finally:
        builtins.input = original
