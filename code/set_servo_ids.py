"""Give the four XLeRobot 0.4.0 base-kit servos their IDs: head 7 and 8, wheels 9 and 10.

New STS3215 servos all answer at ID 1, and the arms already use IDs 1 to 6, so each
new servo needs its own ID before it goes on a shared chain. This replaces the
Windows tool in the WowRobo video and the Bambot web page in the XLeRobot docs.

Connect one servo at a time to a control board with 12 V power and USB to the Mac.
The script asks before each servo. Label each servo with its ID after it is set.

    .venv/bin/python code/set_servo_ids.py --port /dev/tty.usbmodemXXXX
    .venv/bin/python code/set_servo_ids.py --port /dev/tty.usbmodemXXXX --only wheel_left

Find the port with `lerobot-find-port`.
"""

import argparse

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

SERVOS = {
    "head_pan": 7,     # head_motor_1, on the left arm's board
    "head_tilt": 8,    # head_motor_2, on the left arm's board
    "wheel_left": 9,   # base_left_wheel, on the right arm's board
    "wheel_right": 10, # base_right_wheel, on the right arm's board
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", required=True, help="Serial port of the control board.")
    parser.add_argument("--only", choices=SERVOS, nargs="+", help="Set only these servos.")
    args = parser.parse_args()

    names = args.only or list(SERVOS)
    bus = SerialMotorsBus(
        port=args.port,
        motors={name: Motor(SERVOS[name], "sts3215", MotorNormMode.RANGE_M100_100) for name in names},
    )
    for name in names:
        input(f"\nConnect ONLY the {name} servo (it gets ID {SERVOS[name]}) and press Enter.")
        bus.setup_motor(name)
        print(f"Done: {name} now answers at ID {SERVOS[name]}. Write '{SERVOS[name]}' on it.")
    if bus.is_connected:
        # Only the last servo is still attached, so don't write to the others.
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
