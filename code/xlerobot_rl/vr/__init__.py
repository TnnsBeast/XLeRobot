"""Vision Pro teleop: the Mac side.

The Vision Pro app sends hand and head tracking. This package turns it into
joint targets for the real or simulated XLeRobot and streams the robot's
cameras back. The message format is in code/vr/PROTOCOL.md.

Start it with:

    python -m xlerobot_rl.vr.teleop
"""
