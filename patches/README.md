# Patches to other repos

## xlerobot-2wheels.patch

Fixes to XLeRobot's two-wheel robot code (`software/src/robots/xlerobot_2wheels/`), on top of upstream commit `de51ed3` (github.com/Vector-Wangel/XLeRobot, November 16, 2026). The workspace clone at `~/Documents/XLeRobot/workspace.nosync/repos/XLeRobot` has them as uncommitted changes. The plugin folder `software/plugins/lerobot_robot_xlerobot_2wheels/lerobot_robot_xlerobot_2wheels` is a link to that source folder, so there is only one copy.

What the patch changes:

- **A crash fix** for XLeRobot issue #166. With a step limit (`max_relative_target`), `send_action` looked up present positions with ".pos" keys, and LeRobot's clamp rejected a whole-number limit such as the app's 5. Every real session crashed on its first command.
- **A `wheels` setting** (default true). False runs the arms and head without the wheel servos (IDs 9 and 10). The robot still reports `x.vel` and `theta.vel`, as 0, and ignores drive commands.
- **No jump when the motors turn on.** `configure()` sets each joint's Goal_Position to its present position before it turns the torque on, so a joint can't jump to an old target.

To apply it to a fresh clone:

```fish
cd ~/Documents/XLeRobot/workspace.nosync/repos/XLeRobot
git checkout de51ed3
git apply ~/Developer/XLeRobot/patches/xlerobot-2wheels.patch
```

To check it, run `.venv/bin/python -m pytest code/tests/test_xlerobot_2wheels.py` from `workspace.nosync`.

After changing that code, save the patch again:

```fish
git -C ~/Documents/XLeRobot/workspace.nosync/repos/XLeRobot diff > ~/Developer/XLeRobot/patches/xlerobot-2wheels.patch
```
