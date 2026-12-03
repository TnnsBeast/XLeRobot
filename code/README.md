# XLeRobot RL code

This folder has RL tasks for XLeRobot in MuJoCo, and scripts to train and evaluate policies on this Mac. Everything runs on the CPU, in the environment at `workspace.nosync/.venv`.

The folder lives in git at `~/Developer/XLeRobot/code` (github.com/TnnsBeast/XLeRobot) and is linked into the workspace as `workspace.nosync/code`, where the environment's editable installs point. The code finds the workspace (repos, datasets, checkpoints) from the running Python environment, not from its own location; set `XLEROBOT_WORKSPACE` to override.

Run the commands below from `~/Documents/XLeRobot/workspace.nosync`, with the environment active:

```fish
source .venv/bin/activate.fish
```

## Tasks

| Task | What the robot does | Control | Training time on this Mac |
| --- | --- | --- | --- |
| `XLeRobotReach-v0` | Moves one gripper to a random point and holds it there. | Joint targets | About 7 minutes for 3 million steps: 100% success |
| `XLeRobotPickCube-v0` | Picks a 3 cm cube off a table and lifts it to a goal point. | Grasp point target, through inverse kinematics | About 13 minutes for 3 million steps: 93% success |

Both tasks use the robot's left arm by default. To use the right arm, add `--env-kwargs '{"arm": "right"}'` when you train.

### Physics randomization

With `randomize`, these physics values change at the start of every episode. They are multiplied by a random factor:

- **Arm motors:** stiffness ×0.8 to 1.2, armature ×0.7 to 1.3, joint friction ×0.5 to 1.5.
- **Cube (pick task only):** mass ×0.5 to 2, friction ×0.7 to 1.3, size ×0.85 to 1.15.

Nobody has measured these values on the real robot, so a policy that works across the ranges has a better chance there. To train with randomization:

```fish
python -m xlerobot_rl.train --env XLeRobotPickCube-v0 --env-kwargs '{"randomize": true}' --run-name pick_randomized
```

To test any policy on randomized physics, add `--env-kwargs '{"randomize": true}'` to `evaluate`. The ranges are at the top of `envs/base.py` and `envs/pick_cube.py`.

## Train

```fish
python -m xlerobot_rl.train --env XLeRobotReach-v0 --timesteps 3000000 --run-name reach_v2
```

Each run writes to `checkpoints/<run name>/`: the best and final policies, checkpoints, and TensorBoard logs. Run `python -m xlerobot_rl.train --help` for all the settings.

To watch the robot while it trains, add `--watch`:

```fish
python -m xlerobot_rl.train --env XLeRobotPickCube-v0 --timesteps 4000000 --run-name pick_watch --watch
```

A window plays one 5-second episode after another, at real speed, with the newest policy. Training saves that policy every 20,000 steps (`--latest-every`), so each episode shows a slightly better robot. The corner text and the terminal show how many steps the policy has trained and how recent episodes went. The window runs in its own process, so it doesn't slow training. To watch a run that's already going, run `python -m xlerobot_rl.watch <run name>` in a second terminal.

To see training graphs, run this in a second terminal and open http://localhost:6006:

```fish
tensorboard --logdir ~/Documents/XLeRobot/workspace.nosync/checkpoints
```

The most useful graphs are `eval/success_rate` and `eval/mean_reward`.

## Evaluate

```fish
python -m xlerobot_rl.evaluate reach_v2              # success rate over 100 episodes
python -m xlerobot_rl.evaluate reach_v2 --video      # save an MP4 to checkpoints/reach_v2/videos/
python -m xlerobot_rl.evaluate reach_v2 --live       # watch it in a window
```

Add `--camera head` to record from the robot's head camera instead of the front camera.

## Imitation learning with LeRobot

The real XLeRobot learns mostly by imitation: you record demonstrations, then train a LeRobot policy such as ACT on them. A policy like that sees only camera images and joint angles, so it can run on the real robot. You can practice the whole workflow in simulation, with the scripted pick policy doing the demonstrating.

### The data format matches the real robot

Sim datasets use the same format as LeRobot's `xlerobot` robot with `use_degrees=True` (see `lerobot_format.py`):

- **`observation.state` and `action`:** 17 values with the real robot's names and order: left arm (6), right arm (6), head (2), base speeds (3). Arm and head joints are in degrees, and the grippers go from 0 (closed) to 100 (open).
- **Joint zero points and directions:** in the default `xlerobot` convention, they match the real robot's. Shoulder lift is 90° minus the sim angle, and elbow flex is the sim angle minus 90°. These come from XLeRobot's own arm kinematics, which its real-robot scripts use. Driving the sim arm with that kinematics puts the wrist within 0.1 mm of the target, and the gripper stays level. Shoulder pan, wrist roll, the head and the grippers have nothing to check them against yet; check them on a real arm when the kit arrives. Each dataset records its convention in `xlerobot_sim.json`.
- **Cameras:** `observation.images.head` and `observation.images.left_wrist`.
- **Rate:** 30 frames per second, like `lerobot-record`.

### The task can be set up on a real table

The datasets use the pick task's lift mode (`goal_mode="lift"`): grasp the cube and lift it at least 7 cm, with no goal marker. The default point mode has a floating green marker that doesn't exist in real life.

On a real table, a cube lands at any angle. `--cube-yaw 45` turns each cube by a random angle up to 45° either way. The robot then has to turn its wrist so the jaws close on two opposite faces. The scripted expert does this, and succeeds in 100% of episodes (98% with randomized physics). `eval_lerobot.py` takes the same option, and `xlerobot_sim` has `--robot.cube_yaw_deg`.

### Steps

1. Record 100 successful demonstrations, with randomized physics (about 10 to 15 minutes):

   ```fish
   python -m xlerobot_rl.record_lerobot --episodes 100 --name lift_cube --randomize
   ```

   The dataset goes to `datasets/lift_cube/`. If you can, run it in the foreground: twice, a recording run in the background stopped at episode 28 and left the dataset unfinished. The cause is unknown. Rendering uses the GPU, so recording is much slower while ACT trains.

2. Train ACT on the Mac's GPU (about 80 minutes for 20,000 steps on an otherwise idle Mac):

   ```fish
   lerobot-train \
     --dataset.repo_id=local/lift_cube \
     --dataset.root=datasets/lift_cube \
     --policy.type=act --policy.device=mps --policy.push_to_hub=false \
     --policy.chunk_size=30 --policy.n_action_steps=15 \
     --output_dir=checkpoints/act_lift_v2 --job_name=act_lift_v2 \
     --steps=20000 --batch_size=16 --save_freq=5000
   ```

   `chunk_size=30` makes ACT predict 1 second of actions at a time, and `n_action_steps=15` makes it plan again every half second. ACT's default predicts 100 steps, more than half an episode. In the first lift run, the policy succeeded 90% of the time after 5,000 steps.

   When Claude Code runs this command, add `--num_workers=0`. PyTorch's data-loading workers use a helper program that its sandbox blocks. ACT's image network starts from ImageNet weights, which are already downloaded to `~/.cache/torch/hub/checkpoints/`.

3. Check the policy in the simulator. This prints a success rate and saves a video:

   ```fish
   python -m xlerobot_rl.eval_lerobot act_lift_v2 --video
   ```

4. Run it through LeRobot's deployment tool, the way you'll run it on the real robot (see the next section).

When LeRobot reads a dataset, macOS may print a warning that a class "is implemented in both" PyAV's ffmpeg library and Homebrew's. LeRobot loads both copies. So far it has caused no problems.

## The simulated robot for LeRobot's tools

`plugins/lerobot_robot_xlerobot_sim` adds a robot type, `xlerobot_sim`, to LeRobot. It has the same 17 joint values, units and camera names as the real `xlerobot`. So LeRobot's own tools drive it just like the real robot, and the command you test in simulation is the command you'll run on the real one. For example, to run a policy with LeRobot's deployment tool and watch it in a window:

```fish
lerobot-rollout --strategy.type=base --robot.type=xlerobot_sim \
  --policy.path=checkpoints/act_lift_v2/checkpoints/last/pretrained_model \
  --task="Pick up the red cube and lift it." --duration=60
```

On the real robot, the same command uses `--robot.type=xlerobot` with its ports and cameras instead.

Nobody resets the scene in simulation, so `xlerobot_sim` starts a new attempt every 5 seconds (`--robot.episode_seconds`). It puts the arm back and the cube in a new spot, and prints whether each attempt succeeded. Other settings include `--robot.show_viewer=false` and `--robot.randomize=true`.

`--robot.joint_convention` must match the dataset the policy learned from. It defaults to `xlerobot`, the real robot's convention. The first lift policy, `act_lift_v1`, learned from a dataset in the `sim` convention, so it needs `--robot.joint_convention=sim`.

### Practice with XLeRobot's own control scripts

XLeRobot's example scripts in `repos/XLeRobot/software/examples/` drive the real robot. `xlerobot_teleop_sim.py` runs one of them unchanged on `xlerobot_sim`. For example, to drive both arms with XLeRobot's keyboard script:

```fish
python code/xlerobot_teleop_sim.py repos/XLeRobot/software/examples/4_xlerobot_teleop_keyboard.py
```

A window shows the simulated robot, and the Rerun app opens to show its data. The script prints its key bindings. It reads keys system-wide through LeRobot's keyboard teleoperator, so the first time, macOS may ask you to let your terminal monitor input (System Settings > Privacy & Security > Input Monitoring). The simulated base doesn't move. Press Ctrl+C to stop.

Because the joint conventions match, the script's arm math works the same way in the simulator as on the real arm.

## Vision Pro teleop

Control both arms with your hands from the Vision Pro, while you watch the robot's head camera. It works with a simulated playground now (cubes and a bin, or a towel) and with the real robot later, and it records LeRobot datasets from buttons in the headset. Start it with:

```fish
python -m xlerobot_rl.vr.teleop --viewer
```

`vr/README.md` explains the controls, scenes, recording and the real robot. `vr/visionos/README.md` explains how to build and install the app. `python -m xlerobot_rl.vr.selftest` checks the whole Mac side without a headset.

## Files

| File | What it has |
| --- | --- |
| `xlerobot_rl/model.py` | Builds the MuJoCo model from the XLeRobot repo and adds grasp points, head motors, cameras, a target marker, a table and a cube. It also fixes the arm problems listed below. |
| `xlerobot_rl/envs/base.py` | Shared setup for all tasks: arm lookups and rendering. |
| `xlerobot_rl/envs/reach.py` | The reach task. |
| `xlerobot_rl/envs/pick_cube.py` | The pick task. |
| `xlerobot_rl/ik.py` | Inverse kinematics: joint angles for a grasp point position and gripper direction. |
| `xlerobot_rl/scripted.py` | A scripted pick policy that uses the true cube position. It succeeds in all of 50 test episodes. |
| `xlerobot_rl/train.py` | PPO training with Stable-Baselines3. |
| `xlerobot_rl/evaluate.py` | Success rate, videos and live viewing for PPO policies. |
| `xlerobot_rl/watch.py` | A live window that plays the newest policy of a run while it trains. |
| `xlerobot_rl/record_lerobot.py` | Records scripted demonstrations as a LeRobot dataset in the real robot's format. |
| `xlerobot_rl/eval_lerobot.py` | Runs a trained LeRobot policy, such as ACT, in the simulator. |
| `xlerobot_rl/lerobot_format.py` | Converts between the sim and the real XLeRobot's 17-value LeRobot format. |
| `plugins/lerobot_robot_xlerobot_sim/` | The `xlerobot_sim` robot type for LeRobot's tools. |
| `xlerobot_rl/utils.py` | Shared folder paths and MP4 writing. |
| `xlerobot_rl/check.py` | A 10-second self-check: run `python -m xlerobot_rl.check` after changing the model or a task. |
| `xlerobot_mujoco_mac.py` | The keyboard-driven MuJoCo demo, adapted for a Mac. |
| `maniskill_keyboard_demo.py` | Runs XLeRobot's ManiSkill keyboard demo with the viewer's W/A/S/D camera keys turned off. Run it with `.venv-maniskill/bin/python`. |
| `xlerobot_teleop_sim.py` | Runs one of XLeRobot's real-robot control scripts on the simulated robot. |
| `xlerobot_rl/mirror.py` | Poses the simulated robot like a real one, live, to check the joint conventions. |
| `xlerobot_rl/playground.py` | A free-play simulated world with both arms and a moving base: cubes and a bin, a towel, or an empty table. |
| `xlerobot_rl/vr/` | The Mac side of Vision Pro teleop. See `vr/README.md`. |
| `vr/` | The teleop guide and protocol, and `vr/visionos`, a link to the Vision Pro app in `~/Developer/XLeRobot/visionos/` (outside iCloud, where Xcode works). |
| `tests/test_vr.py` | Unit tests for Vision Pro teleop. Run them with `python -m pytest code/tests -q`. |

## Changes to the repo's robot model

The XLeRobot repo's MuJoCo model has some problems. `model.py` fixes them when it loads the model, and leaves the repo files unchanged:

- **Head:** the head joints have no motors, so the head falls forward. `model.py` adds two position motors, like the real robot's two head servos.
- **Arm joint settings:** the repo defines joint armature and friction in a default class that the arm joints don't use. Armature is the extra inertia a servo's gearbox adds. Without it, the simulation becomes unstable when a motor target jumps. `model.py` applies the intended values.
- **Motor strength:** the repo lets each arm motor push with 35 Nm. The real STS3215 servo gives about 3 Nm, so `model.py` uses 3.5 Nm, and 1 Nm for the gripper.
- **Grasping:** the default contacts are soft, so the jaws sink into a light cube and squeeze it out. `model.py` makes the jaw and cube contacts harder, and gives the jaw a smaller armature so it doesn't bounce off the cube.
- **Names:** the repo names the robot's left arm `_R` and the right arm `_L`. This code uses the robot's own left and right.

## Add a task

1. Copy `envs/reach.py` or `envs/pick_cube.py` to a new file in `envs/`. Subclass `XLeRobotEnv`, which handles the model, the arm and rendering.
2. Write `reset()`, `step()`, the observation and the reward. Put `is_success` in the `info` dictionary, so training and evaluation report a success rate.
3. Register the task in `xlerobot_rl/__init__.py`.
4. Check it with Gymnasium's checker, then train it:

   ```fish
   python -c "import gymnasium as gym, xlerobot_rl; from gymnasium.utils.env_checker import check_env; check_env(gym.make('YourTask-v0').unwrapped)"
   ```

After any change to `model.py` or a task, run `python -m xlerobot_rl.check`. It confirms that both tasks still pass Gymnasium's checker and that the scripted expert still picks the cube.

If a task needs a new object, add it in `build_spec()` in `model.py`, the way the table and cube are added.

## Limits

- **Physics values are estimates.** Nobody has measured the armature, friction, motor gains or contact settings on the real robot. Physics randomization helps, but a policy trained here still won't transfer to the real arm without more work, such as measuring the real servos.
- **The tasks use the true object positions.** The real robot would need to find the cube with its cameras. The model has a head camera, so camera-based tasks are possible, but training them on a CPU is much slower.
- **The base and the other arm stay still.** No task uses the wheels or both arms yet.
- **Wrong model for a two-wheel kit.** The model has the three-omni-wheel base. If your kit has the two-wheel base, the base differs, but the arms are the same.
