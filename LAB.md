# First supervised YAM session

Finish the [install and motor-free checks](README.md) first. Use a second operator at the keyboard while the demonstrator handles both arms. The keyboard cannot replace the independent hardware stop.

## 1. Bring up the rig separately

Follow the [pinned Karma bring-up guide](https://github.com/SRA-VJTI/karma/blob/30578d8ce5a394f9056ff7a9fabdb5e0d9c73946/docs/flash-yam.md). Use `bash run.sh karma` in place of `uv run karma`.

- Fit the handles with power isolated. Verify mounting, full jaw travel, camera visibility, cable clearance and payload compensation. Check each side separately.
- Identify left and right CAN adapters physically. Names can swap. Configure the buses per Karma. Keep motor timeouts and native protection enabled.
- With other controllers stopped, generate a readiness report and an **uncalibrated** teaching profile. These commands do not start a teaching session.

```bash
mkdir -p runs
bash run.sh karma doctor --rig yam_bimanual --report runs/doctor.json
bash run.sh karma teach --write-config runs/teaching.json
cp -n limits.template.json runs/limits.json
```

Use the Karma guide's supervised one-arm checks before bimanual practice. Verify gravity support, joint directions, teaching lease expiry, gripper direction, hold, shutdown and hardware stop. Support both arms before any shutdown. Never run two controllers on the same arm. Close Karma practice before opening the actor.

Fill every null in `runs/limits.json` using lab-approved operating limits for the mounted rig. Each row of `bounds` is [min, max] in the native joint frame, left joints 1–6, left gripper, right joints 1–6, right gripper. Both grippers use [0,1], open at 1. `rad_s` is the shared joint speed cap. `grip_s` is normalized travel per second. The seven acceleration caps are six rad/s² values and one normalized gripper acceleration per second squared, shared by both sides. Choose the more restrictive verified caps when sides differ. Startup rejects missing values. The limits complement Karma protections.

## 2. Start a fresh session

Use a private, random token shared by both shells. For two machines transfer the token securely and run `ssh -N -L 8299:127.0.0.1:8299 USER@GPU_HOST` from the robot PC. Never expose the learner socket publicly. For one computer skip SSH.

```bash
# Once on the GPU host, outside the repo
(umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > ~/.yam-session-token)
# In both shells, after provisioning the same file
export LI_TOKEN="$(cat ~/.yam-session-token)"
# GPU shell
bash run.sh learner --run runs/pick-001 --micro 60
```

A new run waits for demonstrations. Reuse the same run directory to restore its committed episodes, normalization and latest checkpoint. Start a new one after changing task, camera placement, gripper convention or limits. Confirm the benchmark passed with the chosen microbatch first.

## 3. Practice and record

**This step energizes both arms.** Example for RealSense cameras. Replace every device value. For UVC use `--camera top=/dev/videoN` and equivalent wrist options. Keep the independent stop accessible. Hold and support the arms before exit. During the control loop, loss of focus, stale feedback or rejected chunks request HOLD and latch a fault. Verify both arms physically. There is no automatic resume. Support both arms before F10. Ctrl+C, a failed hold or a process error can still de-energize in place without parking.

```bash
# Robot shell, from repo root with LI_TOKEN set
bash run.sh live --hardware --config runs/teaching.json --limits runs/limits.json \
  --interface left=LEFT_BUS --interface right=RIGHT_BUS \
  --camera-serial top=TOP_SERIAL --camera-serial left_wrist=LEFT_SERIAL \
  --camera-serial right_wrist=RIGHT_SERIAL
```

Default mode permits manual teaching only. All shortcuts are in the focused pygame window. Karma's own terminal bindings are unchanged. Use F-lock if necessary.

| Phase | F6 | F7 | F8 |
| --- | --- | --- | --- |
| IDLE | Ready at current pose | | |
| READY | Start episode | Double tap to discard pending episode | Toggle next start when policy is ready and motion enabled |
| HUMAN | Mark success | End unsuccessfully | Hand back to ready policy when motion enabled |
| POLICY / PRIMING | Mark success | End unsuccessfully | Take over, hold until settled, then guide |
| RESET | Enter manual repositioning | | Keep current pose |
| GUIDE | Hold here | | |
| OFFER | Replay if sufficiently close to start | Double tap to discard | Skip replay |
| REPLAY | Stop | Stop | Stop |
| REVIEW | Accept completed replay | Reject | |

During normal operation F10 or Escape exits and powers down. A latched fault accepts F10 only. No automatic park. Only finished pending episodes are committed on normal exit. An open episode is lost. During normal operation the previous pending episode commits on starting the next one or before a replay. Check the learner's episode count and `episodes.jsonl` before ending a session. Wait for the controller to finish uploading before closing the learner.

## 4. Supervised policy trials

After manual teaching and the bench tests, verify ten qualifying demonstrations, nonzero update count, acceptable inference latency and matching camera crops. Start with an empty workspace and low verified limits. Deliberately adding `--allow-motion` to the live command enables both policy and replay targets. Start with a supervised demo and review replay before attempting autonomous starts. A ready policy has compiled, which says nothing about skill. Keep people clear of commanded motion. Confirm hold and the transition into teaching before physically guiding a correction. Rehearse takeover and shutdown first. Reject poor episodes.

In this adaptation the operator repositions the arms manually during RESET. If the replay pose check fails, skip replay. There is no automatic move back to a stored joint pose. The training and inference process keeps running on the GPU after the actor exits.
