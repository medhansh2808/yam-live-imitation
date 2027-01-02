"""Read-only Flash ALOHA feedback bridge and offline validation. No CAN imports."""
import argparse
import ast
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from openpi_control import record
from openpi_control.types import ArmCapabilities, ArmMode, ArmRole, ArmState, EffectorState, JointState


class RightFeedback:
    def __init__(self, robot, alive):
        self.robot, self.alive = robot, alive
        self.sequence = 0
        self.capabilities = ArmCapabilities(
            protocol_version=(1, 0), model="Yam", joint_names=tuple(f"joint{i}" for i in range(1,7)),
            has_effector=True, supports_direct_commands=False, supports_live_input=False,
            supports_gravity_compensation=True, supports_force_feedback=False,
            supports_move_to_ready=False)

    @property
    def latest_state(self):
        s = self.robot._joint_state
        if s is None or not self.alive(self.robot) or self.robot._gripper_index != 6:
            return None
        arrays = [np.array(getattr(s, key), dtype=float, copy=True)
                  for key in ("pos", "vel", "eff", "temp_rotor")]
        age = time.time() - float(s.timestamp)
        if not 0 <= age <= .1 or any(a.shape != (7,) or not np.isfinite(a).all() for a in arrays):
            return None
        p, v, e, t = arrays
        if not 0 <= p[6] <= 1:
            return None
        self.sequence += 1
        return ArmState(name="right", role=ArmRole.FOLLOWER,
            joints=JointState(names=self.capabilities.joint_names, position_rad=p[:6],
                velocity_rad_s=v[:6], effort_nm=e[:6], temperature_c=t[:6], current_a=np.zeros(6)),
            effector=EffectorState(position=p[6], velocity_s=v[6], effort_nm=e[6], temperature_c=t[6]),
            monotonic_timestamp=time.monotonic()-age, wall_timestamp=s.timestamp,
            sequence=self.sequence, mode=ArmMode.GRAVITY_COMPENSATION)

    def command(self, *_):
        raise RuntimeError("Read-only recording adapter")


class EpisodeKeys:
    def __init__(self, get_key):
        self.key = get_key
        self.recording = False

    def poll(self, states):
        key = self.key()
        event = record.EpisodeEvent.NONE
        if key == " ":
            event = record.EpisodeEvent.SAVE if self.recording else record.EpisodeEvent.START
            self.recording = not self.recording
        elif key in ("x", "q"):
            event = record.EpisodeEvent.DISCARD if key == "x" else record.EpisodeEvent.STOP
            self.recording = False
        return record.TeleopStep(event=event)


def simulate():
    class Sim:
        _gripper_index = 6
        age = 0.
        @property
        def _joint_state(self):
            return SimpleNamespace(pos=[0.]*6+[.75], vel=[0.]*7, eff=[0.]*7,
                temp_rotor=[22.]*7, timestamp=time.time()-self.age)
    sim = Sim()
    arm = RightFeedback(sim, lambda _: True)
    sim.age = .2
    assert arm.latest_state is None
    sim.age = 0
    keys = iter([" ", "", "x", " ", "", " ", "q"])
    sink = record.MemorySink()
    record.record_session(arms={"right":arm}, source=EpisodeKeys(lambda: next(keys, "q")),
                          sink=sink, cameras={}, task="offline", fps=30)
    assert len(sink.episodes) == 1 and sink.discarded == 1
    frame = sink.episodes[0][0]
    np.testing.assert_allclose(frame["observation.state"], [0.]*6+[.25])
    np.testing.assert_allclose(frame["action"], frame["observation.state"])
    print("PASS: simulated right arm, stale feedback, discard/save, Karma gripper convention")


def audit(root):
    # Read the exact checkout selected by the local recorder, never import the SDK.
    sdk = root / "src/hardware/i2rt-sdk/i2rt/robots"
    print("SDK:", sdk.resolve())
    for name in ("get_robot.py", "motor_chain_robot.py"):
        path = sdk / name
        code = path.read_text()
        ast.parse(code)
        print(name)
        for i, line in enumerate(code.splitlines(), 1):
            if any(k in line.lower() for k in ("gravity_comp", "gravity_scale", "gravity_multiplier",
                    "zero_gravity", "damping", "watchdog", "velocity_limit", "friction_comp",
                    "joint_limits(", "timeout", "gravity_kd")):
                print(i, line.strip()[:180])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["right"], default="right")
    p.add_argument("--rig", choices=["yam_bimanual"], default="yam_bimanual")
    p.add_argument("--interface", choices=["right=can_right"], default="right=can_right")
    p.add_argument("--backend", choices=["flash-aloha"], required=True)
    p.add_argument("--check", action="store_true", required=True, help="Offline only")
    p.add_argument("--flash-aloha", type=Path, default=Path.home()/"flash-aloha")
    p.add_argument("--simulate-only", action="store_true")
    args = p.parse_args()
    simulate()
    if not args.simulate_only:
        audit(args.flash_aloha)
