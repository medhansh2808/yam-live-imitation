"""Use real pinned Karma profiles, mode checks and command classes on fake arms."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from openpi_control import teaching, cli
from openpi_control.types import ArmMode, PositionCommand
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps" / "stanford"))
from yam import ARMS, Arms, VIEWS


class Follower:
    capabilities = SimpleNamespace(supports_teaching=True)

    def __init__(self, grip):
        self.commands = []
        self.latest_state = SimpleNamespace(
            mode=ArmMode.HOLD, is_fresh=lambda age: True,
            joints=SimpleNamespace(position_rad=np.zeros(6), velocity_rad_s=np.zeros(6)),
            effector=SimpleNamespace(position=grip, velocity_s=0.))

    def configure_teaching(self, profile):
        assert len(profile.joints) == 7

    def enter_teaching(self):
        self.latest_state.mode = ArmMode.TEACHING

    def renew_teaching(self):
        assert self.latest_state.mode == ArmMode.TEACHING

    def hold(self):
        self.latest_state.mode = ArmMode.HOLD

    def command(self, target):
        assert isinstance(target, PositionCommand)
        self.commands.append(target)


rig = cli._configured_rig(SimpleNamespace(rig="yam_bimanual"))
assert set(rig.names) == set(ARMS)
assert {cam.name for cam in rig.cameras} == set(VIEWS)
with tempfile.TemporaryDirectory() as d:
    config = Path(d) / "config.json"
    config.write_text(json.dumps(teaching.example_config()))
    profiles = teaching.load_profiles(config, rig.names)
arms = dict(left=Follower(.25), right=Follower(.75))
bridge = Arms(arms, profiles, np.array([[-1.,1.]]*14), np.ones(14)*.02, False)
q = bridge.read()["qpos"]
bridge.float()
bridge.renewed = 0
bridge.heartbeat()
bridge.hold()
try:
    bridge.target(q, .05)
except RuntimeError:
    pass
else:
    raise AssertionError("Demo-only mode sent a position target")
bridge.enabled = True
bridge.target(q, .05)
assert [arm.commands[0].effector for arm in arms.values()] == [.25, .75]
arms["right"].latest_state.is_fresh = lambda age: False
try:
    bridge.target(q, .05)
except RuntimeError:
    assert all(len(a.commands) == 1 for a in arms.values())
else:
    raise AssertionError("Stale feedback was accepted")
print("PASS: pinned Karma rig, teaching renewal, native target ordering and stale-state rejection")
