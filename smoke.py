"""Exercise real upstream episode serialization and online data selection, no motors."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pygame
import episode
import live
from learner.data import bc_rows
from yam import Cameras, VIEWS

assert set(live.li.KEYS) == {pygame.K_F6, pygame.K_F7, pygame.K_F8}


def sample(i):
    return dict(time=i / 20, image=np.full((128, 128, 9), i, np.uint8),
                qpos=np.full(14, i / 100, np.float32), qvel=np.zeros(14, np.float32),
                views={})


def demo():
    ep = episode.Episode(1, 20)
    for i in range(25):
        if i in (12, 15):
            ep.boundary(sample(i), "handoff")
        if 12 <= i < 15:
            ep.begin(sample(i), "policy", command=sample(i + 1)["qpos"])
        else:
            ep.begin(sample(i), "human")
        ep.finish(sample(i + 1))
    return ep


def check():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "episode.hdf5"
        path.write_bytes(demo().to_bytes("success"))
        ep = episode.load(path)
    norm = dict(mean=np.zeros(14), std=np.ones(14))
    rows = bc_rows(ep, dict(qpos=norm, action=norm), 5)
    assert len(rows["images"]) == 22
    assert list(rows["valid"][11]) == [1, 0, 0, 0, 0]
    assert rows["images"][12, 0, 0, 0] == 15
    np.testing.assert_allclose(rows["actions"][0, 0], .01)
    readers = {}
    for i, name in enumerate(VIEWS):
        frame = np.full((160, 200, 3), i, np.uint8)
        get = lambda f=frame: f
        readers[name] = SimpleNamespace(latest=get, wait_for_frame=get, pixel_format="rgb8")
    img = Cameras(readers).read()["image"]
    assert img.shape == (128, 128, 9)
    assert list(img[0, 0, ::3]) == [0, 1, 2]
    # Exercise a full manual demo, reset, policy start and intervention without hardware.
    from queue import Queue
    import time
    learner = SimpleNamespace(info={"ready":True, "autonorm":10}, uploads=Queue(),
                              requests=Queue(), replies=Queue(), uploading=False)
    class FakeArms:
        dim = 14
        enabled = True
        floating = False
        def read(self):
            return sample(0)
        def hold(self):
            self.floating = False
        def float(self):
            self.floating = True
    arms = FakeArms()
    cfg = dict(rate=20, prefetch=1, speed=.2, gripper_speed=.2,
               accel_limits=[10.]*7, stop_hold_seconds=0)
    a = live.ManualReset(arms, Cameras(readers), None, learner, cfg, None, "poly3", 1.)
    def tick(key=None):
        a.tick({key} if key else set(), time.monotonic())
    tick("left")
    tick("left")
    assert a.phase == "HUMAN" and arms.floating
    tick()
    a.next_tick = 0
    tick("left")
    assert a.phase == "STOPPED" and not arms.floating
    tick()
    tick("right")
    assert a.phase == "READY"
    tick("right")
    tick("left")
    assert a.phase == "PRIMING" and learner.uploads.qsize() == 1
    tick("right")
    assert a.phase == "SETTLE" and not a.queue
    tick()
    assert a.phase == "HUMAN" and arms.floating
    print("PASS: actor transitions and policy takeover")
    print("PASS: RGB order, function keys, HDF5, policy exclusion and segment padding")


if __name__ == "__main__":
    check()


def check_parking():
    from practice_right import practice
    from unittest.mock import patch
    from types import SimpleNamespace as NS
    hold = object()
    for reason, confirmed, expected in [
        ("interrupted", True, True), ("source stopped", True, False),
        ("interrupted", False, False), ("fault", True, False)
    ]:
        calls = []
        state = NS(monotonic_timestamp=1.1, is_fresh=lambda age: True,
                   mode=hold if confirmed else None, effector=object())
        arm = NS(capabilities=NS(supports_move_to_ready=True), latest_state=state)
        cli = NS(power_up=lambda rig: (None, [NS(name="right", arm=arm)]),
                 power_down=lambda *a, park: calls.append(park))
        teaching = NS(TeachingSource=lambda *a: NS(close=lambda: None), console_event=None)
        def session(**kwargs):
            if reason == "fault":
                raise RuntimeError("simulated fault")
            return NS(ended_by=reason)
        with patch("practice_right.time.monotonic", side_effect=[1.,1.2,3.]):
            try:
                practice(cli, teaching, NS(record_session=session, MemorySink=dict), None, {}, hold)
            except RuntimeError:
                assert reason == "fault"
        assert calls == [expected], calls
    print("PASS: interrupt parking decisions")


if __name__ == "__main__":
    check_parking()


def check_karma_teach():
    import karma_teach
    from unittest.mock import Mock, patch
    import sys
    from types import SimpleNamespace as NS

    src = Path(".deps/karma/src/openpi_control/teaching.py").read_text()
    code = karma_teach.adapt(src[src.index("def run_cli("):])
    mode = object()
    arm = NS(capabilities=NS(supports_move_to_ready=True))
    entry = NS(name="right", arm=arm)
    args = NS(write_config=None, config=True, fps=30, record=False, arm="right", task=None)
    for reason, fresh, expected in [
        ("interrupted", True, True), ("source stopped", True, False),
        ("interrupted", False, False), ("fault", True, False)
    ]:
        arm.latest_state = NS(is_fresh=lambda age: fresh, monotonic_timestamp=1.1,
                              mode=mode, effector=object())
        cli, record = Mock(), Mock()
        cli.preflight_rig.return_value = (0, [])
        cli.power_up.return_value = (object(), [entry])
        record.record_session.return_value = NS(ended_by=reason)
        if reason == "fault":
            record.record_session.side_effect = RuntimeError("simulated fault")
        ns = dict(__package__="fake_karma", TeachingSource=Mock(), console_event=None,
                  ArmMode=NS(HOLD=mode), load_profiles=Mock(), confirmed=karma_teach.confirmed)
        exec(code, ns)
        package = NS(cli=cli, record=record, cameras=Mock())
        with patch.dict(sys.modules, fake_karma=package), patch(
                "karma_teach.time.monotonic", side_effect=[1.,1.2,3.]):
            try:
                ns["run_cli"](args, "test")
            except RuntimeError:
                assert reason == "fault"
        cli.power_down.assert_called_once()
        assert cli.power_down.call_args.kwargs["park"] is expected
    print("PASS: Karma teach interruption, q, stale feedback and fault cleanup")


if __name__ == "__main__":
    check_karma_teach()
