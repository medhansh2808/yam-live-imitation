"""YAM hardware boundary. Internal units are radians and native 0=closed, 1=open."""
import time
from hardware.cameras import policy_crop
import numpy as np

ARMS = ("left", "right")
VIEWS = ("top", "left_wrist", "right_wrist")


class Cameras:
    names = list(VIEWS)

    def __init__(self, readers):
        if set(readers) != set(VIEWS):
            raise ValueError(f"Expected {VIEWS}")
        self.readers, self.seen = readers, {}
        for reader in readers.values():
            if reader.wait_for_frame() is None:
                raise RuntimeError("Camera failed to start")
        self.read()

    def read(self):
        views, crops = {}, []
        for name in VIEWS:
            reader = self.readers[name]
            frame = reader.latest()
            now = time.monotonic()
            old, stamp = self.seen.get(name, (None, now))
            if frame is None or (frame is old and now - stamp > 0.15):
                raise RuntimeError(f"Missing or stalled camera: {name}")
            if frame is not old:
                self.seen[name] = frame, now
            if reader.pixel_format not in ("rgb8", "bgr8"):
                raise ValueError(reader.pixel_format)
            rgb = frame if reader.pixel_format == "rgb8" else frame[:, :, ::-1]
            views[name] = rgb
            h, w = rgb.shape[:2]
            side = min(h, w)
            crops.append(policy_crop(rgb, [(w - side) // 2, (h - side) // 2, side]))
        return dict(views=views, image=np.concatenate(crops, axis=2))


class Arms:
    dim = 14

    def __init__(self, arms, profiles, bounds, step, enabled):
        from openpi_control.teaching import TeachingSource
        self.arms, self.bounds, self.step = arms, bounds, step
        self.enabled = enabled
        self.source = TeachingSource(arms, profiles, lambda: "")
        self.last = None
        self.renewed = 0.
        self.hold()
        self.read()

    def states(self):
        states = {k: self.arms[k].latest_state for k in ARMS}
        for name, s in states.items():
            if s is None or not s.is_fresh(.1) or s.effector is None:
                raise RuntimeError(f"Stale or missing feedback on {name}")
        return states

    def read(self):
        q, v = [], []
        for s in self.states().values():
            q.extend([*s.joints.position_rad, s.effector.position])
            v.extend([*s.joints.velocity_rad_s, s.effector.velocity_s])
        q, v = np.asarray(q, np.float32), np.asarray(v, np.float32)
        if not np.isfinite([q, v]).all() or (q < self.bounds[:, 0]).any() or (q > self.bounds[:, 1]).any():
            raise RuntimeError("Invalid feedback or outside approved workspace")
        return dict(time=time.monotonic(), qpos=q, qvel=v)

    def hold(self):
        self.last = None
        self.source.hold()

    def float(self):
        self.source.event_reader = lambda: "t"
        self.source.poll(self.states())
        self.source.event_reader = lambda: ""
        self.renewed = time.monotonic()

    def heartbeat(self):
        if self.source.active and time.monotonic() - self.renewed >= .04:
            self.source.poll(self.states())
            self.renewed = time.monotonic()

    def target(self, command, duration):
        from openpi_control.types import PositionCommand
        q = self.read()["qpos"]
        x = np.asarray(command, float)
        prev = q if self.last is None else self.last
        if (not self.enabled or self.source.active or x.shape != (14,)
                or not np.isfinite(x).all() or (x < self.bounds[:, 0]).any()
                or (x > self.bounds[:, 1]).any()
                or (abs(x - prev) > self.step + 1e-6).any()
                or (abs(x - q) > 3 * self.step + 1e-6).any()):
            raise RuntimeError("Position command refused")
        targets = [PositionCommand(a[:6], float(a[6])) for a in x.reshape(2, 7)]
        try:
            for name, target in zip(ARMS, targets):
                self.arms[name].command(target)
        except BaseException:
            self.hold()
            raise
        self.last = x.copy()
