"""Interactive YAM actor. No hardware imports until --hardware."""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import pygame
import stanford_actor as li
from safety import per_arm
from yam import Arms, Cameras, VIEWS

ROOT = Path(__file__).resolve().parent
li.HELP.update(IDLE="LEFT: ready at current pose", RESET="LEFT: guide back by hand | RIGHT: keep pose",
               GUIDE="LEFT: hold here", STOPPED="Holding", REVIEW="LEFT: accept complete replay | MIDDLE: reject")
for phase, hint in li.HELP.items():
    for key, label in (("LEFT", "F6"), ("MIDDLE", "F7"), ("RIGHT", "F8"),
                       ("Q: quit", "F10: quit"), ("any pedal", "F6/F7/F8")):
        hint = hint.replace(key, label)
    li.HELP[phase] = hint


def settings(path):
    cfg = json.loads((ROOT / ".deps/stanford/configs/policy.json").read_text())
    limits = json.loads(path.read_text())
    bounds = np.array(limits["bounds"], dtype=float)
    speeds = np.array([limits["rad_s"], limits["grip_s"]], float)
    accel = np.array(limits["accel_limits"], float)
    if bounds.shape != (14, 2) or accel.shape != (7,) or speeds.shape != (2,):
        raise ValueError("Expected 14 joint ranges, two speeds and seven accelerations")
    if (not np.isfinite(np.r_[bounds.ravel(), speeds, accel]).all()
            or (bounds[:, 0] >= bounds[:, 1]).any() or (speeds <= 0).any()
            or (accel <= 0).any() or not np.array_equal(bounds[[6, 13]], [[0, 1], [0, 1]])):
        raise ValueError("Invalid limits, use Karma native gripper [0,1]")
    cfg.update(speed=float(speeds[0]), gripper_speed=float(speeds[1]), accel_limits=accel.tolist())
    step = per_arm(*speeds, 14) / cfg["rate"]
    hello = {k: cfg[k] for k in ("rate", "chunk", "execute", "prefetch")}
    hello.update(dim=14, cameras=list(VIEWS), image_shape=[128, 128, 9],
                 bounds=bounds.tolist(), step=step.tolist(), accel_limits=np.tile(accel, 2).tolist())
    return cfg, hello, bounds, step


class ManualReset(li.Actor):
    def move_to(self, q, then):
        self.arms.hold()
        self.after_move = then
        self.enter("READY" if self.phase == "IDLE" else "RESET", "")

    def tick(self, presses, now):
        if self.phase == "RESET":
            if presses == {"left"}:
                self.arms.float()
                self.enter("GUIDE")
            elif presses == {"right"}:
                self.enter(self.after_move)
            return
        if self.phase == "GUIDE":
            if presses == {"left"}:
                self.arms.hold()
                self.enter(self.after_move)
            return
        if not self.arms.enabled and presses == {"right"} and self.phase in ("READY", "HUMAN"):
            self.message = "Demonstrations only"
            return
        if not self.arms.enabled and self.phase == "OFFER":
            self.enter("READY", "Replay disabled")
            return
        super().tick(presses, now)

    def start_replay(self):
        start = self.offer.rows[0]["qpos"]
        if np.any(abs(self.arms.read()["qpos"] - start) > self.step):
            self.message = "Reset closer to demo start or F8 to skip"
            return
        super().start_replay()

    def takeover(self, sample, why):
        if why != "takeover":
            self.arms.hold()
            raise RuntimeError(why)
        super().takeover(sample, why)


def run(actor, screen, failures):
    font = pygame.font.SysFont(None, 26)
    last = draw = time.monotonic()
    while True:
        now = time.monotonic()
        if failures:
            raise RuntimeError("Background failure") from failures[0]
        if now - last > .15 and actor.phase not in ("READY", "IDLE", "RESET"):
            raise RuntimeError("Actor loop stalled")
        last = now
        presses = set()
        for e in pygame.event.get():
            if e.type in (pygame.QUIT, pygame.WINDOWFOCUSLOST):
                raise RuntimeError("Control window closed or lost focus")
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_F10 or e.key == pygame.K_ESCAPE:
                    actor.arms.hold()
                    return
                if e.key in li.KEYS:
                    presses.add(li.KEYS[e.key])
        actor.arms.heartbeat()
        actor.tick(presses, now)
        if now >= draw:
            li.draw(screen, font, actor, actor.sample())
            draw = now + .08
        time.sleep(.002)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hardware", action="store_true", required=True)
    p.add_argument("--allow-motion", action="store_true", help="enable policy and replay targets")
    p.add_argument("--limits", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--interface", action="append", required=True)
    p.add_argument("--camera", action="append", default=[])
    p.add_argument("--camera-serial", action="append", default=[])
    p.add_argument("--port", type=int, default=8299)
    args = p.parse_args()
    args.rig = "yam_bimanual"
    from openpi_control import cameras, cli, teaching
    cfg, hello, bounds, step = settings(args.limits)
    rig = cli._configured_rig(args)
    profiles = teaching.load_profiles(args.config, rig.names)
    failures, reports = cli.preflight_rig(rig)
    for name, checks in reports:
        for check in checks:
            print(name, check.render())
    if failures:
        raise SystemExit("Preflight failed")
    discovery = cameras.discover(rig.cameras, overrides=cameras.parse_camera_overrides(args.camera))
    if not discovery.complete:
        raise SystemExit(str(discovery.missing))
    errors = []
    threading.excepthook = lambda e: errors.append(e.exc_value)
    address = f"127.0.0.1:{args.port}"
    learner = li.Learner(address, hello, address)
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1000, 630))
    pygame.display.set_caption("YAM | F10 exit and power down | support arms before exit")
    readers = cameras.open_readers(discovery.specs())
    try:
        views = Cameras(readers)
        session, live = cli.power_up(rig)
        arms = None
        try:
            arms = Arms({a.name: a.arm for a in live}, profiles, bounds, step, args.allow_motion)
            actor = ManualReset(arms, views, None, learner, cfg, None, "poly3", 1.)
            run(actor, screen, errors)
        finally:
            try:
                if arms is not None:
                    arms.hold()
            finally:
                cli.power_down(session, live, park=False)
    finally:
        cameras.close_readers(readers)
        pygame.quit()
    actor.enter("IDLE")
    actor.commit()
    while learner.uploads.unfinished_tasks:
        if errors:
            raise RuntimeError("Upload failed") from errors[0]
        time.sleep(.05)
    # The status thread owns the upload socket. Use the idle residual connection.
    li.wire.call(learner.residual_sock, dict(op="save"))


if __name__ == "__main__":
    main()
