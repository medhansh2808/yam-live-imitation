"""Right YAM manual practice only. Ctrl+C requests native park, q exits in place."""
import argparse
import time
from pathlib import Path


def practice(cli, teaching, record, rig, profiles, hold_mode):
    session, live = cli.power_up(rig)
    park = False
    try:
        arms = {entry.name: entry.arm for entry in live}
        arm = arms["right"]
        if not arm.capabilities.supports_move_to_ready:
            raise RuntimeError("Native parking unavailable")
        source = teaching.TeachingSource(arms, profiles, teaching.console_event)
        print("Ready. t + Enter: guide | h + Enter: hold | q + Enter: power down in place")
        print("Ctrl+C requests HOME. Clear the entire return path first.", flush=True)
        try:
            result = record.record_session(
                arms=arms, source=source, sink=record.MemorySink(), task="practice",
                fps=30, cameras={}, finalize=False)
        finally:
            source.close()
        if result.ended_by == "interrupted":
            # Require new feedback confirming HOLD after both the loop and teaching lease stop.
            since = time.monotonic()
            while time.monotonic() - since < 1.0:
                state = arm.latest_state
                if (state is not None and state.monotonic_timestamp > since
                        and state.is_fresh(.1) and state.mode is hold_mode
                        and state.effector is not None):
                    park = True
                    break
                time.sleep(.01)
            if not park:
                print("No fresh HOLD confirmation. Powering down in place.")
    finally:
        failures = cli.power_down(session, live, park=park)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("runs/teaching.json"))
    parser.add_argument("--park-on-interrupt", action="store_true", required=True,
                        help="Enable Ctrl+C home motion after checking the path")
    args = parser.parse_args()
    from openpi_control import cli, teaching, record
    from openpi_control.types import ArmMode
    args.rig = "yam_bimanual"
    args.interface = ["right=can_right"]
    rig = cli._configured_rig(args).subset(("right",))
    if tuple(rig.names) != ("right",):
        raise RuntimeError("Expected only the right arm")
    profiles = teaching.load_profiles(args.config, rig.names)
    failures, reports = cli.preflight_rig(rig)
    for name, checks in reports:
        for check in checks:
            print(name, check.render())
    if failures:
        return 1
    return practice(cli, teaching, record, rig, profiles, ArmMode.HOLD)


if __name__ == "__main__":
    raise SystemExit(main())
