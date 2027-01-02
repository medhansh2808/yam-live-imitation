"""Right YAM teaching using Flash reference gains on the Karma driver."""
import argparse
import json
import os
from pathlib import Path
import sys
from flash_native import MARKER


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=["flash-aloha"], required=True)
    parser.add_argument("--rig", choices=["yam_bimanual"], required=True)
    parser.add_argument("--arm", choices=["right"], required=True)
    parser.add_argument("--interface", choices=["right=can_right"], required=True)
    parser.add_argument("--config", type=Path, default=Path("runs/teaching.json"))
    parser.add_argument("--verify", action="store_true", help="Check binary and profile without motors")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--repo-id")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--task")
    a = parser.parse_args()
    from openpi_control import native, teaching
    import karma_teach
    node = native.native_executable()
    if MARKER.encode() not in node.read_bytes():
        parser.error("Rebuild with bash setup.sh robot")
    profile = teaching.load_profiles(a.config, ["right"])["right"]
    for j in profile.joints:
        if j.velocity_limit_rad_s > .5 or j.coulomb_nm or j.viscous_nm_s or j.compensation_limit_nm:
            parser.error("Require unraised teaching speed guards and no friction assistance")
    argv = ["teach", "--arm", a.arm, "--interface", a.interface, "--rig", a.rig, "--config", str(a.config)]
    if a.record:
        if not a.repo_id or not a.task:
            parser.error("Recording needs --repo-id and --task")
        argv += ["--record", "--repo-id", a.repo_id, "--task", a.task,
                 "--camera-serial", "top=348523020354", "--camera-serial", "right_wrist=254623070417"]
        if a.root:
            argv += ["--root", str(a.root)]
    print("Karma native Flash reference profile | right only | motor Kd | velocity guards retained")
    if a.verify:
        print("Verified binary and teaching configuration. No motors opened.")
        return 0
    os.environ[MARKER] = "right-yam-v1"
    sys.argv[1:] = argv
    return karma_teach.main()


if __name__ == "__main__":
    raise SystemExit(main())
