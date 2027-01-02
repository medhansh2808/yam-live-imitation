"""Offline comparison only. Never import hardware scripts or connect to CAN."""
import ast
import json
from pathlib import Path
import zipfile

REFERENCE = dict(gravity=[1.,1.1,1.1,1.2,1.,1.,None],
                 motor_kd=[.1,.1,.1,.3,.05,.05,0.],
                 position_kp=[0.]*7, friction_assistance=False)


def main():
    home = Path.home()
    root = Path(__file__).resolve().parent
    paths = [home / "flash-aloha/scripts/diagnostics/safe_gravity_comp.py",
             home / "karma/scripts/record_i2rt_gravity.py"]
    log = home / "yam_float_logs/float_20261116-173715.log"
    out = root / "runs"
    out.mkdir(exist_ok=True)
    report = {"reference_from_operator": REFERENCE, "source": {}, "log_present": log.is_file()}
    model = root / ".deps/karma/src/openpi_control/models/arms/Yam/Yam.json"
    if model.exists():
        report["karma_model_torque_rescale"] = [j.get("torq_rescale") for j in json.loads(model.read_text())["joints"]]
    profile = out / "teaching.json"
    if profile.exists():
        joints = json.loads(profile.read_text())["arms"]["right"]["joints"]
        report["right_teaching_damping"] = [j["damping_nm_s"] for j in joints]
        report["right_velocity_guard"] = [j["velocity_limit_rad_s"] for j in joints]
    files = {}
    for path in paths:
        if not path.is_file():
            report["source"][path.name] = "missing"
            continue
        data = path.read_bytes()
        tree = ast.parse(data)
        report["source"][path.name] = [node.name for node in tree.body
                                      if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
        files[path.name] = data
    if log.is_file():
        report["log_parameter_lines"] = [line[:300] for line in log.read_text(errors="replace").splitlines()
            if any(key in line.lower() for key in ("multiplier", "damping", "rescale", "gravity_scale", "kd="))][:15]
    summary = json.dumps(report, indent=2)
    print(summary)
    if len(files) != 2:
        raise SystemExit("Missing source. No archive written.")
    dest = out / "flash-reference.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("comparison.json", summary)
        for name, data in files.items():
            archive.writestr(name, data)
    print("Local review bundle:", dest)
    print("Review for secrets before sharing. No upload or motor connection performed.")


if __name__ == "__main__":
    main()
