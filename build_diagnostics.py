"""Build the pinned Karma runtime with post-HOLD teaching diagnostics."""
import os
from pathlib import Path
import subprocess

before = r'''    bool stop = std::chrono::steady_clock::now() - teaching_renewed_ > std::chrono::milliseconds(250);
    for (size_t i = 0; i < static_cast<size_t>(dof_); ++i) {
        auto* joint = teaching_joint(i);
        const float q = joint->get_pos_rad_relative(), v = joint->get_vel_rad_sec();
        stop = stop || !std::isfinite(q) || !std::isfinite(v) || !std::isfinite(gravity[i]) ||
               q < joint->get_pos_min_relative() || q > joint->get_pos_max_relative() ||
               std::fabs(v) > teaching_joints_[i].velocity_limit || joint->get_frame_age_ms() < 0 ||
               joint->get_frame_age_ms() > 100;
    }
    if (stop) {
        PI_WARN("%s_%s: teaching lease/state/velocity guard; returning to HOLD", model_.c_str(), id_.c_str());
        return runtime_hold();
    }
'''
after = r'''    const auto elapsed = std::chrono::steady_clock::now() - teaching_renewed_;
    if (elapsed > std::chrono::milliseconds(250)) {
        const auto rc = runtime_hold();
        PI_WARN("%s_%s: teaching trip: lease_ms=%.3f limit=250",
                model_.c_str(), id_.c_str(), std::chrono::duration<double, std::milli>(elapsed).count());
        return rc;
    }
    for (size_t i = 0; i < static_cast<size_t>(dof_); ++i) {
        auto* joint = teaching_joint(i);
        const float q = joint->get_pos_rad_relative(), v = joint->get_vel_rad_sec();
        const auto lo = joint->get_pos_min_relative(), hi = joint->get_pos_max_relative();
        const auto limit = teaching_joints_[i].velocity_limit;
        const auto age = joint->get_frame_age_ms();
        const float g = gravity[i];
        const char* reason = nullptr;
        if (!std::isfinite(q) || !std::isfinite(v) || !std::isfinite(g)) reason = "nonfinite";
        else if (q < lo || q > hi) reason = "position";
        else if (std::fabs(v) > limit) reason = "velocity";
        else if (age < 0 || age > 100) reason = "feedback_age";
        if (reason) {
            const auto rc = runtime_hold();
            PI_WARN("%s_%s: teaching trip: reason=%s joint_slot=%d q=%.6f range=[%.6f,%.6f] v=%.6f limit=%.6f age_ms=%.3f gravity=%.6f",
                    model_.c_str(), id_.c_str(), reason, static_cast<int>(i + 1),
                    q, static_cast<double>(lo), static_cast<double>(hi), v,
                    static_cast<double>(limit), static_cast<double>(age), g);
            return rc;
        }
    }
'''

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent / ".deps/karma")
    path = Path("native/pi_control/src/pi_device.cpp")
    original = path.read_text()
    if original.count(before) != 1:
        raise SystemExit("Unexpected Karma source. Check pinned revision.")
    from flash_native import edits, MARKER
    files = edits()
    originals = {f: f.read_text() for f in files}
    files[path] = files[path].replace(before, after)
    try:
        for file, data in files.items():
            file.write_text(data)
        subprocess.run(["uv", "sync", "--locked", "--inexact", "--python", "3.12",
                        "--reinstall-package", "karma"], check=True)
    finally:
        for file, data in originals.items():
            file.write_text(data)
    nodes = list(Path(".venv").glob("lib/python*/site-packages/openpi_control/bin/pi_control_node"))
    if not any(MARKER.encode() in node.read_bytes() and b"teaching trip:" in node.read_bytes() for node in nodes):
        raise SystemExit("Diagnostic marker missing from installed native node")
    print("Verified native teaching diagnostics")
