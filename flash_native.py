"""Build-time overlay for pinned Karma. No change to stock torque or hold paths."""
from pathlib import Path

MARKER = "YAM_FLASH_TEACH_V1"


def edits():
    root = Path("native/pi_control")
    result = {}
    def change(name, old, new):
        path = root / name
        text = result.get(path, path.read_text())
        if text.count(old) != 1:
            raise ValueError(f"Unexpected source in {path}: {old[:60]}")
        result[path] = text.replace(old, new)

    base = "    virtual ReturnCode apply_torque(float torque) = 0;"
    change("include/pi_servo.hpp", base, base + """
    virtual ReturnCode flash_teach(float, float) { return ReturnCode::NOT_SUPPORTED; }""")
    decl = "    ReturnCode apply_torque(float torque) override;"
    change("include/pi_servo_dm.hpp", decl, decl + """
    ReturnCode flash_teach(float torque, float kd) override;""")
    # Reuse the exact thermal latch, driver checks, clipping and command timing.
    dm = "src/pi_servo_dm.cpp"
    src = (root / dm).read_text()
    body = src[src.index("ReturnCode ServoDm::apply_torque(float torque) {"):
               src.index("ReturnCode ServoDm::apply_torque_with_damping(")]
    new = body
    for old, replacement in [
        ("apply_torque(float torque)", "flash_teach(float torque, float kd)"),
        ("torque * p_joint_->torq_rescale_", "torque"),
        ("send_command(this, 0, 0, 0.0, 0.0, clipped_tor)", "send_command(this, 0, kd, 0.0, 0.0, clipped_tor)"),
    ]:
        if new.count(old) != 1:
            raise RuntimeError("Unexpected DM command implementation")
        new = new.replace(old, replacement)
    change(dm, body, body + new)
    device = "src/pi_device.cpp"
    change(device, "#include <vector>", "#include <vector>\n#include <cstdlib>\n#include <cstring>")
    anchor = "        // DM feedback velocity is raw motor-frame (unlike relative position)."
    change(device, anchor, """        // Called only after the original teaching protection checks.
        static const bool flash = [] {
            const char* value = std::getenv("YAM_FLASH_TEACH_V1");
            return value && std::strcmp(value, "right-yam-v1") == 0;
        }();
        if (flash) {
            constexpr float factor[] = {1.f, 1.1f, 1.1f, 1.2f, 1.f, 1.f, 0.f};
            constexpr float kd[] = {.1f, .1f, .1f, .3f, .05f, .05f, 0.f};
            const bool eff = model_ == "E_Yam" && dof_ == 1;
            if ((!eff && (model_ != "Yam" || dof_ != 6)) || joint->get_servo_num() != 1)
                return runtime_hold();
            const size_t slot = eff ? 6 : i;
            const float tau = gravity[i] * factor[slot];
            if (!std::isfinite(tau)) return runtime_hold();
            const auto rc = joint->get_servos().front()->flash_teach(tau, kd[slot]);
            if (rc != ReturnCode::SUCCESS) return runtime_hold();
            continue;
        }
""" + anchor)
    return result
