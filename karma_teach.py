"""Apply the local Ctrl+C policy to the pinned Karma teach command only."""
import inspect
import time


def confirmed(live, hold):
    if not live or any(not item.arm.capabilities.supports_move_to_ready for item in live):
        return False
    since = time.monotonic()
    while time.monotonic() - since < 1.0:
        states = [item.arm.latest_state for item in live]
        if all(s is not None and s.monotonic_timestamp > since and s.is_fresh(.1)
               and s.mode is hold and s.effector is not None for s in states):
            return True
        time.sleep(.01)
    return False


def adapt(code):
    # Refuse unfamiliar upstream control flow before opening a hardware session.
    for old, new in (
        ("    live_arms = []", "    live_arms = []\n    interrupted = park = False"),
        ("Ctrl+C de-energizes in place; support the arms. No automatic parking.",
         "Ctrl+C requests HOME for selected arms. Clear path first. q exits in place."),
        ("        record.record_session(", "        result = record.record_session("),
        ("        return 0\n    finally:", """        interrupted = result.ended_by == "interrupted"
        return 0
    finally:"""),
        ("                source.close()", """                source.close()
                if interrupted:
                    park = confirmed(live_arms, ArmMode.HOLD)
                    if not park:
                        print("Parking unavailable or HOLD unconfirmed. Powering down in place.")"""),
        ("cli.power_down(session, live_arms, park=False)",
         "cli.power_down(session, live_arms, park=park)"),
        ("                    reader.close()", "                    reader.stop()"),
    ):
        if code.count(old) != 1:
            raise RuntimeError("Unexpected Karma version. Check the pinned teaching module.")
        code = code.replace(old, new)
    return code


def main():
    from openpi_control import cli, teaching
    # Same installed function, imports and CLI parser, isolated to this process.
    namespace = dict(vars(teaching), confirmed=confirmed)
    exec(compile(adapt(inspect.getsource(teaching.run_cli)), "<karma teach>", "exec"), namespace)
    teaching.run_cli = namespace["run_cli"]
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
