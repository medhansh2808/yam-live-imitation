"""Generate local adaptations from pinned sources without modifying either checkout."""
from pathlib import Path

root = Path(__file__).resolve().parent / ".deps"
src = root / "stanford"


def replace(old, new):
    global code
    if code.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream source around {old!r}")
    code = code.replace(old, new)


def emit(name):
    compile(code, name, "exec")
    (root / name).write_text(code)


code = (src / "learner/live_imitation_stock.py").read_text()
code = '"""Single-device stock diffusion learner. See prepare.py for changes."""\n' + code[code.index("from concurrent.futures"):]
replace("self.gpu0, self.gpu1 = jax.devices()[:2]", """self.gpu0, = jax.devices('gpu')
        if min(args.batch, args.micro, args.updates) <= 0 or args.batch % args.micro:
            raise ValueError('Use positive sizes with batch divisible by micro')""")
replace("(self.gpu1, self.gpu0)", "(self.gpu0,)")
replace("both GPUs' BC steps", "the BC step")
replace("m, n0 = self.args.micro, self.args.gpu0_micros", "m = self.args.micro")
code = code[:code.index("        other = self.pool.submit")] + """        total, loss = run(self.params, self.gpu0, range(n), True)
        self.gate.wait()
        self.params, self.opt = update(self.params, self.opt, total, float(n))
""" + code[code.index("        self.served = jax.block_until_ready", code.index("    def step(")):]
replace("(loss + l1) / n", "loss / n")
replace("default=240", "default=60")
code = "".join(line for line in code.splitlines(True) if "--gpu0-micros" not in line)
assert "gpu1" not in code
emit("single_gpu.py")

# Import the original actor state machine without loading Trossen or USB drivers.
code = (src / "actor.py").read_text().split("def main():")[0]
code = "".join(line for line in code.splitlines(True) if not line.startswith("from hardware."))
replace("pygame.K_1:", "pygame.K_F6:")
replace("pygame.K_2:", "pygame.K_F7:")
replace("pygame.K_3:", "pygame.K_F8:")
emit("stanford_actor.py")
