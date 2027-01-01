"""No motor imports. Run an isolated synthetic Stanford server through the wire protocol."""
import argparse
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from episode import Episode
import wire


def benchmark(args, folder):
    rate = 20
    spec = dict(rate=rate, chunk=5, execute=4, prefetch=1, dim=14, image_shape=[128,128,9],
                bounds=[[-2.,2.]]*14, step=[.05]*14, accel_limits=[100.]*14,
                cameras=["top","left_wrist","right_wrist"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    token = secrets.token_hex(32)
    env = dict(os.environ, LI_TOKEN=token)
    if args.cpu:
        # Only this test child may use one CPU device.
        source = Path(".deps/single_gpu.py").read_text().replace("jax.devices('gpu')", "jax.devices('cpu')")
        exe = [sys.executable, "-c", source]
    else:
        exe = [sys.executable, ".deps/single_gpu.py"]
    proc = subprocess.Popen(exe + ["--run",folder,"--port",str(port),"--autonorm","1",
                                  "--batch",str(args.batch),"--micro",str(args.micro),
                                  "--updates","1"], env=env)
    try:
        deadline = time.monotonic() + 300
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Learner did not start")
            try:
                conn = wire.connect(f"127.0.0.1:{port}", timeout=300)
                break
            except ConnectionRefusedError:
                time.sleep(.25)
        wire.call(conn, dict(spec,token=token))
        demo = Episode(0,rate)
        rng = np.random.default_rng(3)
        for i in range(33):
            row = dict(time=i/rate, image=rng.integers(0,256,(128,128,9),dtype=np.uint8),
                       qpos=np.full(14, i*.012, np.float32), qvel=np.zeros(14,np.float32))
            demo.finish(row)
            if i != 32:
                demo.begin(row,"human")
        data = np.frombuffer(demo.to_bytes("success"),np.uint8)
        wire.call(conn,dict(op="episode",outcome="success",replay_of=-1),dict(file=data))
        while time.monotonic() < deadline:
            info,_ = wire.call(conn,dict(op="status"))
            if info["status"]["blocks"]:
                break
            time.sleep(.25)
        else:
            raise TimeoutError("No training update within 300 seconds")
        assert np.isfinite(info["status"]["loss"])
        print("First training block",info["status"],flush=True)
        q = row["qpos"]
        times = []
        for i in range(args.queries):
            start = time.monotonic()
            header, out = wire.call(conn,dict(op="infer",delay=0,id=i,smoothing="poly3"),
                dict(images=row["image"],qpos=q,anchor=q,start=q,velocity=q*0))
            assert out["actions"].shape == (4,14) and np.isfinite(out["actions"]).all()
            times.append((time.monotonic()-start)*1000)
            time.sleep(max(0,.2-times[-1]/1000))
        print("Round trip ms p50/p95/max", np.percentile(times,[50,95,100]), header["status"])
        assert wire.call(conn,dict(op="save"))[0]["saved"]
        assert (Path(folder)/"checkpoint.msgpack").stat().st_size > 0
        print("PASS: episode -> normalization -> gradient update -> inference -> checkpoint")
    finally:
        proc.terminate()
        proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=960)
    p.add_argument("--micro", type=int, default=60)
    p.add_argument("--queries", type=int, default=25)
    with tempfile.TemporaryDirectory() as folder:
        benchmark(p.parse_args(),folder)
