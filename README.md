# YAM Live Imitation

Single-GPU adaptation of [Live Imitation](https://github.com/Aneeshers/live-imitation/tree/4352f4c094b904516494c038967e94f0ba9143ca) by Aneesh Muppidi, Lars Ankile, John Hua Yao, Ajay Sridhar, Ji Woong Kim and Chelsea Finn. Uses the [Karma YAM teaching branch](https://github.com/SRA-VJTI/karma/tree/30578d8ce5a394f9056ff7a9fabdb5e0d9c73946) for two hand-guided YAMs and three cameras. No Quest, pedal, or private lab checkout required.

**Experimental.** The motor-free CPU tests cover training and inference. RTX 4090 memory, control deadlines, installed handles, camera placement and physical transitions still require lab validation. Do not leave a robot unattended. Read [LAB.md](LAB.md) before connecting hardware.

## Install from scratch

Ubuntu x86-64 with Git, Python 3, [uv](https://docs.astral.sh/uv/getting-started/installation/) and network access. The GPU host needs an NVIDIA driver and CUDA 12 toolkit including ptxas. Allow space for both Python environments and raw episode data. Stanford recommends 64 GB host RAM. The host replay table grows throughout a session.

```bash
git clone https://github.com/medhansh2808/yam-live-imitation.git
cd yam-live-imitation
bash setup.sh sources
```

This fetches both exact Git revisions under `.deps/` and generates the actor and learner. The checkout is independent of any other Karma installation. Keep the same revision of this project on both machines. Follow the upstream terms for each source.

**GPU workstation**

```bash
nvidia-smi
bash setup.sh learner
bash run.sh benchmark
```

Benchmark runs an isolated synthetic session on GPU 0. It trains, queries the live policy, reports latency and saves a temporary checkpoint. Watch VRAM separately with `nvidia-smi -l 1`. For memory pressure or slow inference try `bash run.sh benchmark --micro 30`, then 16 or 8. Use the same micro size for training. The default effective batch is 960. Verify inference under load against the 50 ms tick and monitor late chunks. Synthetic results cannot validate physical control.

**Robot computer** (can be the same machine)

```bash
sudo bash .deps/karma/scripts/install_build_deps_ubuntu.sh
bash setup.sh robot
bash run.sh smoke
bash run.sh karma teach --help
```

The native build can take a while. Use `bash run.sh karma` to invoke the pinned environment. The upstream Karma checkout has its own Python 3.12 environment. The learner uses Python 3.10 with Stanford's JAX pins.

## Relationship to upstream

| Component | Implementation |
| --- | --- |
| Training | [Stock learner](https://github.com/Aneeshers/live-imitation/blob/4352f4c094b904516494c038967e94f0ba9143ca/learner/live_imitation_stock.py) adapted by [prepare.py](prepare.py). One GPU, 16 sequential gated microbatches of 60, one averaged optimizer update. Same model, optimizer, normalization, sampler and checkpoint format. Floating point summation and random draws can differ. |
| Interaction | [Stanford actor](https://github.com/Aneeshers/live-imitation/blob/4352f4c094b904516494c038967e94f0ba9143ca/actor.py) with manual resets, function keys, supervised takeovers and optional hands-free replay. Rejected or overdue chunks abort instead of automatically releasing the arms. |
| Data | Original HDF5, wire protocol and segment masks. Only human segments of committed successes and accepted replays train BC. Normalization defaults to ten successful original demos with at least ten valid human rows each. |
| Vision | Top, left wrist, right wrist in RGB. Center square and upstream 128×128 pooling per view. Check all three crops in the display. |
| Motion | Karma native teaching, hold and position targets. Left then right, six joint radians and one normalized gripper each, 1=open. Gaps in target tracking are guarded. The direct command API does not implement the Trossen goal-time interpolation. |
| Timing | Stanford 20 Hz, chunk length 5, execute 4, prefetch 1. The online actor uses the Stanford learner, independent of Karma's ACT and MolmoAct2 servers. |

See [upstream tutorial](https://github.com/Aneeshers/live-imitation/blob/4352f4c094b904516494c038967e94f0ba9143ca/docs/TUTORIAL.md), [training tips](https://github.com/Aneeshers/live-imitation/blob/4352f4c094b904516494c038967e94f0ba9143ca/TIPS.md), [Karma hardware notes](https://github.com/SRA-VJTI/karma/blob/30578d8ce5a394f9056ff7a9fabdb5e0d9c73946/docs/flash-yam.md), and [CI results](https://github.com/medhansh2808/yam-live-imitation/actions).
