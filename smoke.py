"""Exercise real upstream episode serialization and online data selection, no motors."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pygame
import episode
import live
from learner.data import bc_rows
from yam import Cameras, VIEWS

assert set(live.li.KEYS) == {pygame.K_F6, pygame.K_F7, pygame.K_F8}


def sample(i):
    return dict(time=i / 20, image=np.full((128, 128, 9), i, np.uint8),
                qpos=np.full(14, i / 100, np.float32), qvel=np.zeros(14, np.float32),
                views={})


def demo():
    ep = episode.Episode(1, 20)
    for i in range(25):
        if i in (12, 15):
            ep.boundary(sample(i), "handoff")
        if 12 <= i < 15:
            ep.begin(sample(i), "policy", command=sample(i + 1)["qpos"])
        else:
            ep.begin(sample(i), "human")
        ep.finish(sample(i + 1))
    return ep


def check():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "episode.hdf5"
        path.write_bytes(demo().to_bytes("success"))
        ep = episode.load(path)
    norm = dict(mean=np.zeros(14), std=np.ones(14))
    rows = bc_rows(ep, dict(qpos=norm, action=norm), 5)
    assert len(rows["images"]) == 22
    assert list(rows["valid"][11]) == [1, 0, 0, 0, 0]
    assert rows["images"][12, 0, 0, 0] == 15
    np.testing.assert_allclose(rows["actions"][0, 0], .01)
    readers = {}
    for i, name in enumerate(VIEWS):
        frame = np.full((160, 200, 3), i, np.uint8)
        get = lambda f=frame: f
        readers[name] = SimpleNamespace(latest=get, wait_for_frame=get, pixel_format="rgb8")
    img = Cameras(readers).read()["image"]
    assert img.shape == (128, 128, 9)
    assert list(img[0, 0, ::3]) == [0, 1, 2]
    print("PASS: RGB order, function keys, HDF5, policy exclusion and segment padding")


if __name__ == "__main__":
    check()
