"""Finding the way without help (tools/autonomy): the walking modules run under node; the parts of the floor check that need no model are tested here.
ground.py itself needs torch and two models, so nothing here imports it."""
import importlib.util, shutil, subprocess
from pathlib import Path

import numpy as np
import pytest

HOME = Path(__file__).resolve().parents[1] / "tools/autonomy"
node = shutil.which("node")
def load(name): s = importlib.util.spec_from_file_location("autonomy_" + name, HOME / "eyes" / (name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


floor, P = load("floor").floor, load("picture"); H, W, geometry, torn = P.H, P.W, P.geometry, P.torn


@pytest.mark.skipif(node is None, reason="node is not installed")
@pytest.mark.parametrize("name", sorted(str(p.relative_to(HOME)) for p in HOME.rglob("*.mjs")))
def test_every_script_loads(name):
    # one file that did not parse went unnoticed for minutes, because no test loaded it
    r = subprocess.run([node, "--check", str(HOME / name)], capture_output=True, text=True); assert r.returncode == 0, r.stderr


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_the_walking_modules():
    r = subprocess.run([node, "--test", *map(str, sorted((HOME / "test").glob("*.test.mjs")))], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


@pytest.mark.parametrize("pitch", [0.0, 4.0, 9.0])
def test_the_flat_view_and_the_lens_formula_agree_about_the_floor(pitch):
    u, v, ahead, left = geometry(pitch, 0.0)
    for i, j in ((H - 30, W // 2), (H // 2 + 40, 60), (H // 2, W - 90)):
        a, l = floor(float(u[i, j]), float(v[i, j]), pitch); assert abs(a - ahead[i, j]) < .02 and abs(l - left[i, j]) < .02


def test_leaning_to_one_side_moves_the_floor_in_the_picture_the_same_way_as_to_the_other():
    u, v, *_ = geometry(4.0, 5.0); u2, v2, *_ = geometry(4.0, -5.0); assert np.allclose(u, 1280 - u2[:, ::-1], atol=3.0) and np.allclose(v, v2[:, ::-1], atol=3.0) and not np.allclose(v, v2, atol=3.0)


def picture():
    y, x = np.mgrid[:720, :1280]; return np.stack([90 + 60 * np.sin(x / 200) + y / 12, 100 + y / 10, 110 + 40 * np.cos(x / 150)], -1).astype(np.uint8)


def test_a_whole_picture_is_not_torn(): assert not torn(picture())


@pytest.mark.parametrize("how", ["black below", "wrong colours below", "green", "too small", "none"])
def test_broken_pictures_are_found(how):
    im = picture()
    if how == "black below": im[320:] = 0
    if how == "wrong colours below": im[480:] = im[480:, :, ::-1] // 2 + 100
    if how == "green": im[300:500] = (0, 136, 0)
    if how == "too small": im = im[::2, ::2]
    assert torn(None if how == "none" else im)


def test_an_edge_between_two_rows_that_is_part_of_the_room_is_no_broken_picture():
    im = picture(); im[325:] = 0; assert not torn(im)                         # breaks always come after a multiple of 16 rows
