"""The viewer's JavaScript: syntax of every static script (and the page's inline one), and node's unit tests in tests/js."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "r1ai" / "bridge" / "static"
node = shutil.which("node")
pytestmark = pytest.mark.skipif(node is None, reason="node is not installed")


@pytest.mark.parametrize("name", sorted(p.name for p in STATIC.glob("*.js")))
def test_static_script_syntax(name):
    r = subprocess.run([node, "--check", str(STATIC / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_inline_viewer_script_syntax(tmp_path):
    inline = re.findall(r"<script>(.*?)</script>", (STATIC / "index.html").read_text(), re.S)
    assert inline
    f = tmp_path / "inline.js"
    f.write_text("\n".join(inline))
    r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(not (ROOT / "tests" / "js").is_dir(), reason="no JS unit tests")
def test_js_unit_tests():
    # explicit files: node < 22 (CI's default) can't take a directory for --test
    files = [str(p) for p in sorted((ROOT / "tests" / "js").glob("*.test.js"))]
    r = subprocess.run([node, "--test", *files], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


def test_pose_fixtures_match_poses_py():
    """The JS pose port is tested against tests/js/pose-fixtures.json; it must still be what poses.py answers."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("make_pose_fixtures", ROOT / "tests" / "js" / "make_pose_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fresh = json.loads(json.dumps(mod.build(), separators=(",", ":")))
    committed = json.loads((ROOT / "tests" / "js" / "pose-fixtures.json").read_text())
    assert fresh == committed, "poses.py changed: run tests/js/make_pose_fixtures.py and update vision-poses.js to match"
