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
    r = subprocess.run([node, "--test", str(ROOT / "tests" / "js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
