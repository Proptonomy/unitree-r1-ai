"""Make every flex-flex contact cap in MuJoCo Warp's collision_flex.py read MJW_FLEX_CAP (stock: mjMAXCONPAIR = 50).

Stock 3.17 uses the constant in four places (the FPS gates on ncand, the per-group gate on total_active, the loop
stop, and the non-graph loop count). Idempotent; keeps the original as collision_flex.py.orig.
"""
import pathlib, shutil, mujoco_warp
p = pathlib.Path(mujoco_warp.__file__).parent / "_src" / "collision_flex.py"
orig = p.with_suffix(".py.orig")
if not orig.exists():
    shutil.copy(p, orig)
out, n = [], 0
for line in orig.read_text(encoding="utf-8").splitlines(keepends=True):
    if "MJ_MAXCONPAIR" in line and not line.startswith("from ") and '"""' not in line:
        line = line.replace("MJ_MAXCONPAIR", "_FLEX_CAP"); n += 1
    out.append(line)
    if line.startswith("_FLEX_CONTACT_DEDUP_TOLERANCE"):
        out.append("import os as _os\n_FLEX_CAP = int(_os.environ.get('MJW_FLEX_CAP', MJ_MAXCONPAIR))\n")
p.write_text("".join(out), encoding="utf-8")
print("patched", n, "uses")
