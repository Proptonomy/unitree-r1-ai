# The GPU PC's cloth venv: MuJoCo + MuJoCo Warp + NVIDIA Warp at the versions the CPU side uses, the flex contact cap
# made configurable (patch_cap_all.py: MJW_FLEX_CAP, default 50 = stock). Idempotent; run_pc.sh --setup runs it.
$ErrorActionPreference = "Stop"
$root = "C:\r1ai\gpucloth"
$uv = "C:\Users\mathias\.local\bin\uv.exe"
New-Item -ItemType Directory -Force $root | Out-Null
Set-Location $root
if (-not (Test-Path .venv-mjw\Scripts\python.exe)) { & $uv venv --python 3.12 .venv-mjw }
& $uv pip install --python .venv-mjw\Scripts\python.exe mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.19.0
& .venv-mjw\Scripts\python.exe "$root\run\gpu_cloth\patch_cap_all.py"
& .venv-mjw\Scripts\python.exe -c "import mujoco, warp, mujoco_warp; print('mujoco', mujoco.__version__, 'warp', warp.__version__)"
