# Isaac Sim (pip wheels) into C:\r1ai\isaac\.venv on the GPU PC. Run over ssh:
#   ssh gpu4070 "powershell -NoProfile -ExecutionPolicy Bypass -File C:/r1ai/isaac/setup_pc.ps1"
# Short paths on purpose: Windows long paths are off on this PC (LongPathsEnabled 0, no admin), and the Kit
# extension caches nest deep. uv's cache moves next to it for the same reason.
$ErrorActionPreference = 'Stop'
$root = 'C:\r1ai\isaac'
$uv = 'C:\Users\mathias\.local\bin\uv.exe'
$env:UV_CACHE_DIR = 'C:\r1ai\uvc'
$env:UV_LINK_MODE = 'copy'
$env:UV_HTTP_TIMEOUT = '600'
$ver = if ($args.Count -ge 1) { $args[0] } else { '6.2.0.0' }
New-Item -ItemType Directory -Force $root | Out-Null
Set-Location $root
if (-not (Test-Path "$root\.venv\Scripts\python.exe")) { & $uv venv --python 3.12 "$root\.venv" }
$t0 = Get-Date
& $uv pip install --python "$root\.venv\Scripts\python.exe" "isaacsim[all,extscache]==$ver" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
& $uv pip install --python "$root\.venv\Scripts\python.exe" trimesh numpy
"install took {0:n0} s" -f ((Get-Date) - $t0).TotalSeconds
"{0:n1} GB in .venv" -f ((Get-ChildItem -Recurse -File "$root\.venv" -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1GB)
