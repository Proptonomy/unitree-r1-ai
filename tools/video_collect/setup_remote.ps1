# One-time setup of the tracker venv on the Windows GPU PC (run there, or: scp it over and
# ssh gpu4070 'powershell -NoProfile -ExecutionPolicy Bypass -File C:\r1ai\collect\setup_remote.ps1').
# Keep the ssh session open while it runs: Windows OpenSSH kills processes started from a session when it closes.
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force C:\r1ai\collect | Out-Null
cd C:\r1ai\collect
$uv = "C:\Users\mathias\.local\bin\uv.exe"
$py = ".venv\Scripts\python.exe"
& $uv venv .venv --python 3.12
# chumpy (a WiLoR-mini dependency) imports pip in its setup.py, so build it without isolation
& $uv pip install --python $py pip setuptools wheel numpy dill
& $uv pip install --python $py --no-build-isolation chumpy
& $uv pip install --python $py --no-build-isolation "git+https://github.com/warmshao/WiLoR-mini" opencv-python ultralytics
# WiLoR-mini pulls a CPU-only torch from PyPI: put the CUDA build back afterwards
& $uv pip install --python $py --reinstall-package torch --reinstall-package torchvision torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
& $py -c "import torch, wilor_mini; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
