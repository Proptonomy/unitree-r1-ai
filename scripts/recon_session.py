#!/usr/bin/env python3
"""Metric 3D of a recorded session with MapAnything on a RunPod GPU, aligned to the robot's map frame.

    uv run python scripts/recon_session.py ~/.r1ai/sessions/<session>            # one pod, created and removed
    uv run python scripts/recon_session.py <session> --keep-pod                  # leave it running to iterate
    uv run python scripts/recon_session.py <session> --pod <id>                  # reuse a running pod
    uv run python scripts/recon_session.py <session> --align-only                # redo the alignment from recon/raw

Steps: rectify at most --max-views keyframes to a 518 x 336 pinhole (r1ai.recon.metric.prepare), create a pod
(`runpod` CLI, ~/bin/runpod; community cloud first, secure if none), install MapAnything (scripts/pod/), run it,
download raw.npz + points.ply into <session>/recon/raw/, remove the pod (always, also on failure, unless
--keep-pod), then align to the dead-reckoned poses and write recon/points.ply, cameras.json, meta.json.
Progress goes to <session>/recon/status.json (the bridge's /api/recon/run reads it).

Pod choice (team runpod skill): an RTX A6000 / A40 (48 GB, Ampere; ~220 views fit). The image is pinned to the
one the team's MapAnything setup was written for. Cost is measured: the pod's $/h times its lifetime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from r1ai.recon.metric import finish, max_views_for_vram, prepare, summarise  # noqa: E402
from r1ai.recon.session import Session  # noqa: E402

POD_DIR = Path(__file__).resolve().parent / "pod"
IMAGE = "runpod/pytorch:1.1.0-cu1281-torch291-ubuntu2404"
GPUS = ["NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA RTX A5000"]
VRAM = {"NVIDIA RTX A6000": 48, "NVIDIA A40": 48, "NVIDIA RTX A5000": 24}
KEY = Path.home() / ".ssh" / "id_ed25519"
RUNPOD = shutil.which("runpod") or str(Path.home() / "bin" / "runpod")


class Status:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = {"state": "starting", "started": time.time(), "log": []}

    def __call__(self, state: str, msg: str = "", **extra) -> None:
        self.data.update(extra, state=state, message=msg, updated=time.time())
        line = "%s %s %s" % (time.strftime("%H:%M:%S"), state, msg)
        self.data["log"] = (self.data["log"] + [line])[-40:]
        print(line, flush=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def rp(*args: str, check: bool = True) -> str:
    r = subprocess.run([RUNPOD, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("runpod %s failed: %s" % (" ".join(args), (r.stderr or r.stdout).strip()[-500:]))
    return r.stdout


def create_pod(name: str, gpus, status: Status) -> dict:
    pub = (KEY.with_suffix(".pub")).read_text().strip()
    errors = []
    for gpu in gpus:
        for cloud in (["--community"], []):
            try:
                pod = json.loads(rp("create", "--gpu", gpu, "--name", name, "--image", IMAGE, "--disk", "40", "--volume", "20",
                                    "--env", "PUBLIC_KEY=" + pub, *cloud, "--json"))
                pod["_gpu"] = gpu
                pod["_cloud"] = "community" if cloud else "secure"
                status("pod", "created %s (%s, %s)" % (pod["id"], gpu, pod["_cloud"]), pod_id=pod["id"])
                return pod
            except RuntimeError as e:
                errors.append("%s %s: %s" % (gpu, cloud or "secure", str(e)[-160:]))
    raise RuntimeError("no pod: " + " | ".join(errors))


def wait_ssh(pod_id: str, status: Status, timeout: float = 600) -> list:
    t0 = time.time()
    while time.time() - t0 < timeout:
        pod = json.loads(rp("get", pod_id, "--json"))
        ip, port = pod.get("publicIp"), (pod.get("portMappings") or {}).get("22")
        if pod.get("desiredStatus") == "RUNNING" and ip and port:
            ssh = ["ssh", "-p", str(port), "-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                   "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=15", "-o", "ConnectTimeout=10", "root@%s" % ip]
            if subprocess.run(ssh + ["true"], capture_output=True).returncode == 0:
                status("pod", "ssh up after %.0f s" % (time.time() - t0), cost_per_hr=pod.get("costPerHr"))
                return ssh
        time.sleep(5)
    raise RuntimeError("pod %s: no ssh after %.0f s" % (pod_id, timeout))


def remote(ssh: list, cmd: str, log: Path, stdin=None) -> None:
    with open(log, "ab") as fh:
        r = subprocess.run(ssh + [cmd], stdin=stdin, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError("remote command failed (%d): %s; see %s" % (r.returncode, cmd[:80], log))


def balance() -> float:
    for line in rp("account", check=False).splitlines():
        if line.startswith("balance:"):
            return float(line.split("$")[1])
    return float("nan")


def _interrupt(signum, frame):
    raise KeyboardInterrupt("signal %d" % signum)  # so the finally block still removes the pod


def main() -> int:
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--max-views", type=int, default=200)
    ap.add_argument("--gpu", default=",".join(GPUS), help="comma-separated GPU type ids, tried in order")
    ap.add_argument("--pod", help="use this running pod instead of creating one (it is left running)")
    ap.add_argument("--keep-pod", action="store_true", help="don't remove the pod at the end")
    ap.add_argument("--align-only", action="store_true", help="skip the pod; realign recon/raw")
    ap.add_argument("--no-scale", action="store_true", help="keep MapAnything's metric scale (rotate + translate only)")
    args = ap.parse_args()
    session = Session(args.session.expanduser().resolve())
    rdir = session.path / "recon"
    raw = rdir / "raw"
    status = Status(rdir / "status.json")
    log = rdir / "pod.log"
    if args.align_only:
        prep = json.loads((raw / "prep.json").read_text())
        run_info = json.loads((raw / "run.json").read_text()) if (raw / "run.json").exists() else {}
        meta = finish(session, raw, prep, run_info, with_scale=not args.no_scale)
        status("done", summarise(meta))
        return 0

    pod_id, created, t_create, cost_hr, ssh = args.pod, False, None, None, None
    bal0 = balance()
    t_all = time.time()
    run_info = {"image": IMAGE, "balance_before": bal0}
    try:
        up = Path(tempfile.mkdtemp(prefix="r1ai-recon-"))
        gpus = [g.strip() for g in args.gpu.split(",") if g.strip()]
        max_views = min(args.max_views, max_views_for_vram(min(VRAM.get(g, 24) for g in gpus)))
        status("preparing", "rectifying keyframes")
        prep = prepare(session, up, max_views)
        status("preparing", "%d views rectified to %dx%d" % (len(prep["views"]), prep["rectified"]["width"], prep["rectified"]["height"]))
        for f in ("setup_mapanything.sh", "mapanything_views.py"):
            shutil.copy(POD_DIR / f, up / f)
        rdir.mkdir(exist_ok=True)
        log.write_text("")
        if not pod_id:
            status("pod", "creating a pod")
            t_create = time.time()
            pod = create_pod("r1ai-recon-%s" % session.name[:30], gpus, status)
            pod_id, created = pod["id"], True
            run_info.update(gpu=pod["_gpu"], cloud=pod["_cloud"])
        ssh = wait_ssh(pod_id, status)
        cost_hr = status.data.get("cost_per_hr")
        run_info.update(pod_id=pod_id, cost_per_hr=cost_hr)
        status("upload", "sending %d frames" % len(prep["views"]))
        # no macOS metadata (._ files, xattrs), and no chown on the pod: its volumes refuse it (team runpod skill)
        tar = subprocess.Popen(["tar", "czf", "-", "-C", str(up), "."], stdout=subprocess.PIPE, env=dict(os.environ, COPYFILE_DISABLE="1"))
        remote(ssh, "rm -rf /root/job && mkdir -p /root/job && tar xzf - --no-same-owner -C /root/job", log, stdin=tar.stdout)
        tar.wait()
        t0 = time.time()
        status("setup", "installing MapAnything on the pod (a few minutes)")
        remote(ssh, "bash /root/job/setup_mapanything.sh", log)
        run_info["seconds_setup"] = round(time.time() - t0, 1)
        if "SETUP_OK" not in log.read_text():
            raise RuntimeError("MapAnything setup failed; see %s" % log)
        t0 = time.time()
        status("running", "MapAnything on %d views" % len(prep["views"]))
        remote(ssh, "cd /root/job && python -u mapanything_views.py --frames frames --intrinsics intrinsics.json --out out", log)
        run_info["seconds_run"] = round(time.time() - t0, 1)
        status("download", "fetching the result")
        if raw.exists():
            shutil.rmtree(raw)
        raw.mkdir(parents=True)
        with open(raw / "out.tgz", "wb") as fh:
            r = subprocess.run(ssh + ["tar czf - -C /root/job/out ."], stdout=fh)
        if r.returncode != 0:
            raise RuntimeError("download failed")
        subprocess.run(["tar", "xzf", str(raw / "out.tgz"), "-C", str(raw)], check=True)
        (raw / "out.tgz").unlink()
        (raw / "prep.json").write_text(json.dumps(prep))
        if not (raw / "raw.npz").exists() or not (raw / "points.ply").exists():
            raise RuntimeError("the pod produced no raw.npz/points.ply; see %s" % log)
    except Exception as e:
        status("failed", str(e)[:400])
        return_code = 1
    else:
        return_code = 0
    finally:
        if created and not args.keep_pod:
            status("cleanup", "removing pod %s" % pod_id)
            rp("rm", pod_id, "--yes", check=False)
            if pod_id in rp("list", check=False):
                status("cleanup", "POD %s STILL LISTED, remove it by hand: runpod rm %s --yes" % (pod_id, pod_id))
        if t_create is not None:
            run_info["pod_seconds"] = round(time.time() - t_create, 1)
            if cost_hr:
                run_info["cost_usd_est"] = round(float(cost_hr) * run_info["pod_seconds"] / 3600, 3)
        run_info["seconds_total"] = round(time.time() - t_all, 1)
        run_info["pod_kept"] = bool(pod_id and (args.keep_pod or not created))
        if raw.exists():
            (raw / "run.json").write_text(json.dumps(run_info, indent=1))
    if return_code:
        return return_code
    status("aligning", "aligning to the dead-reckoned path")
    meta = finish(session, raw, prep, run_info, with_scale=not args.no_scale)
    status("done", summarise(meta) + ("; pod %s still running" % pod_id if run_info["pod_kept"] else ""), meta=meta)
    print(json.dumps(run_info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
