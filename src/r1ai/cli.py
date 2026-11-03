"""r1ai command line: `r1ai bridge`, `r1ai mcp`, `r1ai mimic`, `r1ai poses`."""

from __future__ import annotations

import argparse
import faulthandler
import os
import signal
import sys
from typing import List, Optional


def _bridge(args: argparse.Namespace) -> None:
    import uvicorn

    from .bridge.app import create_app
    from .camera import open_camera
    from .safety import Limits

    if args.backend == "sim":
        from .backends.sim import make_sim

        backend = make_sim(args.sim_profile, seed=args.sim_seed, battery_pct=args.sim_battery, scene=args.sim_scene,
                           camera_clean=args.sim_camera_clean)
    elif args.backend == "webrtc":
        from .backends.webrtc import UnitreeR1WebRTC

        key = args.aes_key or os.environ.get("UNITREE_AES_128_KEY", "")
        ip = args.robot_ip or os.environ.get("UNITREE_ROBOT_IP")
        backend = UnitreeR1WebRTC(ip, key, serial=args.serial or os.environ.get("UNITREE_SERIAL"), video=args.camera in (None, "webrtc"))
    else:
        if not args.iface:
            sys.exit("--backend unitree needs --iface (the network interface on 192.168.123.x, e.g. eth0)")
        from .backends.unitree import UnitreeR1

        backend = UnitreeR1(args.iface)

    camera_spec = args.camera or {"sim": "sim", "webrtc": "webrtc"}.get(args.backend, "none")
    camera = open_camera(camera_spec, backend, split=args.camera_split)
    limits = Limits(max_vx=args.max_vx, max_vy=args.max_vy, max_wz=args.max_wz, max_duration=args.max_duration)
    token = args.token or os.environ.get("R1AI_TOKEN")
    if args.host not in ("127.0.0.1", "localhost") and not token:
        print("WARNING: the bridge listens on %s without a token; anyone on this network can move the robot." % args.host)
    app = create_app(backend, camera, limits, token=token, allow_modes=args.allow_modes,
                     pilot_max_step_m=args.pilot_max_step, pilot_settle_s=args.pilot_settle,
                     allow_performances=args.allow_performances, build_3d=args.build_3d,
                     restore_on_stop=args.restore_on_stop)
    if hasattr(signal, "SIGUSR1"):  # `kill -USR1 <pid>` prints every thread's stack, for debugging hangs
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    what = "%s (%s)" % (args.backend, args.sim_profile) if args.backend == "sim" else args.backend
    print("r1ai bridge: backend=%s camera=%s  ->  http://%s:%d/" % (what, camera_spec, args.host, args.port))
    # bounded shutdown: an open video stream must not keep Ctrl-C from stopping the robot and releasing the arms
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)


def _mcp(args: argparse.Namespace) -> None:
    if args.bridge:
        os.environ["R1AI_BRIDGE_URL"] = args.bridge
    from .mcp_server import main

    main()


def _mimic(args: argparse.Namespace) -> None:
    from .mimic.run import main

    main(args)


def _poses(args: argparse.Namespace) -> None:
    import math

    if not (math.isfinite(args.hold) and args.hold >= 0 and math.isfinite(args.cooldown) and args.cooldown >= 0):
        sys.exit("--hold and --cooldown must be finite and not negative")
    from .mimic.poses_run import main

    main(args)


def _wifi(args: argparse.Namespace) -> None:
    import asyncio

    from . import ble_wifi

    if args.wifi_cmd == "scan":
        results = asyncio.run(ble_wifi.run_scan(timeout=args.timeout))
        if not results:
            print("no R1 found over BLE (robot powered on and nearby? terminal has macOS Bluetooth access?)")
            return
        for name, address, rssi in results:
            print(f"{name}\t{address}\t{'' if rssi is None else str(rssi) + ' dBm'}")
        return

    key = args.aes_key or os.environ.get("UNITREE_AES_128_KEY", "")
    if not key:
        sys.exit("no AES key: pass --aes-key or set UNITREE_AES_128_KEY (scripts/robot.sh reads it from the Keychain)")
    try:
        key_bytes = ble_wifi.parse_hex_key(key)
    except ble_wifi.BleWifiError as exc:
        sys.exit(str(exc))

    if args.wifi_cmd == "status":
        st = asyncio.run(ble_wifi.run_status(key_bytes, args.address, timeout=args.timeout))
        print(f"handshake: {'ok' if st.handshake_ok else 'failed'}")
        if st.robot_unix_time is not None:
            print(f"robot time: {st.robot_unix_time} (unix)")
        if st.serial:
            print(f"serial: {st.serial}")
        if st.ap_mac:
            print(f"ap mac: {st.ap_mac}")
        for note in st.notes:
            print(f"note: {note}")
        return

    if args.wifi_cmd == "connect":
        import math

        mode = ble_wifi.MODE_AP if args.ap else ble_wifi.MODE_STA
        if mode == ble_wifi.MODE_AP and not args.yes_ap:
            sys.exit("--ap turns the robot into an access point and takes it off Wi-Fi; pass --yes-ap to confirm")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            sys.exit("--timeout must be a positive number")
        status = asyncio.run(ble_wifi.run_connect(
            key_bytes, args.address, args.ssid, args.password,
            mode=mode, country=args.country, timeout=args.timeout))
        print(f"provisioned ({'applied' if status == 1 else f'robot status {status}'}): "
              f"{'AP' if mode == ble_wifi.MODE_AP else 'STA'} ssid={args.ssid!r}")
        print("the robot now rejoins Wi-Fi; give it ~10-20 s, then `scripts/robot.sh check`.")
        return


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="r1ai", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bridge", help="run the HTTP bridge next to the robot (or the simulator)")
    b.add_argument(
        "--backend",
        choices=["sim", "webrtc", "unitree"],
        default="sim",
        help="sim: simulator. webrtc: the robot over Wi-Fi like the Unitree app (camera, walking, gestures; any R1). "
        "unitree: the SDK over the Ethernet cable (adds arm/head streaming for the mimic; R1 EDU)",
    )
    b.add_argument("--sim-profile", choices=["r1air", "ideal"], default="r1air",
                   help="sim backend: r1air behaves and looks like our R1 AIR as measured (dead zone, turn asymmetry, 1 Hz state, "
                   "fisheye venue camera); ideal is the old perfect robot in a small room")
    b.add_argument("--sim-seed", type=int, help="seed for the simulator's randomness (r1air), for repeatable runs")
    b.add_argument("--sim-battery", type=float, help="battery percent at start (r1air; default 85)")
    b.add_argument("--sim-scene", help="scene JSON for the r1air simulator (default: the built-in venue lobby)")
    b.add_argument("--sim-camera-clean", action="store_true",
                   help="r1air camera without the real camera's artifacts (colour noise, blue shadows, lens-rim leak, H.264 "
                   "blocks; simworld/camera_fx.py), e.g. for depth and floor-plan benches")
    b.add_argument("--iface", help="network interface on the robot network, e.g. en5 or eth0 (unitree backend)")
    b.add_argument("--robot-ip", help="robot's IP on your Wi-Fi (webrtc backend; also UNITREE_ROBOT_IP). Omit when on the robot's own hotspot")
    b.add_argument("--serial", help="robot serial number, to find it on the Wi-Fi instead of --robot-ip (webrtc backend)")
    b.add_argument("--aes-key", help="the robot's AES-128 key (webrtc backend; better: UNITREE_AES_128_KEY)")
    b.add_argument("--camera", help="'sim', 'webrtc', 'none', a device index, /dev/videoN or a GStreamer pipeline (default: sim for sim, none otherwise)")
    b.add_argument("--camera-split", choices=["none", "left", "right"], default="none", help="keep one eye of a side-by-side stereo frame")
    b.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach the bridge from another machine")
    b.add_argument("--port", type=int, default=8765)
    b.add_argument("--token", help="require this token (X-R1-Token header or ?token=); also R1AI_TOKEN")
    b.add_argument("--allow-modes", action="store_true", help="allow stand/sit/damp mode changes over HTTP")
    b.add_argument("--no-build-3d", dest="build_3d", action="store_false",
                   help="don't record keyframes and build the live 3D map from the start (it is on by default; needs the depth extra)")
    b.add_argument("--no-restore-on-stop", dest="restore_on_stop", action="store_false",
                   help="after a STOP, don't bring the arms back to neutral or the FSM back from a routine the bridge "
                        "started (on by default; never from a seated, lying, damped or tilted robot: r1ai.stop_restore)")
    b.add_argument("--allow-performances", action="store_true",
                   help="allow the robot's own dances and kung fu routines from the viewer (never from the MCP tools)")
    b.add_argument("--max-vx", type=float, default=0.3)
    b.add_argument("--max-vy", type=float, default=0.2)
    b.add_argument("--max-wz", type=float, default=0.6)
    b.add_argument("--max-duration", type=float, default=2.0)
    b.add_argument("--pilot-max-step", type=float, help="longest forward step per AI look, in m (default 1.5 on the sim, 0.8 on a real robot)")
    b.add_argument("--pilot-settle", type=float, default=0.5, help="seconds the pilot waits after a move before it looks (cover the video delay)")
    b.set_defaults(func=_bridge)

    m = sub.add_parser("mcp", help="MCP server (stdio) for Claude Code / Codex")
    m.add_argument("--bridge", help="bridge URL (default R1AI_BRIDGE_URL or http://127.0.0.1:8765)")
    m.set_defaults(func=_mcp)

    w = sub.add_parser("mimic", help="copy your arm (and waist/head) movements from a webcam")
    w.add_argument("--bridge", default=os.environ.get("R1AI_BRIDGE_URL", "http://127.0.0.1:8765"))
    w.add_argument("--token", default=os.environ.get("R1AI_TOKEN"))
    w.add_argument("--camera", default="0", help="webcam index or a video file")
    w.add_argument("--mirror", action="store_true", help="mirror image: your right arm moves the robot's left arm")
    w.add_argument("--no-waist", action="store_true", help="do not turn the waist")
    w.add_argument("--head", action="store_true", help="also copy head yaw/pitch (noisier)")
    w.add_argument("--rate", type=float, default=30.0, help="max targets per second sent to the bridge")
    w.add_argument("--dry-run", action="store_true", help="do not send anything; just show the tracking")
    w.add_argument("--live", action="store_true", help="start sending immediately instead of paused")
    w.add_argument("--model", choices=["lite", "full", "heavy"], default="full", help="MediaPipe pose model size")
    w.set_defaults(func=_mimic)

    g = sub.add_parser("poses", help="your pose from a webcam triggers the robot's built-in gestures (any R1, incl. AIR)")
    g.add_argument("--bridge", default=os.environ.get("R1AI_BRIDGE_URL", "http://127.0.0.1:8765"))
    g.add_argument("--token", default=os.environ.get("R1AI_TOKEN"))
    g.add_argument("--camera", default="0", help="webcam index or a video file")
    g.add_argument("--mirror", action="store_true", help="mirror image: your LEFT hand raised -> the robot's right_hand_up")
    g.add_argument("--hold", type=float, default=0.8, help="seconds a pose must be held before it fires (wave: 0.4 after the swing is seen)")
    g.add_argument("--cooldown", type=float, default=8.0, help="seconds after a gesture before any other may fire")
    g.add_argument("--dry-run", action="store_true", help="never send; only show what would be sent")
    g.add_argument("--live", action="store_true", help="start sending immediately instead of paused (needed with --no-window)")
    g.add_argument("--no-window", action="store_true", help="no preview window (headless); events are printed")
    g.add_argument("--model", choices=["lite", "full", "heavy"], default="full", help="MediaPipe pose model size")
    g.set_defaults(func=_poses)

    wf = sub.add_parser("wifi", help="put the robot on a Wi-Fi network over Bluetooth LE, like the app (any R1, incl. AIR)")
    wf.add_argument("--aes-key", help="the robot's AES-128 key (also UNITREE_AES_128_KEY; scripts/robot.sh reads the Keychain)")
    wf.add_argument("--address", help="the robot's BLE address/UUID (default: the first R1 found)")
    wf.add_argument("--timeout", type=float, default=8.0, help="BLE scan/reply timeout in seconds")
    wsub = wf.add_subparsers(dest="wifi_cmd", required=True)
    wsub.add_parser("scan", help="find R1 robots advertising over BLE (read-only, no key needed)")
    wsub.add_parser("status", help="handshake and read the robot's time, serial and AP MAC (read-only, changes nothing)")
    wc = wsub.add_parser("connect", help="provision a Wi-Fi network (STA by default)")
    wc.add_argument("ssid")
    wc.add_argument("password")
    wc.add_argument("--country", default="US", help="two-letter Wi-Fi country code (regulatory domain)")
    wc.add_argument("--ap", action="store_true", help="AP mode instead of STA (turns the robot into an access point)")
    wc.add_argument("--yes-ap", action="store_true", help="confirm --ap (it takes the robot off Wi-Fi)")
    wf.set_defaults(func=_wifi)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
