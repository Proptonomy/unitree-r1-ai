"""MCP server that lets Claude Code or Codex see through the R1's camera and move it.

It runs on the laptop (stdio) and only talks to the bridge over HTTP, so the
bridge's limits apply to everything the AI does. Configure with:

  R1AI_BRIDGE_URL     default http://127.0.0.1:8765
  R1AI_TOKEN          bridge token, if the bridge was started with one
  R1AI_ALLOW_MODES=1  also expose set_mode (stand up / sit down / damp). Off by default.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List

import httpx

try:  # mcp >= 2
    from mcp.server.mcpserver import Image, MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    from mcp.server.fastmcp import Image  # type: ignore[no-redef]

INSTRUCTIONS = """\
You control a real Unitree R1 humanoid robot (about 1.2 m tall) through its head camera.
Frame: forward is where the robot's body faces, left is positive, turning left is positive.

How to work:
- Call `look` first. Every movement tool returns a fresh camera image afterwards, so you see the result of each step.
- Move in small steps (<= 0.5 m, <= 45 degrees) and look again. The bridge caps speed and caps each command at a few
  seconds, so a large request moves only part of the way; the reply says what was actually executed.
- Movement is open loop (no odometry): distances are approximate. Re-check with the camera instead of trusting them.
- If anything looks wrong (a person or obstacle close in front, stairs, a drop, the image tilted), call `stop` and tell the user.
- To scan, turn the body in steps (`move` with turn_deg 30-45). `look_direction` (head only) works only on robots with a
  head joint (R1 EDU over the cable); on the R1 AIR it returns an error, so don't rely on it.
A human operator is standing by with the emergency stop.
"""

BRIDGE = os.environ.get("R1AI_BRIDGE_URL", "http://127.0.0.1:8765").rstrip("/")
TOKEN = os.environ.get("R1AI_TOKEN")
ALLOW_MODES = os.environ.get("R1AI_ALLOW_MODES") == "1"

logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per bridge call is noise on stderr

mcp = MCPServer("unitree-r1", instructions=INSTRUCTIONS)
_http = httpx.Client(base_url=BRIDGE, headers={"X-R1-Token": TOKEN} if TOKEN else {}, timeout=10.0)


def _call(method: str, path: str, **kw: Any) -> Dict[str, Any]:
    try:
        r = _http.request(method, path, **kw)
    except httpx.HTTPError as e:
        raise RuntimeError("cannot reach the robot bridge at %s: %s" % (BRIDGE, e))
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError("bridge refused (%s): %s" % (r.status_code, detail))
    return r.json()


def _frame(width: int) -> Any:
    """The camera image, or a short note if there is none. Never raises: a move that
    already happened must still be reported."""
    try:
        r = _http.get("/api/frame.jpg", params={"width": width, "quality": 80})
    except httpx.HTTPError as e:
        return "(no camera image: %s)" % e
    if r.status_code != 200:
        return "(no camera image: bridge said %s %s)" % (r.status_code, r.text[:120])
    return Image(data=r.content, format="jpeg")


def _summary() -> str:
    s = _call("GET", "/api/state")
    robot = s["robot"]
    parts = ["mode=%s" % robot.get("mode")]
    if s.get("fallen"):
        parts.append("WARNING: robot looks tipped over")
    if robot.get("bumped"):
        parts.append("bumped into something")
    if "pose" in robot:  # simulator only
        p = robot["pose"]
        parts.append("sim pose x=%.2f y=%.2f heading=%.0f deg" % (p["x"], p["y"], p["heading_deg"]))
    return ", ".join(parts)


@mcp.tool(structured_output=False)
def look(width: int = 640) -> List[Any]:
    """Get the current head-camera image and a one-line robot status."""
    return [_summary(), _frame(max(160, min(width, 1280)))]


def _step(forward_m: float, left_m: float, turn_deg: float) -> str:
    """One bridge move, waiting until it has finished. Returns what was executed."""
    res = _call("POST", "/api/move", json={"forward_m": forward_m, "left_m": left_m, "turn_deg": turn_deg})
    duration = float(res.get("duration", 0.0))
    if duration == 0.0:
        return ""
    if not res.get("done"):
        time.sleep(duration + 0.4)  # let the step finish and the camera settle (checked turns come back finished)
    p = res["planned"]
    parts = []
    if res.get("achieved_deg") is not None:
        parts.append("turned %.0f deg (asked %.0f, measured by the IMU%s)" % (
            res["achieved_deg"], p["turn_deg"], ", after one correction" if res.get("corrected_deg") else ""))
    elif p["turn_deg"]:
        parts.append("turned %.0f deg" % p["turn_deg"])
    if p["forward_m"] or p["left_m"]:
        parts.append("moved ~forward %.2f m, left %.2f m" % (p["forward_m"], p["left_m"]))
    text = " and ".join(parts)
    if res.get("shortened"):
        text += " (shortened: larger than one command allows; repeat to go further)"
    return text


@mcp.tool(structured_output=False)
def move(forward_m: float = 0.0, left_m: float = 0.0, turn_deg: float = 0.0) -> List[Any]:
    """Turn, then walk, relative to the current pose; then return a fresh camera image.

    turn_deg: degrees to turn left (negative = right); done first, on the spot.
    forward_m: metres forward (negative = backward) and left_m: metres to the left (negative = right),
    measured after the turn. The bridge caps speed and duration; the reply says what was actually executed.
    """
    done = []
    try:
        if turn_deg:
            done.append(_step(0.0, 0.0, turn_deg))
        if forward_m or left_m:
            done.append(_step(forward_m, left_m, 0.0))
    except RuntimeError as e:
        # report what already happened, then the refusal
        prefix = ("; ".join(d for d in done if d) + ". ") if any(done) else ""
        return [prefix + "Stopped: %s. %s" % (e, _summary()), _frame(640)]
    text = "; ".join(d for d in done if d) or "nothing to do"
    return [text + ". " + _summary(), _frame(640)]


@mcp.tool(structured_output=False)
def look_direction(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> List[Any]:
    """Turn only the head and return the image. yaw_deg: left positive (about +-65 max). pitch_deg: down positive (about +-28 max).

    The head returns to the robot's control a few seconds later.
    """
    res = _call("POST", "/api/head", json={"yaw_deg": yaw_deg, "pitch_deg": pitch_deg, "hold_s": 3.0})
    want = res["applied"]
    # wait until the head is actually there (control ramps in over ~1 s, then moves at a capped speed)
    yaw = pitch = float("nan")
    end = time.time() + 4.0
    while time.time() < end:
        joints = _call("GET", "/api/state")["robot"].get("joints") or {}
        yaw, pitch = math.degrees(joints.get("head_yaw", 0.0)), math.degrees(joints.get("head_pitch", 0.0))
        if abs(yaw - want.get("head_yaw", 0.0)) < 2.0 and abs(pitch - want.get("head_pitch", 0.0)) < 2.0:
            break
        time.sleep(0.1)
    time.sleep(0.15)  # let the camera catch up
    note = "" if abs(yaw - want.get("head_yaw", 0.0)) < 2.0 else " (did not fully reach yaw %.0f)" % want.get("head_yaw", 0.0)
    return ["head at yaw %.0f deg, pitch %.0f deg%s" % (yaw, pitch, note), _frame(640)]


@mcp.tool()
def stop() -> str:
    """Stop walking immediately."""
    try:
        _call("POST", "/api/stop")
    except RuntimeError as e:
        return "STOP NOT CONFIRMED: %s. Tell the user to use the remote / emergency stop." % e
    return "stopped"


# 'wave_and_turn' is left out on purpose: it turns the whole body outside the walk caps. Use move(turn_deg=...).
_NOT_FOR_AI = {"wave_and_turn"}


@mcp.tool()
def gesture(name: str) -> str:
    """Play a built-in arm gesture, e.g. 'wave' or 'shake_hand'. get_state() lists all gestures this robot has."""
    allowed = [g for g in _call("GET", "/api/state").get("gestures", ["wave", "shake_hand"]) if g not in _NOT_FOR_AI]
    if name not in allowed:
        raise RuntimeError("gesture must be one of %s" % ", ".join(allowed))
    res = _call("POST", "/api/gesture", json={"name": name})
    if res.get("confirmed") is False:
        return "sent %s (the robot hasn't confirmed yet; some gestures confirm only when finished)" % name
    return "started %s" % name


@mcp.tool()
def get_state() -> Dict[str, Any]:
    """Full robot state from the bridge: mode, body orientation, joint angles, arm control, limits."""
    s = _call("GET", "/api/state")
    s.pop("keypoints", None)
    return s


if ALLOW_MODES:

    @mcp.tool()
    def set_mode(name: str) -> str:
        """Change the robot's high-level mode: 'stance', 'locomotion', 'damp', 'lie_to_stand', 'stand_to_lie'.

        Only with explicit permission from the user each time. 'locomotion' needs the robot standing in stance.
        """
        _call("POST", "/api/mode", json={"name": name})
        return "mode set to %s" % name


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
