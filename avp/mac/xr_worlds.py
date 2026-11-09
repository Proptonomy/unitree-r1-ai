"""What the Safari page can play in: world packages (avp/worlds/FORMAT.md), the layers it draws them with, and who may see them. Simulation only.

The page gets a scene as layers, each fetched once and kept by its key: the world, the robot, the task's things. A task or a robot changes one layer, not 8 MB.

Worlds from real floor plans are private (FORMAT.md): they must never go through a public tunnel. `Gate` is what stands in the way: such a server binds to the
LAN's addresses only, refuses to start or switch with a tunnel to its ports running, and turns away any request that came through one.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import ipaddress
import json
import os
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("R1AI_WORLDS", Path.home() / ".cache/r1ai/avp_worlds"))
APARTMENT, FLOOR = "apartment", "floor"
PUBLIC_KINDS = ("synthetic",)       # anything else came from a real place
TUNNELS = ("cloudflared", "ngrok", "localtunnel", "bore ", "tailscale funnel", "zrok")
FORWARD_HEADERS = (b"cf-connecting-ip", b"cf-ray", b"cf-visitor", b"cdn-loop", b"x-forwarded-for", b"forwarded", b"x-real-ip", b"true-client-ip")


@dataclass
class World:
    id: str
    name: str
    kind: str
    path: Path | None = None
    doc: dict = field(default_factory=dict)

    @property
    def private(self) -> bool:
        return self.kind not in PUBLIC_KINDS

    @property
    def visual(self) -> Path | None:
        p = self.path / "visual.g1h" if self.path else None
        return p if p and p.exists() else None

    def physics(self, robot: str) -> Path | None:
        p = self.path / "physics" / f"{robot}.mjb" if self.path else None
        return p if p and p.exists() else None

    def menu(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "private": self.private}


def _package(folder: Path) -> World | None:
    try:
        doc = json.loads((folder / "world.json").read_text())
    except (OSError, ValueError):
        return None
    if doc.get("format") != 1 or doc.get("id") != folder.name:
        print(f"Skipping {folder.name}: its world.json isn't format 1 with this id", flush=True)
        return None
    # A world nobody marked is a real one: its name and kind are its maker's word, and the safe guess is the private one.
    return World(folder.name, str(doc.get("name", folder.name)), str(doc.get("kind", "floorplan")), folder, doc)


def catalog(cache: Path | None = None) -> dict[str, World]:
    """Every world there is. The bare floor and the simulator's apartment are always here, whether or not a package of the apartment has been built."""
    worlds = {FLOOR: World(FLOOR, "Empty floor", "synthetic"), APARTMENT: World(APARTMENT, "The apartment", "synthetic")}
    root = Path(cache) if cache else CACHE
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and not folder.name.startswith(("_", ".")) and folder.name != FLOOR:
                w = _package(folder)
                if w:
                    worlds[w.id] = w
    return worlds


# ---- layers --------------------------------------------------------------------------------------------------------------------------------

def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


class Layer:
    """One piece of a scene as the page fetches it. The key is a hash of what's in it, so a page's copy can't be stale."""

    def __init__(self, name: str, doc: dict, private: bool = False, textures: list[bytes] | None = None):
        text = json.dumps(doc, separators=(",", ":")).encode()
        digest = hashlib.sha256(text)
        for t in textures or ():
            digest.update(t)
        self.key = f"{name}-{digest.hexdigest()[:12]}"
        self.doc = doc
        self.private = private
        self.textures = textures or []
        self.smaller: dict[tuple[int, int], bytes] = {}
        self.plain = text
        self.gz = gzip.compress(text, 6)

    def summary(self) -> dict:
        return {"key": self.key, "bytes": len(self.gz), "plain": len(self.plain), "texture_bytes": sum(len(t) for t in self.textures)}

    def texture(self, i: int, factor: int = 1) -> bytes | None:
        if not 0 <= i < len(self.textures):
            return None
        if factor <= 1:
            return self.textures[i]
        if (i, factor) not in self.smaller:
            self.smaller[(i, factor)] = half_png(self.textures[i], factor)
        return self.smaller[(i, factor)]


def encode_mesh(v: np.ndarray, n: np.ndarray, f: np.ndarray) -> dict:
    """stream.fine_mesh's form: 16-bit positions, 8-bit normals, and 32-bit triangles only where there are too many vertices for 16."""
    lo = v.min(axis=0)
    step = max(float((v.max(axis=0) - lo).max()) / 65535.0, 1e-9)
    out = {"v": _b64(np.round((v - lo) / step).astype(np.uint16)), "q": [*np.round(lo, 6).tolist(), step], "n": _b64(np.round(np.clip(n, -1, 1) * 127).astype(np.int8)), "nf": int(len(f))}
    if len(v) > 65535:
        out["f"], out["fw"] = _b64(f.astype(np.uint32)), 4
    else:
        out["f"] = _b64(f.astype(np.uint16))
    return out


def read_visual(path: Path) -> tuple[dict, list, list]:
    """A visual.g1h, version 1 or 2: its header, each group's positions, normals, uvs and triangles in MuJoCo's axes (the file has RealityKit's), and its textures' PNG bytes."""
    with open(path, "rb") as fh:
        if fh.read(4) != b"G1HS":
            raise ValueError(f"{path}: not a G1HS file")
        version, size = struct.unpack("<II", fh.read(8))
        if version not in (1, 2):
            raise ValueError(f"{path}: version {version}")
        header = json.loads(fh.read(size))
        groups = []
        for g in header["groups"]:
            nv, nt = int(g["vertices"]), int(g["triangles"])
            v = np.frombuffer(fh.read(nv * 12), "<f4").reshape(nv, 3)
            n = np.frombuffer(fh.read(nv * 12), "<f4").reshape(nv, 3)
            uv = np.frombuffer(fh.read(nv * 8), "<f4").reshape(nv, 2) if g.get("uv") else None
            f = np.frombuffer(fh.read(nt * 12), "<u4").reshape(nt, 3)
            # RealityKit x, y, z -> MuJoCo x, -z, y. A rotation, so the triangles keep their winding.
            groups.append((g, np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]), np.column_stack([n[:, 0], -n[:, 2], n[:, 1]]), uv, f))
        textures = [fh.read(int(t["bytes"])) for t in header.get("textures", [])]
    return header, groups, textures


def visual_layer(world: World) -> Layer:
    """The world's own drawing: each group of its visual.g1h one mesh with its material. A baked world's light is in its textures, fetched after the shapes (Layer.textures)."""
    header, groups, textures = read_visual(world.visual)
    geoms, meshes = [], {}
    for g, v, n, uv, f in groups:
        if not len(f) or g.get("kind") in ("robot", "prop"):     # those move, and are drawn from the simulation
            continue
        mesh = encode_mesh(v, n, f)
        if uv is not None and len(uv):
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            scale = np.maximum(hi - lo, 1e-9)
            mesh["t"] = _b64(np.round((uv - lo) / scale * 65535).astype(np.uint16))
            mesh["tq"] = [float(lo[0]), float(lo[1]), float(scale[0]), float(scale[1])]
        meshes[g["name"]] = mesh
        geoms.append({"type": "mesh", "mesh": g["name"], "body": -1, "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "size": [0, 0, 0], "rgba": g["rgba"], "srgb": True, "rough": g.get("roughness", 0.8), "metal": g.get("metallic", 0.0),
                      "kind": g.get("kind", "static"), **{k: g[k] for k in ("texture", "unlit", "specular", "culling") if k in g}})
    doc = {"geoms": geoms, "meshes": meshes, "lamps": header.get("lamps", []), "height": header.get("wallHeight"), "triangles": header.get("triangles"), "baked": bool(header.get("baked")), "sun": header.get("sun"),
           "probe": header.get("probe"), "probeExponent": header.get("probeExponent", 0), "textures": [{"width": t["width"], "height": t["height"], "bytes": t["bytes"], "name": t["name"]} for t in header.get("textures", [])]}
    return Layer(f"world-{world.id}", doc, world.private, textures)


def half_png(data: bytes, factor: int) -> bytes:
    """A smaller copy of a texture, for a slow connection."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im = im.resize((max(1, im.width // factor), max(1, im.height // factor)), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=False, compress_level=6)
    return out.getvalue()


def scene_layer(name: str, sc: dict, keep_static: bool = True, private: bool = False, srgb: bool = False) -> Layer:
    """Part of a stream.scene() as a layer: body numbers become names, so a layer doesn't depend on which model made it."""
    names = sc["bodies"]
    geoms = []
    for g in sc["geoms"]:
        if g["body"] < 0 and not keep_static:
            continue
        geoms.append({**g, "body": names[g["body"]] if g["body"] >= 0 else -1, **({"srgb": True} if srgb else {})})
    used = {g["mesh"] for g in geoms if g.get("mesh") is not None}
    return Layer(name, {"geoms": geoms, "meshes": {k: v for k, v in sc["meshes"].items() if k in used}}, private)


# ---- who may see what ----------------------------------------------------------------------------------------------------------------------

def is_lan(host: str | None) -> bool:
    """A loopback or private address. Tailscale's 100.64/10 isn't: it reaches outside the room."""
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if ip in ipaddress.ip_network("100.64.0.0/10"):
        return False
    return ip.is_private and not ip.is_link_local


def through_tunnel(headers, client_host: str | None) -> bool:
    """Whether a request came from outside the room: a proxy's headers, or an address that isn't ours. A tunnel's client connects from localhost, so the headers are what show it."""
    names = {k.lower() for k, _ in headers}
    return any(h in names for h in FORWARD_HEADERS) or not is_lan(client_host)


def running_tunnels(ps=None) -> list[str]:
    """The command lines of what could be a public tunnel on this machine."""
    try:
        out = ps if ps is not None else subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip()[:200] for line in out.splitlines() if any(t in line for t in TUNNELS) and "grep" not in line]


def tunnel_to(ports: tuple[int, ...], lines: list[str]) -> list[str]:
    """Those that name one of these ports: such a tunnel is certainly this server's."""
    return [line for line in lines if any(str(p) in line for p in ports)]


LOUD = "\n" + "!" * 100 + "\n{}\n" + "!" * 100 + "\n"


class Gate:
    """Kept in front of every request. private: is a private world loaded now? ports: this server's."""

    def __init__(self, ports: tuple[int, ...]):
        self.ports = ports
        self.private = False
        self.blocked = ""       # a tunnel turned up while a private world was loaded: only this machine gets through

    def check_tunnels(self, lines: list[str] | None = None) -> tuple[list[str], list[str]]:
        """(tunnels to this server, other tunnels on this machine)"""
        lines = running_tunnels() if lines is None else lines
        mine = tunnel_to(self.ports, lines)
        return mine, [line for line in lines if line not in mine]

    def may_load_private(self, lines: list[str] | None = None) -> str | None:
        """Why a private world can't be loaded, or None. Another tunnel on this machine could be pointed here: that's a warning, not a refusal, since it's detected only by its name."""
        mine, others = self.check_tunnels(lines)
        if mine:
            return f"A tunnel to this server is running: {mine[0]}. Private worlds never go through a public tunnel. Stop it first."
        if others:
            print(LOUD.format(f"WARNING: a private world, and something that may be a public tunnel is running on this Mac:\n  {others[0]}\nCheck it isn't pointed at this server."), flush=True)
        return None

    def watch(self, lines: list[str] | None = None) -> bool:
        """Every few seconds while a private world is loaded. True if it has just had to shut the door."""
        if not self.private or self.blocked:
            return False
        mine, _ = self.check_tunnels(lines)
        if mine:
            self.blocked = f"A tunnel to this server started: {mine[0]}"
            print(LOUD.format(f"PRIVATE WORLD AND A PUBLIC TUNNEL: {self.blocked}\nOnly this Mac gets through now. Stop the tunnel and restart the server."), flush=True)
            return True
        return False

    def refusal(self, headers, client_host: str | None) -> str | None:
        """Why this request gets nothing, or None."""
        if self.blocked and not (client_host and ipaddress.ip_address(client_host.split("%")[0]).is_loopback and not through_tunnel(headers, client_host)):
            return "This server has a private world loaded and has shut itself to everyone but this Mac: a tunnel was found."
        if self.private and through_tunnel(headers, client_host):
            return "This world is private: it can't be reached through a tunnel or from outside the local network."
        return None


class GateMiddleware:
    """Before anything else on every HTTP request and socket."""

    def __init__(self, app, gate: Gate):
        self.app = app
        self.gate = gate

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        client = scope.get("client")
        host = client[0] if client else None
        scope["through_tunnel"] = through_tunnel(scope.get("headers", ()), host)
        why = self.gate.refusal(scope.get("headers", ()), host)
        if why is None:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": why[:100]})
            return
        body = why.encode()
        await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
