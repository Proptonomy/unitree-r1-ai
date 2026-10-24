"""End-to-end: a real MCP client starts `r1ai mcp` over stdio against a live sim bridge."""

import math
import os
import socket
import sys
import threading
import time

import pytest

pytest.importorskip("mcp")
if sys.version_info < (3, 10):
    pytest.skip("MCP server needs Python 3.10+", allow_module_level=True)

import anyio
import uvicorn

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera

try:  # mcp >= 2
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
except ImportError:  # pragma: no cover
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client


def _field(obj, snake, camel):
    """mcp 2.x uses snake_case attributes, 1.x camelCase."""
    return getattr(obj, snake) if hasattr(obj, snake) else getattr(obj, camel)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def bridge_url():
    sim = SimRobot()
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(sim, SimCamera(sim, 320, 200)), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.05)
    yield "http://127.0.0.1:%d" % port, sim
    server.should_exit = True
    t.join(5)
    sim.close()


def test_mcp_tools_end_to_end(bridge_url):
    url, sim = bridge_url

    async def run():
        # run the server from this checkout, whatever the environment's editable install points at
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
        params = StdioServerParameters(command=sys.executable, args=["-m", "r1ai.cli", "mcp", "--bridge", url], env=env)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name for t in (await session.list_tools()).tools}
                assert {"look", "move", "look_direction", "stop", "gesture", "get_state"} <= tools
                assert "set_mode" not in tools  # mode changes are opt-in

                res = await session.call_tool("look", {})
                kinds = [c.type for c in res.content]
                assert kinds == ["text", "image"]
                assert _field(res.content[1], "mime_type", "mimeType") == "image/jpeg"

                x0 = sim.x
                res = await session.call_tool("move", {"forward_m": 0.3})
                assert not _field(res, "is_error", "isError"), res.content
                assert "moved" in res.content[0].text and res.content[1].type == "image"
                assert sim.x - x0 == pytest.approx(0.3, abs=0.05)

                # turn first, then walk along the new heading (not an arc)
                x0, y0 = sim.x, sim.y
                res = await session.call_tool("move", {"turn_deg": 60, "forward_m": 0.3})
                assert "turned 60" in res.content[0].text
                assert sim.heading == pytest.approx(math.radians(60), abs=0.06)
                assert (sim.x - x0, sim.y - y0) == (pytest.approx(0.15, abs=0.05), pytest.approx(0.26, abs=0.05))

                res = await session.call_tool("move", {"forward_m": 5})
                assert "shortened" in res.content[0].text

    anyio.run(run)
