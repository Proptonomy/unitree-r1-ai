"""A TCP proxy with a speed limit, each way, and a delay: a poor connection for testing, without touching the Mac's network settings.

    python3 avp/tests/web/slow_proxy.py <listen port> <target port> <KB/s down> <KB/s up> [delay ms]
"""

from __future__ import annotations

import asyncio
import sys
import time


class Limit:
    """A token bucket: this many bytes a second, with one tenth of a second of burst."""

    def __init__(self, rate: float):
        self.rate = rate
        self.tokens = rate / 10
        self.last = time.monotonic()

    async def take(self, n: int):
        while True:
            now = time.monotonic()
            self.tokens = min(self.rate / 10, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens > 0:
                self.tokens -= n
                return
            await asyncio.sleep(max(0.002, -self.tokens / self.rate))


async def pipe(reader, writer, limit: Limit, delay: float):
    """Bytes leave `delay` after they've got through the limit. The delay is on each byte's way, not between chunks: a sleep per chunk would itself be a speed limit."""
    queue: asyncio.Queue = asyncio.Queue()

    async def send():
        try:
            while True:
                due, data = await queue.get()
                if data is None:
                    break
                wait = due - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                writer.write(data)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
    sender = asyncio.create_task(send())
    try:
        while True:
            data = await reader.read(4096)
            if not data:
                break
            await limit.take(len(data))
            queue.put_nowait((time.monotonic() + delay, data))
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        queue.put_nowait((0.0, None))
        await sender


async def serve(listen: int, target: int, down: float, up: float, delay: float):
    # One limit for all connections: a page's many requests share one line, as they would on a real one.
    down_limit, up_limit = Limit(down * 1000), Limit(up * 1000)

    async def handle(r, w):
        tr, tw = await asyncio.open_connection("127.0.0.1", target)
        await asyncio.gather(pipe(r, tw, up_limit, delay / 2), pipe(tr, w, down_limit, delay / 2))
    server = await asyncio.start_server(handle, "127.0.0.1", listen)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    listen, target, down, up = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    asyncio.run(serve(listen, target, down, up, float(sys.argv[5]) / 1000 if len(sys.argv) > 5 else 0.0))
