"""Run the ASGI WebSocket route against the real engine without a listening port."""
import asyncio
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ui.server import HEADER, app, benchmarks


class SimulationSocketTests(unittest.IsolatedAsyncioTestCase):
    async def connect(self):
        from_client = asyncio.Queue()
        from_server = asyncio.Queue()
        scope = {
            "type": "websocket", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "scheme": "ws", "path": "/ws/simulation", "root_path": "", "query_string": b"",
            "headers": [(b"host", b"localhost"), (b"origin", b"http://localhost")],
            "server": ("localhost", 80), "client": ("localhost", 1), "subprotocols": [],
        }
        task = asyncio.create_task(app(scope, from_client.get, from_server.put))
        self.addAsyncCleanup(self.disconnect, from_client, task)
        await from_client.put({"type": "websocket.connect"})
        message = await asyncio.wait_for(from_server.get(), 5)
        self.assertEqual(message["type"], "websocket.accept")
        return from_client, from_server

    async def disconnect(self, from_client, task):
        if not task.done():
            await from_client.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 5)

    async def test_real_frames_follow_advance_commands(self):
        inbound, outbound = await self.connect()
        await inbound.put({"type": "websocket.receive", "text": json.dumps({"backend": "serial", "n": 83})})
        for step in range(4):
            if step:
                await inbound.put({"type": "websocket.receive", "text": "next"})
            message = await asyncio.wait_for(outbound.get(), 5)
            self.assertEqual(message["type"], "websocket.send")
            frame = message["bytes"]
            magic, n, index, ms, energy, drift = HEADER.unpack_from(frame)
            self.assertEqual((magic, n, index, len(frame)), (b"NB01", 83, step, 40 + 12 * 83))
            self.assertTrue(all(math.isfinite(x) for x in struct.unpack_from("<249f", frame, HEADER.size)))
            self.assertLess(energy, 0)
            self.assertLess(abs(drift), 1e-4)
            if step:
                self.assertGreater(ms, 0)
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(outbound.get(), 0.05)

    async def test_invalid_settings_return_an_error(self):
        inbound, outbound = await self.connect()
        await inbound.put({"type": "websocket.receive", "text": json.dumps({"backend": "serial", "n": 0})})
        error = await asyncio.wait_for(outbound.get(), 5)
        self.assertIn("error", json.loads(error["text"]))
        closed = await asyncio.wait_for(outbound.get(), 5)
        self.assertEqual((closed["type"], closed["code"]), ("websocket.close", 1008))

    async def test_benchmark_csv_handles_quoted_fields(self):
        with TemporaryDirectory() as tmp, patch("ui.server.RESULTS", Path(tmp)):
            self.assertEqual((await benchmarks()).status_code, 404)
            (Path(tmp) / "benchmarks.csv").write_text(
                'backend,n,cpu,build_commands\nserial,1000,"Example, Inc.","ignored"\n'
            )
            [row] = await benchmarks()
            self.assertEqual((row["backend"], row["n"], row["cpu"]), ("serial", "1000", "Example, Inc."))
            self.assertNotIn("build_commands", row)


if __name__ == "__main__":
    unittest.main()
