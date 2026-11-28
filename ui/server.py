"""Local FastAPI bridge for the engine's framed binary stdout protocol."""
import asyncio
import csv
import json
import os
from pathlib import Path
import struct
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from scripts.mpi_launcher import check_mpi_backends, mpi_launcher

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("NBODY_ENGINE", ROOT / "build/nbody")).resolve()
RESULTS = Path(os.environ.get("NBODY_RESULTS", ROOT / "results")).resolve()
STATIC = Path(__file__).resolve().parent / "static"
HEADER = struct.Struct("<4sIQddd")
MAX_WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
BENCHMARK_COLUMNS = (
    "backend", "n", "workers", "precision", "sweep", "median_ms", "energy_drift",
    "serial_speedup", "strong_speedup", "efficiency", "weak_efficiency",
    "cpu", "available_cpus", "run_utc",
)
app = FastAPI(title="Gravity Lab")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Settings(BaseModel):
    backend: str
    scenario: Literal["plummer", "cube", "collision", "disk"] = "plummer"
    n: int = Field(default=1000, ge=1, le=50000)
    dt: float = Field(default=0.002, gt=0, le=0.1)
    theta: float = Field(default=0.5, ge=0, le=2)
    workers: int = Field(default=min(8, MAX_WORKERS), ge=1, le=MAX_WORKERS)


async def engine_status(check_launcher=True):
    proc = await asyncio.create_subprocess_exec(str(ENGINE), "--list", stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await proc.communicate()
    if proc.returncode:
        raise RuntimeError(stderr.decode(errors="replace").strip() or "Backend probe failed.")
    statuses = json.loads(stdout)
    if check_launcher:
        await check_mpi_backends(statuses, ENGINE, mpi_launcher(), min(2, MAX_WORKERS))
    return statuses


@app.get("/")
async def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/backends")
async def backends():
    try:
        return {"backends": await engine_status(), "max_workers": MAX_WORKERS}
    except (OSError, RuntimeError) as error:
        return {"backends": [], "max_workers": MAX_WORKERS, "error": str(error)}


@app.get("/api/benchmarks")
async def benchmarks():
    try:
        with (RESULTS / "benchmarks.csv").open(newline="") as file:
            return [{key: row.get(key) for key in BENCHMARK_COLUMNS} for row in csv.DictReader(file)]
    except FileNotFoundError:
        return Response(status_code=404)


@app.get("/api/benchmarks.csv")
async def benchmark_csv():
    file = RESULTS / "benchmarks.csv"
    if not file.is_file():
        return Response(status_code=404)
    return FileResponse(file, media_type="text/csv", headers={"Cache-Control": "no-cache"})


def engine_argv(settings):
    backend = settings.backend
    ranks = [*mpi_launcher(), "-n", str(settings.workers)] if backend.startswith("mpi-") else []
    return [*ranks, str(ENGINE), "--backend", backend, "--scenario", settings.scenario,
            "--n", str(settings.n), "--dt", str(settings.dt), "--theta", str(settings.theta),
            "--threads", str(settings.workers), "--precision", "float" if backend.startswith("cuda-") else "double",
            "--steps", "0", "--stream", "--interactive",
            "--energy-samples", "256" if settings.n > 4096 else "0"]


async def read_frame(proc, expected_count):
    header = await proc.stdout.readexactly(HEADER.size)
    magic, count, *_ = HEADER.unpack(header)
    if magic != b"NB01" or count != expected_count:
        raise RuntimeError("The engine sent an invalid frame header.")
    return header + await proc.stdout.readexactly(count * 12)


async def stop_engine(proc):
    if proc.stdin:
        proc.stdin.close()
    try:
        await asyncio.wait_for(proc.wait(), 2)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()


@app.websocket("/ws/simulation")
async def simulation(socket: WebSocket):
    origin = socket.headers.get("origin")
    if origin and urlsplit(origin).netloc != socket.headers.get("host"):
        await socket.close(code=1008)
        return
    await socket.accept()
    proc = None
    stderr = None
    try:
        settings = Settings.model_validate(await socket.receive_json())
        statuses = await engine_status(check_launcher=settings.backend.startswith("mpi-"))
        selected = next((row for row in statuses if row["name"] == settings.backend), None)
        if selected is None or not selected["available"]:
            raise ValueError(selected["reason"] if selected else "Unknown backend.")
        proc = await asyncio.create_subprocess_exec(
            *engine_argv(settings), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stderr = asyncio.create_task(proc.stderr.read())
        await socket.send_bytes(await read_frame(proc, settings.n))
        while await socket.receive_text() == "next":
            proc.stdin.write(b"\n")
            await proc.stdin.drain()
            await socket.send_bytes(await read_frame(proc, settings.n))
    except WebSocketDisconnect:
        return
    except ValidationError as error:
        await socket.send_json({"error": error.errors()[0]["msg"]})
        await socket.close(code=1008)
    except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError):
        detail = (await stderr).decode(errors="replace").strip() if stderr else ""
        await socket.send_json({"error": detail or "The engine closed its frame stream."})
        await socket.close(code=1011)
    except (OSError, ValueError, RuntimeError) as error:
        await socket.send_json({"error": str(error)})
        await socket.close(code=1011)
    else:
        await socket.close()
    finally:
        if proc:
            await stop_engine(proc)
        if stderr:
            await stderr
