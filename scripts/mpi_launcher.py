"""Discover and probe an MPI launcher for a local run."""
import asyncio
import os
import shlex
import shutil


def mpi_launcher():
    configured = os.environ.get("MPI_LAUNCHER")
    if configured:
        return tuple(shlex.split(configured))
    executable = shutil.which("mpiexec") or shutil.which("mpirun")
    return (executable,) if executable else ()


async def check_mpi_backends(statuses, engine, launcher, ranks):
    candidates = [row for row in statuses if row["available"] and row["name"].startswith("mpi-")]
    if candidates:
        reason = await launch_error(engine, launcher, ranks)
        if reason:
            for row in candidates:
                row.update(available=False, reason=reason)


async def launch_error(engine, launcher, ranks):
    if not launcher:
        return "MPI launcher is unavailable"
    command = [*launcher, "-n", str(ranks), str(engine), "--mpi-probe"]
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        return f"MPI launcher could not start {ranks} rank(s): {error}"
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 15)
    except asyncio.TimeoutError:
        if process.returncode is None:
            process.kill()
        await process.wait()
        return f"MPI launch probe timed out with {ranks} rank(s)"
    if process.returncode:
        detail = next(iter((stderr or stdout).decode(errors="replace").strip().splitlines()), "")
        return f"MPI launcher failed to start {ranks} rank(s)" + (f": {detail}" if detail else "")
    if stdout.strip() != str(ranks).encode():
        return f"MPI launcher did not establish a communicator with {ranks} rank(s)"
    return ""
