"""Launch C++ timing runs and join them into reproducible sweeps."""
import argparse
import asyncio
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess

from scripts.mpi_launcher import check_mpi_backends, mpi_launcher

ROOT = Path(__file__).resolve().parents[1]
FLOPS_PER_INTERACTION = 20


def command_text(*argv):
    try:
        run = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        return run.stdout.strip() if run.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def available_cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def hardware(engine, mpi):
    compilation_db = engine.parent / "compile_commands.json"
    build_commands = json.loads(compilation_db.read_text()) if compilation_db.exists() else []
    compiler = None
    cuda_compiler = None
    for entry in build_commands:
        if entry["file"].endswith("/src/core/model.cpp"):
            compiler = shlex.split(entry["command"])[0]
        if entry["file"].endswith("/src/cuda/direct.cu"):
            cuda_compiler = shlex.split(entry["command"])[0]
    lscpu = command_text("lscpu", "-J")
    cpu_values = ({x["field"].rstrip(":"): x["data"] for x in json.loads(lscpu)["lscpu"]}
                  if lscpu else {})
    gpu = command_text("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    if not gpu:
        for info in glob.glob("/proc/driver/nvidia/gpus/*/information"):
            gpu = next((line.partition(":")[2].strip() for line in Path(info).read_text().splitlines()
                        if line.startswith("Model:")), None) or gpu
    return {
        "cpu": cpu_values.get("Model name", platform.processor() or "unknown"),
        "logical_cpus": os.cpu_count(),
        "physical_cores": (int(cpu_values["Core(s) per socket"]) * int(cpu_values["Socket(s)"])
                           if "Core(s) per socket" in cpu_values and "Socket(s)" in cpu_values else None),
        "available_cpus": available_cpus(),
        "gpu": gpu,
        "os": platform.platform(),
        "compiler": command_text(compiler, "--version") if compiler else None,
        "cuda_compiler": command_text(cuda_compiler, "--version") if cuda_compiler else None,
        "mpi": command_text(*mpi, "--version") if mpi else None,
        "git_commit": command_text("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "build_commands": build_commands,
        "omp_environment": {k: v for k, v in os.environ.items() if k.startswith("OMP_")},
        "mpi_launcher": mpi,
        "run_utc": datetime.now(timezone.utc).isoformat(),
    }


@dataclass(frozen=True)
class Case:
    backend: str
    n: int
    workers: int = 1
    block: int = 128
    theta: float = 0.5
    precision: str = "double"
    eps: float = 0.02


def weak_size(backend, n, p):
    if backend == "barnes-hut-omp":
        target = p * n * math.log(n)
        low, high = n, n * p
        while low < high:
            mid = (low + high) // 2
            if mid * math.log(mid) < target:
                low = mid + 1
            else:
                high = mid
        return low
    return round((1 + math.sqrt(1 + 4 * p * n * (n - 1))) / 2)


class Campaign:
    def __init__(self, args):
        self.args = args
        self.engine = Path(args.engine).resolve()
        self.mpi = mpi_launcher()
        self.environment = hardware(self.engine, self.mpi)
        self.measurements = {}
        self.jobs = []
        self.rows = []
        self.max_threads = args.max_threads or available_cpus()
        physical = self.environment["physical_cores"] or available_cpus()
        self.max_ranks = args.max_ranks or min(physical, available_cpus())
        statuses = self.invoke([str(self.engine), "--list"])
        asyncio.run(check_mpi_backends(statuses, self.engine, self.mpi, min(2, self.max_ranks)))
        self.available = [item["name"] for item in statuses if item["available"]]
        self.skipped = {item["name"]: item["reason"] for item in statuses if not item["available"]}

    def invoke(self, argv):
        run = subprocess.run(argv, capture_output=True, text=True, timeout=self.args.timeout)
        if run.returncode:
            raise RuntimeError(f"{shlex.join(argv)} exited {run.returncode}: {run.stderr.strip()}")
        return json.loads(run.stdout)

    def argv(self, case):
        is_mpi = case.backend.startswith("mpi-")
        prefix = [*self.mpi, "-n", str(case.workers)] if is_mpi else []
        return [*prefix, str(self.engine), "--backend", case.backend, "--n", str(case.n),
                "--precision", case.precision, "--threads", str(case.workers),
                "--theta", str(case.theta), "--block", str(case.block), "--eps", str(case.eps),
                "--seed", str(self.args.seed), "--scenario", self.args.scenario, "--dt", str(self.args.dt)]

    def measure(self, case):
        if case in self.measurements:
            return self.measurements[case]
        sample_count = 256 if case.n > 4096 else 0
        argv = self.argv(case) + ["--steps", str(self.args.steps), "--repeats", str(self.args.repeats),
                                 "--warmups", str(self.args.warmups), "--energy-samples", str(sample_count)]
        raw = self.invoke(argv)
        raw.update(energy_target_samples=sample_count or case.n)
        self.measurements[case] = raw
        print(f"{case.backend:17} N={case.n:<7} P={case.workers:<3} block={case.block:<4} "
              f"theta={case.theta:<4} {case.precision:6} {raw['median_ms']:10.3f} ms", flush=True)
        return raw

    def record(self, sweep, case, scaling_baseline=None, extra=None):
        self.measure(case)
        self.jobs.append((sweep, case, scaling_baseline, extra or {}))

    def sizes(self):
        for backend in self.available:
            threads = self.workers(backend)
            n = self.args.min_n
            while True:
                case = Case(backend, n, threads, precision="float" if backend.startswith("cuda-") else "double")
                self.record("size", case)
                if n == self.args.max_n or self.measure(case)["median_ms"] >= self.args.step_budget_ms:
                    break
                n = min(2*n, self.args.max_n)

    def workers(self, backend):
        if backend.startswith("mpi-"):
            return self.max_ranks
        if backend.startswith("omp-") or backend == "barnes-hut-omp":
            return self.max_threads
        return 1

    def scaling(self):
        for backend in self.available:
            if backend in ("serial", "cuda-tiled", "barnes-hut"):
                continue
            strong = Case(backend, self.args.strong_n)
            weak = Case(backend, self.args.min_n)
            for workers in range(1, self.workers(backend) + 1):
                self.record("strong", replace(strong, workers=workers), strong)
                n = weak_size(backend, weak.n, workers)
                if n <= self.args.max_n:
                    self.record("weak", replace(weak, workers=workers, n=n), weak)

    def theta_and_tiles(self):
        for method in ("barnes-hut", "barnes-hut-omp"):
            if method in self.available:
                for theta in (0, 0.1, 0.3, 0.5, 0.7, 1.0):
                    case = Case(method, self.args.min_n, self.workers(method), theta=theta)
                    accuracy = self.invoke(self.argv(case) + ["--force-check"])
                    self.record("theta", case, extra=accuracy)
        if "cuda-tiled" in self.available:
            for block in self.args.blocks:
                self.record("tile", Case("cuda-tiled", self.args.strong_n, block=block, precision="float"))

    def run(self):
        self.sizes()
        self.scaling()
        self.theta_and_tiles()
        max_serial_n = max(case.n for case in self.measurements if case.backend == "serial")
        for _, case, _, _ in self.jobs:
            if case.n <= max_serial_n:
                self.measure(Case("serial", case.n, precision=case.precision, eps=case.eps))
        for sweep, case, baseline, extra in self.jobs:
            measured = self.measure(case)
            row = {**case.__dict__, **measured, **extra, "sweep": sweep, "seed": self.args.seed,
                   "dt": self.args.dt, "warmups": self.args.warmups, "repeats": self.args.repeats}
            serial = self.measurements.get(Case("serial", case.n, precision=case.precision, eps=case.eps))
            ms = row["median_ms"]
            speedup = serial["median_ms"] / ms if serial else None
            row["serial_speedup"] = speedup
            row["serial_relative_drift_delta"] = (
                row["energy_drift"] - serial["energy_drift"] if serial else None)
            row["gflops"] = (FLOPS_PER_INTERACTION * case.n * (case.n-1) / (ms * 1e6)
                             if not case.backend.startswith("barnes-hut") else None)
            row["strong_speedup"] = row["efficiency"] = row["karp_flatt"] = row["weak_efficiency"] = None
            if sweep == "strong":
                strong_speedup = self.measure(baseline)["median_ms"] / ms
                row["strong_speedup"] = strong_speedup
                row["efficiency"] = strong_speedup / case.workers
                if case.workers > 1:
                    inverse_p = 1 / case.workers
                    row["karp_flatt"] = (1 / strong_speedup - inverse_p) / (1 - inverse_p)
            if sweep == "weak":
                row["weak_efficiency"] = self.measure(baseline)["median_ms"] / ms
            self.rows.append(row)

    def save(self, output):
        output.mkdir(parents=True, exist_ok=True)
        payload = {"environment": self.environment, "skipped": self.skipped,
                   "flops_per_interaction": FLOPS_PER_INTERACTION,
                   "campaign": {**{k: v for k, v in vars(self.args).items() if k not in {"engine", "output"}},
                                "resolved_max_threads": self.max_threads,
                                "resolved_max_ranks": self.max_ranks},
                   "rows": self.rows}
        (output / "benchmarks.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        write_csv(output / "benchmarks.csv", self.rows, self.environment, self.skipped)


def write_csv(path, rows, environment, skipped):
    env = {}
    for key, value in environment.items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, separators=(",", ":"))
        elif isinstance(value, str):
            value = value.replace("\n", r"\n")
        env[key] = value
    env["skipped_backends"] = json.dumps(skipped, separators=(",", ":"))
    env["flops_per_interaction"] = FLOPS_PER_INTERACTION
    columns = sorted(set().union(*(row.keys() for row in rows)) - {"samples_ms"})
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*columns, *env], lineterminator="\n")
        writer.writeheader()
        writer.writerows({**{k: v for k, v in row.items() if k in columns}, **env} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="build/nbody")
    parser.add_argument("--output", default="results")
    parser.add_argument("--min-n", type=int, default=1000)
    parser.add_argument("--max-n", type=int, default=65536)
    parser.add_argument("--strong-n", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--step-budget-ms", type=float, default=350)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-threads", type=int)
    parser.add_argument("--max-ranks", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", choices=["plummer", "cube", "collision", "disk"], default="plummer")
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256, 512])
    args = parser.parse_args()
    if not 2 <= args.min_n <= args.strong_n <= args.max_n:
        parser.error("expected 2 <= min-n <= strong-n <= max-n")
    if min(args.steps, args.repeats, args.step_budget_ms, args.timeout, args.dt,
           args.max_threads if args.max_threads is not None else 1,
           args.max_ranks if args.max_ranks is not None else 1) <= 0 or args.warmups < 0:
        parser.error("sizes, counts, budgets and timeouts must be positive and warm-ups nonnegative")
    campaign = Campaign(args)
    for backend, reason in campaign.skipped.items():
        print(f"Skipped {backend}: {reason}", flush=True)
    campaign.run()
    campaign.save(Path(args.output))


if __name__ == "__main__":
    main()
