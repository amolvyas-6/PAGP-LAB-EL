"""Render PNG/PDF figures and SUMMARY.md from benchmarks.json."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "figure.figsize": (8.2, 4.55), "figure.dpi": 100, "savefig.dpi": 180,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.22, "axes.labelcolor": "#17314d", "text.color": "#17314d",
    "axes.titleweight": "bold", "legend.frameon": False, "font.size": 10,
})

COLORS = {
    "serial": "#172b4d", "omp-static": "#007d91", "omp-dynamic": "#b3580d",
    "omp-guided": "#7048aa", "mpi-allgather": "#a62f69",
    "cuda-tiled": "#2a62c2", "barnes-hut": "#9f3c29",
    "barnes-hut-omp": "#416d27",
}

FIGURES = {
    "speedup": "Strong-scaling speedup",
    "efficiency": "Strong-scaling parallel efficiency",
    "scaling": "Strong and weak scaling",
    "gflops": "All-pairs throughput",
    "crossover": "Barnes–Hut crossover",
    "tile_sizes": "CUDA block-size sensitivity",
    "theta_error": "Barnes–Hut force error versus theta",
}


def lines(ax, rows, x, y, label_x, label_y, *, logx=False, logy=False, empty="No measurements in this run"):
    methods = list(dict.fromkeys(row["backend"] for row in rows if row.get(y) is not None))
    if not methods:
        ax.set_axis_off()
        ax.text(0.5, 0.5, empty, ha="center", va="center", wrap=True, transform=ax.transAxes)
        return
    for method in methods:
        group = sorted((r for r in rows if r["backend"] == method and r.get(y) is not None), key=lambda r: r[x])
        ax.plot([r[x] for r in group], [r[y] for r in group], marker="o", markersize=3.8,
                linewidth=1.55, color=COLORS.get(method), label=method)
    ax.set(xlabel=label_x, ylabel=label_y, xscale="log" if logx else "linear",
           yscale="log" if logy else "linear")
    if x == "workers":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(ncol=2 if len(methods) <= 5 else 3, fontsize=8)


def write_figures(output, payload):
    rows = payload["rows"]
    select = lambda sweep: [row for row in rows if row["sweep"] == sweep]
    strong, weak, size, theta, tiles = map(select, ("strong", "weak", "size", "theta", "tile"))
    cuda_reason = payload["skipped"].get("cuda-tiled", "No CUDA tile measurements in this run")
    output.mkdir(parents=True, exist_ok=True)
    for filename, title in FIGURES.items():
        if filename == "scaling":
            fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
            lines(axes[0], strong, "workers", "median_ms", "Workers (fixed N)", "Median step (ms)", logy=True)
            lines(axes[1], weak, "workers", "weak_efficiency", "Workers (fixed work per worker)", "T₁ / Tₚ")
            axes[0].set_title("Strong scaling", loc="left")
            axes[1].set_title("Weak scaling", loc="left")
        else:
            fig, ax = plt.subplots(layout="constrained")
            ax.set_title(title, loc="left", pad=12)
            if filename == "speedup":
                lines(ax, strong, "workers", "strong_speedup", "Workers", "Speedup T₁ / Tₚ")
                if strong:
                    limit = max(row["workers"] for row in strong)
                    ax.plot([1, limit], [1, limit], "--", color="#929cad", linewidth=1, label="Ideal")
                    ax.legend(ncol=2, fontsize=8)
            elif filename == "efficiency":
                lines(ax, strong, "workers", "efficiency", "Workers", "Parallel efficiency")
                if strong:
                    ax.axhline(1, color="#929cad", linewidth=1, linestyle="--")
            elif filename == "gflops":
                lines(ax, size, "n", "gflops", "Particles", "Effective GFLOP/s", logx=True)
            elif filename == "crossover":
                methods = {"serial", "omp-static", "barnes-hut", "barnes-hut-omp"}
                lines(ax, [r for r in size if r["backend"] in methods], "n", "median_ms",
                      "Particles", "Median step (ms)", logx=True, logy=True)
            elif filename == "tile_sizes":
                lines(ax, tiles, "block", "median_ms", "Threads per CUDA block", "Median step (ms)",
                      empty=f"CUDA unavailable\n{cuda_reason}")
            else:
                epsilon = 1e-15
                lines(ax, [{**r, "error": max(r["force_relative_rms"], epsilon)} for r in theta],
                      "theta", "error", "Opening angle θ", "Relative RMS acceleration error", logy=True)
                if theta:
                    ax.text(0.99, 0.03, "Plot floor 10⁻¹⁵", ha="right", transform=ax.transAxes, fontsize=8)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", facecolor="white")
        plt.close(fig)


def measured_markdown(payload):
    env = payload["environment"]
    runs = payload["rows"]
    source = env["git_commit"] or "unavailable"
    lines_out = [
        f"Run UTC {datetime.fromisoformat(env['run_utc']).isoformat(timespec='seconds')}. "
        f"Engine source commit `{source}`.",
        f"{env['cpu']} with {env['physical_cores']} physical cores and "
        f"{env['available_cpus']} available logical CPUs. "
        f"The host inventory reported {env['gpu'] or 'no GPU model'}.",
        "",
        "| Backend | N at final size point | Median ms per step | Signed relative energy drift | Drift minus serial |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in dict.fromkeys(r["backend"] for r in runs if r["sweep"] == "size"):
        row = max((r for r in runs if r["sweep"] == "size" and r["backend"] == method), key=lambda r: r["n"])
        drift = row["serial_relative_drift_delta"]
        drift_cell = f"{drift:.3e}" if drift is not None else "—"
        lines_out.append(f"| {method} | {row['n']:,} | {row['median_ms']:.3f} | {row['energy_drift']:.3e} | {drift_cell} |")

    strong = [r for r in runs if r["sweep"] == "strong" and r["backend"] == "omp-static"]
    if strong:
        best = max(strong, key=lambda r: r["strong_speedup"])
        lines_out.extend(["", f"At fixed N = {best['n']:,}, the highest observed OpenMP static speedup "
                          f"was {best['strong_speedup']:.2f}× at {best['workers']} threads "
                          f"({best['efficiency']:.1%} parallel efficiency)."])
    size_runs = {(r["backend"], r["n"]): r["median_ms"] for r in runs if r["sweep"] == "size"}
    crossovers = []
    for tree, direct in (("barnes-hut", "serial"), ("barnes-hut-omp", "omp-static")):
        matches = sorted(n for method, n in size_runs
                         if method == tree and (direct, n) in size_runs)
        for n in matches:
            tree_ms, direct_ms = size_runs[(tree, n)], size_runs[(direct, n)]
            if tree_ms < direct_ms:
                crossovers.append(f"`{tree}` first beat `{direct}` at a measured size of N = {n:,} "
                                  f"({tree_ms:.2f} ms versus {direct_ms:.2f} ms per step).")
                break
    if crossovers:
        lines_out.extend(["", " ".join(crossovers)])
    theta = sorted((r for r in runs if r["sweep"] == "theta" and r["backend"] == "barnes-hut"),
                   key=lambda r: r["theta"])
    if theta:
        lines_out.extend(["", "| θ | Relative RMS acceleration error |", "|---:|---:|"])
        lines_out.extend(f"| {row['theta']:g} | {row['force_relative_rms']:.4e} |" for row in theta)
    if payload["skipped"]:
        lines_out.extend(["", "Skipped backends", ""])
        lines_out.extend(f"- `{backend}` — {why}." for backend, why in payload["skipped"].items())
    for name, title in FIGURES.items():
        lines_out.extend(["", f"![{title}](figures/{name}.png)", f"[PDF](figures/{name}.pdf)"])
    return "\n".join(lines_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = json.loads((args.results / "benchmarks.json").read_text())
    write_figures(args.results / "figures", data)
    (args.results / "SUMMARY.md").write_text("# Measured results\n\n" + measured_markdown(data) + "\n")


if __name__ == "__main__":
    main()
