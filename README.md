# Parallel N-body simulation

Parallel Architecture and GPU Programming Lab, Part B · RV College of Engineering, Bengaluru

Abhyuday Sharma (1RV23CS012), Akshat Arya (1RV23CS026), and Amol Vyas (1RV23CS032)

The C++17 engine simulates softened gravity with a kick–drift–kick leapfrog integrator. A local WebGL dashboard runs the same engine and displays benchmark measurements.

## Clone and run

On Linux, install Git, Make, CMake 3.22+, a C/C++ toolchain with C++17 support, and uv with Python 3.11 or newer. Use a WebGL-capable browser for the dashboard. OpenMP is detected from the compiler. MPI and CUDA are optional. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

Replace the URL placeholder with the repository's clone URL.

```sh
git clone "REPOSITORY_URL" PAGP-LAB-EL
cd PAGP-LAB-EL
uv sync --locked
make test
make test-ui
./build/nbody --list
./build/nbody --backend serial --n 1000 --steps 10
```

Generate a small benchmark campaign, then start the dashboard.

```sh
make bench BENCH_ARGS="--min-n 128 --max-n 256 --strong-n 128 --steps 1 --warmups 0 --repeats 1 --max-threads 2 --max-ranks 2"
make ui
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). In **Live simulation**, select **Two-galaxy collision**, set **Particles** to **1,000**, and click **Reset**. Drag to orbit, scroll to zoom, or use the keyboard controls. In **Benchmarks**, select a metric and backend, then use **Export PNG** or **Download CSV**. If port 8000 is busy, run `make ui PORT=8021`. To run offline after syncing dependencies, pass `UV_RUN_FLAGS=--no-sync` to the Make targets that use Python.

## What the Make commands do

Run these commands from the repository folder. Commands that need the engine build it first. CMake recompiles only what has changed.

| Command | What it does |
|---|---|
| `make` or `make all` | Runs the default build. |
| `make build` | Builds the C++ engine at `build/nbody` and builds the test executable. |
| `make test` | Builds the engine, then checks the simulation and the available backends. |
| `make test-ui` | Builds the engine, then tests the Python server, simulation frames, and benchmark data handling. |
| `make bench` | Builds the engine, measures how fast the available backends run, saves the data, and makes plots. |
| `make plots` | Recreates the plots and summary from saved benchmark data. Run `make bench` first if you have no data yet. |
| `make ui` | Builds the engine and starts the local dashboard. Press Ctrl+C in the terminal to stop it. |

You can add a setting after a command to change how it runs.

| Setting | What it controls |
|---|---|
| `BUILD_DIR=build-cpu` | Where the engine and tests are built. The default is `build`. |
| `CMAKE_ARGS="-DNBODY_ENABLE_CUDA=OFF"` | Extra build settings, such as turning off CUDA. |
| `JOBS=2` | How many build jobs run in parallel. The default is 4. |
| `RESULTS=results/laptop` | Where benchmarks save data and where plots and the dashboard read it. The default is `results`. |
| `BENCH_ARGS="--max-threads 2"` | Extra benchmark settings, such as limiting the number of threads tested. |
| `UV_RUN_FLAGS=--no-sync` | Uses the existing Python environment after you have run `uv sync --locked`. |
| `PORT=8021` | Which port the dashboard uses. The default is 8000. |

## Backend commands

| Family | Backend names | Example |
|---|---|---|
| Serial | `serial` | `./build/nbody --backend serial --n 1000` |
| OpenMP | `omp-static`, `omp-dynamic`, `omp-guided` | `./build/nbody --backend omp-static --threads 4 --n 4000` |
| MPI | `mpi-allgather` | `mpiexec -n 2 ./build/nbody --backend mpi-allgather --n 4001` |
| CUDA | `cuda-tiled` | `./build/nbody --backend cuda-tiled --precision float --block 256 --n 16000` |
| Barnes–Hut | `barnes-hut`, `barnes-hut-omp` | `./build/nbody --backend barnes-hut-omp --threads 4 --theta 0.5 --n 10000` |

- For MPI, install an MPI implementation with development headers, libraries, and an MPI launcher, then rerun `make test`. Verify the launcher with `mpiexec -n 2 ./build/nbody --mpi-probe`, which should print `2`. Set `MPI_LAUNCHER` to use a different launcher.
- For CUDA, install the NVIDIA driver and CUDA Toolkit, then verify `nvidia-smi` and `nvcc --version`. Build with `make test CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=86"` for the RTX 3070 Ti Laptop GPU. Use the compute capability of your GPU for other models.
- Use `BUILD_DIR=build-cpu` with `CMAKE_ARGS="-DNBODY_ENABLE_MPI=OFF -DNBODY_ENABLE_CUDA=OFF"` for a separate CPU-only build. Add `-DNBODY_ENABLE_OPENMP=OFF` to restrict that build to serial execution.

Run `./build/nbody --help` for scenarios, precision, and other flags. Defaults include seed 42, G = 1, ε = 0.02, Δt = 0.002, and double precision. To compare Barnes–Hut forces against serial, run `./build/nbody --backend barnes-hut --force-check --n 1000 --theta 0.5`.

## Benchmarks

Stop the live dashboard before timing. Run `make bench` for a full campaign. It generates `results/benchmarks.csv`, `results/benchmarks.json`, `results/SUMMARY.md`, and PNG and PDF plots under `results/figures/`. Use `make plots` to regenerate plots and the summary from existing measurements. Use the same `RESULTS=results/laptop` setting with `make bench`, `make plots`, and `make ui` for a separate campaign.

The benchmark sweeps particle count, strong and weak scaling, Barnes–Hut opening angle, and CUDA block size. Missing backends are recorded as skips. The dashboard can run the live simulation before benchmark data has been generated.

[How the simulation and tests work](docs/EXPLAINER.md) · [Lab report and references](docs/REPORT.md)
