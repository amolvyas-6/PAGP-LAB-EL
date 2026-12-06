# PAGP Lab guide to parallel gravitational N-body simulation

Parallel Architecture and GPU Programming Lab, Part B · RV College of Engineering, Bengaluru

Abhyuday Sharma · Akshat Arya · Amol Vyas

## 1. What the project does

Imagine a cluster of stars. Each star pulls every other star, so the force on a star changes as the whole cluster moves. Our simulator starts with particles whose positions, velocities, and masses are known, computes their gravitational accelerations, and advances them a short time. Repeating that process produces a trajectory.

The expensive part is evaluating gravity. The **direct** method adds up the pull of every other body for each target, giving **N(N − 1)** directed interactions per force evaluation. There are N(N − 1)/2 distinct pairs, each evaluated in both directions. With four bodies that is 12 interactions. With 1,000 it is 999,000. Doubling N approximately quadruples the work. The evaluation of one target is independent of the evaluation of another because both read the same positions and each writes its own acceleration.

That is the PAGP experiment. **OpenMP** shares targets across CPU threads, **MPI** assigns them to processes that exchange source data, and **CUDA** assigns them to GPU threads that reuse sources in shared memory. All three evaluate the full direct sum. **Barnes–Hut** changes the algorithm by replacing distant groups of bodies with single mass contributions. Every backend plugs into the same C++17 simulator and time integrator. The browser runs that engine for live visualization and reads saved data for the benchmark charts. [Project README](../README.md) · [Final lab presentation](../submission/PAGP_Lab_Presentation.pdf)

## 2. The physics and a complete four-body step

### Initial state and gravity

A body has a 3D position **x**, a 3D velocity **v**, and a mass **m**. The engine uses normalized units. The default run uses seed 42, G = 1, softening ε = 0.02, time step Δt = 0.002, and double precision. A seeded generator initializes one of four setups. Every generated particle has mass 1/N, so total mass is approximately 1. The engine subtracts the mean velocity to start with near-zero total momentum and scales the velocities by √G. [Initial conditions and defaults](../src/core/model.cpp) · [Engine options](../src/core/model.hpp)

| Scenario | How the particles start |
|---|---|
| Plummer sphere | A centrally concentrated spherical cluster. An inverse cumulative-distribution draw gives a radius up to 10, a random direction gives the position, and rejection sampling with a radius-dependent scale gives the speed. This is the default and the benchmark workload. |
| Uniform cube | Positions are uniform in a cube from −1 to 1 on each axis, with small random velocities. |
| Rotating disk | A random angle and a radius of √U, where U is uniform from 0 to 1, spread positions evenly over the disk area. A small vertical offset gives it thickness. Tangential initial velocities give it rotation. |
| Two-galaxy collision | Two offset rotating disks start with velocities directed toward each other. The particles keep their identities and interact through gravity as the disks pass through each other. |

For target i and source j, the displacement **r** points from i to j. Sum the following vector over every j other than i.

```text
r = position[j] − position[i]
acceleration on i from j = G × mass[j] × r / (|r|² + ε²)^(3/2)
```

The numerator points toward the source. The target’s mass cancels when converting force to acceleration using F = ma. For ε = 0, the magnitude at distance d is G × mass[j] / d². Softening adds ε² to the squared distance to tame close encounters. Exact coincidence gives zero contribution with softening because the displacement is zero. With ε = 0, the engine explicitly skips a coincident pair to avoid dividing by zero. The direct solver also skips each body’s interaction with itself. [Force calculation](../src/core/model.hpp)

### Follow one step by hand

Place four bodies on the x-axis at **A = 0, B = 2, C = 6, D = 8**, each with mass 0.25 and initial velocity 0. Use G = 1, ε = 0, and Δt = 0.1 to keep the arithmetic simple. This is a hand-built example. A four-particle CLI run draws positions from one of the seeded scenarios.

On A, all three sources pull to the right. B contributes 0.25/2² = 0.0625, C contributes 0.25/6² ≈ 0.006944, and D contributes 0.25/8² ≈ 0.003906. Together they give **a(A) ≈ 0.073351**. B feels A to its left and C and D to its right, giving −0.25/2² + 0.25/4² + 0.25/6² ≈ **−0.039931**. If we used ε = 1, B’s contribution on A would drop to 0.25 × 2 / 5^(3/2) ≈ 0.044721.

The engine computes the starting acceleration once, then runs **kick–drift–kick leapfrog**.

```text
Prepare       a_old = acceleration at the starting positions
Half kick     v_half = v_old + a_old × Δt/2
Full drift    x_new  = x_old + v_half × Δt
Recompute     a_new  = acceleration at all the new positions
Half kick     v_new  = v_half + a_new × Δt/2
Next step     use a_new as a_old
```

| Body | Starting acceleration | Half-kick velocity | New position after drift | Recomputed acceleration | Final velocity |
|---|---:|---:|---:|---:|---:|
| A | +0.073351 | +0.003668 | 0.000367 | +0.073387 | +0.007337 |
| B | −0.039931 | −0.001997 | 1.999800 | −0.039969 | −0.003995 |
| C | +0.039931 | +0.001997 | 6.000200 | +0.039969 | +0.003995 |
| D | −0.073351 | −0.003668 | 7.999633 | −0.073387 | −0.007337 |

For A, the first kick adds 0.05 × 0.073351 to its velocity. The drift moves it about 0.000367. The engine waits until **all** four new positions are available before summing gravity again. The second kick uses that updated acceleration. After initialization there is **one new force evaluation per step**, because the acceleration from the end of this step is valid at the start of the next. For smooth forces, fixed-step leapfrog is second-order accurate and time-symmetric. A smaller Δt generally improves integration accuracy and requires more steps to cover the same simulated time. [Shared integrator](../src/core/model.hpp)

## 3. How each backend does the force calculation

### Serial direct summation

One CPU thread computes A from B, C, and D, then B from A, C, and D, and so on. Each target sums its contributions into one acceleration vector. The implementation evaluates A ← B and B ← A separately, so each target has a single writer and needs no shared pair updates. The serial result is the reference for checking the other backends. The engine keeps x, y, and z in separate arrays for position and for velocity, with mass in its own array. This layout is called a **structure of arrays**. Direct force evaluation does O(N²) work with O(N) state. [Serial backend](../src/serial/direct.hpp) · [State and direct loop](../src/core/model.hpp)

### OpenMP on shared-memory CPUs

OpenMP distributes the **outer loop over targets**. With two threads and static scheduling, one can calculate A and B while the other calculates C and D. Both threads read all four positions from the same memory. Each thread sums the sources for its assigned target and writes to that target’s own acceleration slot. This ownership avoids write races and removes the need for a lock or reduction in the force loop. The parallel loop completes before integration uses the accelerations.

| Backend | How threads receive targets | Why it matters |
|---|---|---|
| `omp-static` | Assigns each thread its share before the loop starts. | Direct targets all have N − 1 contributions, so the work is naturally even and assignment overhead is low. |
| `omp-dynamic` | Threads take chunks of eight targets as they finish. | Can adapt when workers finish at different times, with extra scheduling overhead. The four-body example fits in one chunk. |
| `omp-guided` | Chunks start larger and shrink toward a minimum of eight, with a possible smaller final chunk. | Reduces the number of assignments early and helps keep threads busy near the end. |

OpenMP still does N(N − 1) directed interactions. The shared position and velocity update loops run on one CPU thread in these backends. For energy and momentum diagnostics, OpenMP reductions combine quantities summed by different threads. Thread count, scheduling, cache behavior, and memory bandwidth can all affect measured speed. [OpenMP backend](../src/openmp/direct.hpp) · [Diagnostic reductions](../src/core/model.cpp)

### MPI with separate process memories

An MPI process is called a **rank**. With four bodies and two ranks, rank 0 owns A and B and rank 1 owns C and D. Each rank starts by generating the same global seeded state and then keeps its assigned contiguous slice. During integration each rank updates only its own bodies. It still needs the current positions and masses of every source to compute gravity.

1. For the initial force evaluation and again after every drift, each rank packs its local bodies as `(x, y, z, G × mass)`.
2. The ranks exchange these records collectively. Equal slices use **`MPI_Allgather`**. Unequal slices use **`MPI_Allgatherv`**, which takes a count and an offset for each slice. With three ranks the same example splits as **[A, B] | [C] | [D]**, with counts 2, 1, 1. Even a rank with zero bodies participates in the collective.
3. Now each rank has a full, ordered copy of the sources. Rank 0 computes A and B from that list. The other ranks compute their own targets. A global index identifies the self interaction to skip. Velocities remain local during this exchange.
4. For a full snapshot the ranks gather position, velocity, and mass arrays to **rank 0** with `MPI_Gatherv`. Rank 0 emits the output. MPI timing uses the maximum elapsed time across ranks, because all ranks need to complete the step.

The calculation is roughly O(N²/P) per rank for P similarly sized slices. Each rank still stores O(N) source data and the force exchange happens at each step. At fixed N, more ranks reduce arithmetic per rank while collective communication and synchronization can take a larger share of the time. The project measurements use MPI processes on **one laptop**, with separate process address spaces. [MPI backend](../src/mpi/distributed.hpp) · [MPI launch and communicator probe](../scripts/mpi_launcher.py)

### CUDA with tiled direct summation

The CPU owns the simulation state and runs leapfrog. At each force evaluation it packs source records as `(x, y, z, G × mass)` and copies them to the GPU. The kernel assigns **one GPU thread per target**. Groups of threads form **blocks**, each with its own small, fast shared memory. The block width is configurable and defaults to 128. Source records use four-component float or double storage.

Think of a tiny block width of two for our four bodies. One block handles A and B, and another handles C and D. Inside the first block:

1. The threads cooperatively load A and B from GPU global memory into the block’s shared memory. One barrier waits until the tile is ready.
2. Both target threads read that same tile and accumulate the applicable contributions. A uses B’s contribution and B uses A’s. Each thread skips itself.
3. A second barrier ensures all readers are done before the tile is overwritten with C and D. The block repeats the load, wait, and compute sequence. The second block loads the same source tiles into its own shared memory for its targets.
4. Each active thread writes its accumulated acceleration. The CPU copies the acceleration results back and completes the final half kick.

With three bodies and a block width of two, the last source tile has one valid entry. The kernel bounds its reads and lets threads without target bodies participate in the cooperative loads and both barriers. Only active target threads accumulate or write results. Tiling lowers repeated source loads from global memory within a block, while the arithmetic remains O(N²). Host packing, data transfers, launch overhead, and synchronization matter to end-to-end time. The direct loop is regular across GPU lanes. Self-skips, final partial tiles, and inactive targets account for some differences across lanes. [CUDA kernel and host data path](../src/cuda/direct.cu)

### Barnes–Hut on the CPU

Barnes–Hut reduces the number of interactions by grouping distant sources. It rebuilds a 3D **octree** at each force evaluation, once initially and again after each drift.

1. Create a bounding cube around the current positions. Insert each particle into the root. A cube that needs to hold multiple particles splits into eight smaller cubes, called octants. At depth 48 a leaf can store a bucket of bodies, which prevents repeated splitting of coincident or tightly clustered positions.
2. Starting at the leaves, compute each occupied node’s **total mass** and **mass-weighted center**. The center is the sum of each position times its mass, divided by total mass.
3. Walk the tree for each target. Skip empty cells. At a leaf, evaluate individual bodies directly and skip the target itself. For an internal cell that excludes the target, measure its width **s** and the distance **d** from the target to its center of mass. If **d > 0 and s/d < θ**, use that cell’s whole mass at its center for one softened gravity contribution. Otherwise open the cell and visit its children. A cell containing the target always opens.

In the four-body example, the root spans x = 0 to 8, with a split at 4. A and B are in the left octant and C and D in the right octant. When calculating A’s acceleration, the left octant opens because it contains A. The right octant has width **4**, total mass **0.5**, and center **x = 7**, giving s/d = 4/7 ≈ **0.571**.

- At **θ = 0.7**, the right octant qualifies. It contributes 0.5/7² ≈ **0.010204** to A. Adding B’s 0.062500 gives **0.072704**.
- At **θ = 0.5**, the right octant opens into leaves. C and D contribute 0.25/6² + 0.25/8² ≈ **0.010851**. Adding B gives the direct result **0.073351**.
- At **θ = 0**, no internal cell qualifies. The tree reaches individual sources and agrees with direct summation up to floating-point rounding because the addition order can differ.

For suitable distributions and θ values, Barnes–Hut typically takes about **O(N log N)** work. Its cost depends on how many cells the targets open and can approach quadratic work when grouping is ineffective. Small N can favor direct summation because the tree has to be built and walked even for a small system. `barnes-hut` builds and walks the tree on one thread. `barnes-hut-omp` builds the same tree on one thread, then shares it read-only and assigns target walks using guided OpenMP scheduling with a minimum chunk parameter of eight. Walk lengths vary with particle location, so scheduling helps distribute that uneven work. The tree build is still a serial part of the step. [Octree implementation](../src/barnes_hut/tree.hpp)

## 4. From an input to a visible result

The command-line entry point selects the backend, scenario, particle count, seed, precision, and time step. The common simulation creates the state and calls the selected backend for initial acceleration and after each drift. Serial and serial Barnes–Hut are always built. CMake enables the other options when the required OpenMP, MPI, or CUDA build support is available. CUDA also needs a working runtime and a visible NVIDIA device. The dashboard and benchmark runner probe the MPI launcher as well as checking whether MPI was built. [CLI](../src/main.cpp) · [Build configuration](../CMakeLists.txt)

```text
Settings → seeded state → initial force evaluation → step 0

Each integration step
Half kick → drift → new force → half kick → completed step
    ↑                                             │
    └──────── reuse acceleration next step ───────┘
```

- **Headless CLI.** The engine runs the requested number of steps and writes a JSON summary with time samples, median step time, initial and final energy, signed energy drift, and momentum change. With `--force-check` it compares a non-MPI backend’s initial accelerations to serial on the same state. [Headless modes](../src/main.cpp)
- **Live dashboard.** On Reset, the browser sends its settings to FastAPI over a WebSocket. FastAPI starts an interactive engine process. The engine prepares acceleration and emits the initial frame, **step 0**. Each browser `next` request leads FastAPI to send one newline to the engine, which performs one step and returns one frame. The frame contains the count, step number, step time, energy, signed drift, and float32 XYZ positions. The browser uploads those positions to WebGL and draws points. Pause stops requesting new frames after any outstanding request. Reset starts again from the seeded initial state. [Server bridge](../ui/server.py) · [Browser frame handling](../ui/static/app.js) · [WebGL renderer](../ui/static/particles.js)
- **Benchmark dashboard.** The Python campaign runs the headless engine across a grid of cases and saves CSV and JSON. Matplotlib generates the figures and summary. The browser charts read the saved CSV through FastAPI and offer metric and backend filters, a table, PNG export, and CSV download. Live **FPS** includes frame transport, diagnostics, and browser rendering. The engine’s **ms/step** measures the integration step. The Benchmarks tab uses timed campaign data. [Benchmark runner](../bench/run.py) · [Plot generator](../bench/plot.py) · [Benchmark view](../ui/static/benchmarks.js)

## 5. How correctness and performance are measured

### Correctness checks

**Energy drift** measures how far current total energy has moved from its initial value. The engine sums kinetic energy `½mv²` and softened pair potential energy `−Gmᵢmⱼ/√(d² + ε²)`. It reports `(E_current − E_initial) / |E_initial|`, or the unscaled difference when initial energy is zero. The dashboard displays the signed drift as a percentage. By default the engine calculates full potential energy, counting each pair once. For N > 4,096 the campaign and dashboard request 256 evenly spaced target indices to estimate the potential. The engine scales their directed sum by N/(2 × 256). Kinetic energy and momentum still use the full state. **Momentum change** is the size of the change in the vector sum `Σ mv`. [Diagnostic implementation](../src/core/model.cpp) · [Sampling settings](../bench/run.py)

**Relative RMS acceleration error** measures force accuracy at the initial positions. It is the square root of the summed squared acceleration differences divided by the summed squared serial accelerations. The CLI also reports the largest acceleration difference scaled by the largest serial acceleration magnitude. These measure the force calculation at one instant. Energy drift measures the behavior of the evolving state and includes integration and rounding effects plus any force approximation. [Force-check implementation](../src/main.cpp)

The tests check two-body gravity against hand calculations, reproducible seeds, energy and momentum drift over multiple steps, and the final positions and velocities of direct backends against serial in float and double. Tree tests check the θ = 0 limit, the seeded error trend as θ decreases, drift at θ = 0.5, and coincident bodies. MPI tests exercise uneven ownership and a case with fewer bodies than ranks. Python tests check actual frame advances, invalid settings, and saved CSV handling. The submission records seven engine tests and three UI tests passing in its validation run. CUDA was skipped in that validation environment. The archived CUDA performance measurements came from a separate run. [Engine tests](../tests/test_nbody.cpp) · [UI tests](../tests/test_ui.py) · [Submitted lab report](../submission/PAGP_Lab_Report.pdf)

### Timing and scaling

Each trial starts from the same seeded state. The archive used one warm-up and five measured trials of three steps, reporting the **median of the five trial mean step times**. The timer covers the leapfrog updates, the force evaluator, the tree build when selected, MPI force exchange, and CUDA packing and copies. Startup, initial acceleration, snapshot collection, and diagnostics sit outside the headless integration interval.

| Sweep or metric | How to read it |
|---|---|
| Size sweep | Increase N and compare ms/step. Compare equal N and matched precision when discussing speedup. The runner uses the configured maximum worker count for each parallel CPU backend, doubles N up to its configured limit, and stops a backend’s size sweep when its step-time budget is reached. |
| Serial speedup | T_serial / T_backend for a matching workload. The runner matches N, precision, and softening under the same campaign settings, when a serial baseline exists. |
| Strong scaling | Hold N fixed and increase CPU threads or MPI ranks. Speedup is Sₚ = T₁/Tₚ using that backend’s own one-worker time. Efficiency is Sₚ/P. An ideal result is P-fold speedup and 100% efficiency. |
| Weak scaling | Increase N with P so estimated work per worker stays about constant. Direct work uses N(N − 1)/P, so N grows approximately as √P. For example N = 1,000 at one worker becomes N = 2,828 at eight. The OpenMP tree uses N log N/P as its sizing estimate, which gives N = 6,316 at eight workers from the same starting N. Weak efficiency is T₁/Tₚ for these different-sized problems. |
| Opening angle and CUDA block width | Sweep θ to compare force error and step time. Separately sweep threads per CUDA block at fixed N to see how tile size affects time. |
| Effective GFLOP/s and Karp–Flatt | For direct runs the campaign estimates throughput using the convention of 20 floating-point operations per interaction. Divide 20 × N(N − 1) by step time in seconds and by 10⁹. Karp–Flatt uses `(1/Sₚ − 1/P) / (1 − 1/P)` for P > 1 as an effective serial fraction that also reflects parallel overhead. |

Amdahl’s law models speedup at fixed N as `1 / (f + (1 − f)/P)`, where f is the fraction of work that runs serially. Even if the parallel part became instantaneous, the speedup in that model would be limited to 1/f. The serial tree build is one example of work that limits the OpenMP tree’s speedup as threads are added.

The benchmark writes `results/benchmarks.csv`, `results/benchmarks.json`, and, after plotting, `results/SUMMARY.md` plus PNG/PDF figures. Backend and hardware availability are recorded in the campaign. The standard plots cover speedup, efficiency, strong and weak scaling, effective throughput, tree crossover, CUDA block width, and θ error. [Campaign and metric calculations](../bench/run.py) · [Plot definitions](../bench/plot.py)

## 6. What the archived laptop results show

These are the **28 November 2026** Plummer-sphere measurements on an Intel Core i7-12650H laptop with 10 physical cores and 16 logical CPUs, an RTX 3070 Ti Laptop GPU, and local MPI. Runs used seed 42, G = 1, Δt = 0.002, and ε = 0.02. CPU rows use double precision. CUDA rows use float and a block width of 128. Both tree rows use θ = 0.5. Values are median wall-clock milliseconds per integration step. [Research paper and archived result tables](../submission/IEEE_Research_Paper.pdf)

| Backend | Workers | N = 4,000 | N = 8,000 |
|---|---|---:|---:|
| Serial direct | 1 CPU thread | 88.20 | 350.40 |
| OpenMP static | 16 threads | 18.40 | 70.34 |
| OpenMP dynamic | 16 threads | 17.66 | 69.72 |
| OpenMP guided | 16 threads | 14.46 | 64.56 |
| MPI Allgather | 10 local ranks | 21.57 | 76.74 |
| CUDA tiled | 1 GPU | 0.519 | 1.092 |
| Serial Barnes–Hut | 1 CPU thread | 69.15 | 144.88 |
| OpenMP Barnes–Hut | 16 threads | 24.63 | 52.17 |

- **Work and crossover.** Doubling N from 4,000 to 8,000 raised serial direct time about 3.97×. Serial Barnes–Hut first beat serial direct at a sampled N of 4,000. The 16-thread tree first beat static OpenMP direct at a sampled N of 8,000, using 25.8% less step time there. These crossover points depend on the distribution, hardware, θ, and sampled sizes.
- **Scaling.** At fixed N = 2,000, static OpenMP’s best measured strong speedup was 2.95× at 15 threads, with 19.7% parallel efficiency. At the same N, MPI took 15.34 ms at one rank, 21.27 ms at four, and 9.85 ms at eight. The MPI points show that runtime can rise or fall as ranks are added on one host. In the one-to-eight-worker weak-scaling runs, static OpenMP’s efficiency was 22.0% and MPI’s was 15.8%.
- **Approximation.** For serial Barnes–Hut at N = 1,000, θ = 0 produced roughly 1.20 × 10⁻¹⁵ relative RMS acceleration error and took 19.77 ms/step. At θ = 0.5 the error was **0.553%** and the time was **8.78 ms/step**. At θ = 1.0 the error rose to **4.32%** and time fell to **2.71 ms/step**. These errors describe one initial state.
- **GPU.** The float CUDA run had the shortest archived times at the two sizes shown. At N = 2,000, block widths 64, 128, 256, and 512 produced 0.272, 0.269, 0.279, and 0.297 ms/step, respectively. The differences among the fastest widths are small, and the width sweep used one particle count.

The archive uses a single host and seed, short runs, and a sampled potential at larger N. It omits the engine commit identifier and reports medians without confidence intervals. MPI scaling is local, and the timing combines all stages within a step. A stage-level profile would be needed to attribute a specific timing difference to scheduling, communication, or CUDA transfers. The final implementation pairs MPI with direct Allgather and uses a CPU Barnes–Hut tree. The Phase 1 proposal discussed ring exchange, GPU tree traversal, and profiling as possible extensions. The Barnes–Hut paper motivates the tree, and the CUDA chapter in *GPU Gems 3* motivates tiled source reuse. [Final lab report](../submission/PAGP_Lab_Report.pdf) · [Research paper](../submission/IEEE_Research_Paper.tex) · [Phase 1 proposal](../submission/NBody_Phase1.pptx)

## 7. Present it to the teacher

> We simulate particles moving under softened gravity. After computing the initial accelerations, each leapfrog step applies a half kick, moves all particles, recomputes gravity, and finishes with a second half kick. Evaluating gravity directly needs every target to read every other body. OpenMP shares that work across CPU threads, MPI exchanges sources between processes, and CUDA reuses batches of sources across GPU threads. Barnes–Hut reduces the number of interactions by approximating distant groups. We check the direct solvers against serial and measure the tree’s accuracy as we change θ. On our archived laptop run, serial Barnes–Hut first beat serial direct at a measured size of 4,000 particles, and θ = 0.5 gave about 0.55% initial acceleration error in the 1,000-particle opening-angle sweep.

**Show it live.** From the repository root, build the engine, check the available backends, and run the force check or dashboard. The CLI and dashboard use the same simulation.

```sh
make build
./build/nbody --list
./build/nbody --backend barnes-hut --force-check --n 1000 --theta 0.5
make ui
```

Open Gravity Lab in a browser. Select **Two-galaxy collision**, set **1,000 particles**, select **OpenMP static** if available or **Serial all-pairs**, and click **Reset**. Point out step 0, pause after a few frames, and explain how the engine’s step time differs from FPS. Then show **Benchmarks → Strong-scaling speedup** with saved results available. Setup, test, MPI, CUDA, and benchmark commands are collected in the README. [Gravity Lab on localhost](http://127.0.0.1:8000) · [Run and setup instructions](../README.md)

**Be ready for these questions.**

- **Why does the drift finish before the force evaluation?** All accelerations for a force phase must use positions from the same instant. Each backend reads a common position snapshot after leapfrog updates those positions.
- **Why can MPI get slower with more ranks?** The force loop does fewer interactions per rank, while every rank still needs the full source list. Collective time, synchronization, and contention can outweigh the saved arithmetic at some worker counts.
- **Is the GPU doing the whole simulation?** It evaluates the direct gravitational accelerations. The host owns the state, integrates position and velocity, and transfers data for each force evaluation. The WebGL GPU work in the browser draws points.
- **Does a higher θ always give the best solver?** A higher θ accepts more distant cells and usually saves traversal work, at the cost of force accuracy. Choose θ for the accuracy required by the workload. At θ = 0 the tree still incurs build and traversal costs while evaluating particle-level contributions.
- **What does a lower energy drift prove?** It shows that total energy changed less in that run. To assess force accuracy and trajectories, also compare accelerations, positions, and velocities to the serial reference under matched settings.
