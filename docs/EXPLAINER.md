# How the simulation works

Each particle has a position, a velocity, and a mass. The engine creates a starting arrangement from a scenario and a random seed, then repeatedly calculates gravity and moves the particles. The CLI chooses the backend with `--backend`. All backends use the same time-stepping code. [src/main.cpp](../src/main.cpp) · [src/core/model.cpp](../src/core/model.cpp)

## How one particle pulls another

In [src/core/model.hpp](../src/core/model.hpp), `pair_acceleration` calculates how one source particle accelerates a target particle.

```cpp
const auto displacement = source - target;
const T r2 = displacement.norm2() + eps2;
if (r2 == T(0)) return {};
const T inverse = T(1) / std::sqrt(r2);
return displacement * (gm * inverse * inverse * inverse);
```

`displacement` points from the target to the source. `gm` is the gravitational constant times the source mass. `eps2` adds a small amount to the squared distance so nearby particles do not produce extremely large accelerations. The zero check handles particles at the same position when softening is disabled.

## How a time step moves particles

In [src/core/model.hpp](../src/core/model.hpp), `Simulation::step` starts by changing each particle's velocity for half a time step, then moves it using that updated velocity.

```cpp
auto v = state_.velocity.at(i);
v += acceleration_.at(i) * half;
state_.velocity.set(i, v);
auto p = state_.position.at(i);
p += v * dt;
state_.position.set(i, p);
```

Here `dt` is one full step and `half` is half of `dt`. Once all positions have changed, the backend recalculates acceleration. The step finishes with the second half-step velocity update. That new acceleration is saved for the next step. This order is called **kick–drift–kick leapfrog**.

## How the backends divide the work

### Serial and OpenMP

In [src/serial/direct.hpp](../src/serial/direct.hpp), one CPU thread goes through the targets in order. In [src/openmp/direct.hpp](../src/openmp/direct.hpp), OpenMP divides the outer loop among CPU threads.

```cpp
#pragma omp parallel for schedule(runtime) num_threads(threads_)
for (std::ptrdiff_t i = 0; i < n; ++i) {
    result.set(i, direct_acceleration(state, i, gravity_, eps2_));
}
```

Both versions call `direct_acceleration` in [src/core/model.hpp](../src/core/model.hpp). For target `i`, it adds up the pull from every particle `j` except `i` itself. Each thread writes its own targets, so threads can work independently. The number of interactions grows roughly as N².

| OpenMP schedule | How it hands out targets |
|---|---|
| Static | Gives each thread a fixed share up front. |
| Dynamic | Hands out groups of eight as threads finish. |
| Guided | Starts with large groups and shrinks them toward eight. |

### MPI Allgather

In [src/mpi/distributed.hpp](../src/mpi/distributed.hpp), each MPI process, called a rank, owns a slice of the particles. For example, eight particles on three ranks split into groups of 3, 3, and 2.

```cpp
MPI_Allgatherv(chunk_.data(), counts4_[rank_], mpi_type<T>(), sources_.data(),
               counts4_.data(), offsets4_.data(), mpi_type<T>(), MPI_COMM_WORLD);
```

`chunk_` holds the local rank's source data. After the call, `sources_` on every rank holds the full list, so each rank can calculate gravity on its own targets. `MPI_Allgatherv` supports groups of different sizes. Equal groups use `MPI_Allgather`.

### CUDA tiled

In [src/cuda/direct.cu](../src/cuda/direct.cu), each GPU thread handles one target. A group of threads loads a batch of sources, called a tile, into fast shared memory.

```cpp
const int j = base + threadIdx.x;
if (j < n) tile[threadIdx.x] = sources[j];
__syncthreads();
```

The first barrier waits for the whole tile to be ready. The threads then reuse those sources for their own targets. A second barrier waits for everyone to finish reading before the block loads the next tile. The `j < n` check protects the final tile when the particle count is uneven.

### Barnes–Hut

In [src/barnes_hut/tree.hpp](../src/barnes_hut/tree.hpp), the engine builds an octree. Each box can split into eight smaller boxes. Each box tracks its total mass and center of mass. During the walk, this condition decides when a box can stand in for its particles.

```cpp
if (!contains_target && d2 > 0 && node.width / std::sqrt(d2) < theta) {
    sum += pair_acceleration(target_position, Vec3<T>{T(source.x), T(source.y), T(source.z)},
                             gravity * T(node.mass), eps2);
    return;
}
```

For a box of width 1 at distance 5, the ratio is 0.2. At `--theta 0.5`, the code treats that box as one mass. At `--theta 0.1`, it checks the smaller boxes inside. A box containing the target always opens. At `--theta 0`, the walk reaches individual particles. Both variants build the tree on one CPU thread. `barnes-hut-omp` divides the target walks among OpenMP threads.

## How the browser and tests use the engine

- [ui/server.py](../ui/server.py) starts the engine as a subprocess. When the browser asks for another frame, the server tells the engine to advance one step and returns the new particle positions over a WebSocket.
- [tests/test_nbody.cpp](../tests/test_nbody.cpp) compares the direct backends and the θ = 0 trees with serial. It also checks energy drift, momentum change, and how force error changes with θ. Energy drift is how much total energy has changed relative to its starting value. The dashboard may estimate potential energy from a sample for larger runs.
- [bench/run.py](../bench/run.py) measures step time. Strong scaling keeps the same particle count as workers increase. Weak scaling increases the particle count to keep the work per worker roughly constant. Speedup is the one-worker time divided by the multi-worker time.

See the [README](../README.md#what-the-make-commands-do) for the commands that run each part.
