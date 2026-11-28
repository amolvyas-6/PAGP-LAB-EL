# Parallel N-body simulation using OpenMP, MPI, and CUDA

RV College of Engineering, Bengaluru

Parallel Architecture and GPU Programming Lab, Part B

Abhyuday Sharma (1RV23CS012), Akshat Arya (1RV23CS026), Amol Vyas (1RV23CS032)

## Introduction

Gravitational N-body simulation follows particles whose accelerations depend on their mutual positions. Computing every directed interaction gives a simple correctness oracle, and the independent target computations offer several ways to parallelize the same force law.

## Problem statement

Integrate a seeded, collisionless system using softened Newtonian gravity and leapfrog. Compare position, velocity, and energy drift with a serial baseline. Quantify the cost of scheduling, data exchange, and host/device transfers and measure the accuracy–time trade-off of hierarchical force approximation.

## Literature review

Barnes and Hut [1] group distant masses into hierarchical cells. Burtscher and Pingali [2] discuss mapping tree construction and traversal onto a CUDA GPU. Bedorf et al. [3] demonstrate a sparse tree whose stages remain on the GPU. Nyland et al. [4] use a shared-memory tile to reuse sources across CUDA threads in all-pairs computation. Gangavarapu et al. [5] compare OpenMP and CUDA implementations of the N-body problem.

## Methodology

We evolve equal-mass Plummer, cube, disk, and colliding disk configurations using the same kick–drift–kick integrator. The experiment and live demo use one laptop. MPI ranks run as local processes when the launcher is available, and CUDA uses the laptop GPU when the driver grants access. The benchmark sweeps N, threads, ranks, CUDA block size, and tree opening angle for the backends it can run. It excludes startup and diagnostic work from the integration timing. Accelerator transfer and MPI force exchange remain inside each step. We report median per-step times, matching-serial comparison where a baseline is available, and strong and weak scaling with one-worker normalization. Direct throughput uses the 20 FLOP-per-interaction convention associated with [4].

## Implementation

The C++17 engine owns structure-of-arrays state. CPU threads own independent targets, MPI ranks own local slices, and the GPU uses packed position/mass records. Serial and guided OpenMP Barnes–Hut share an octree and the same opening rule. Both tree modes use summed mass and center of mass. The FastAPI bridge forwards binary frames as the browser requests them. The WebGL viewport and benchmark chart run locally without remote JavaScript assets.

## Results

Run the benchmark campaign described in the [README](../README.md#benchmarks) to generate the measured summary, figures, and raw data. The summary records the host configuration and the reasons any backends were skipped.

## Discussion

- **Memory bandwidth and data reuse.** The direct loop rereads sources for every target. On CPU this puts pressure on caches as N grows. Shared memory lets CUDA threads reuse a tile and PCIe copies add a fixed cost each step. Compare GPU tiles and CPU throughput only when those data exist.
- **Communication overhead.** Allgather creates a replicated source view. Communication takes a larger share of each step as the workload per rank decreases.
- **Load imbalance.** Direct targets have the same interaction count, which favors low-overhead static chunks. Tree traversal depth varies with local particle density. Guided scheduling lets idle threads take remaining work while the tree build itself remains serial.
- **Warp divergence.** The CUDA direct loops have mostly uniform work. Partial tiles and self interaction branches affect some lanes. GPU tree traversal would introduce variable walk lengths and branch paths. GPU profiling on the laptop can quantify the effect for the implemented direct kernels once CUDA is accessible.
- **Accuracy.** Smaller θ visits more children. Its limiting error is mainly rounding and changed accumulation order. The Barnes–Hut approximation uses each accepted cell’s total mass and center of mass.

## Conclusion

The project compares identical softened force and integration semantics through shared-memory, distributed-memory, and GPU direct kernels and adds a tunable octree approximation. The benchmark suite measures the variants available on the host and records their timing and accuracy for comparison.

## References

[1] J. Barnes and P. Hut, “A hierarchical O(N log N) force-calculation algorithm,” *Nature*, vol. 324, pp. 446–449, 1986.

[2] M. Burtscher and K. Pingali, “An efficient CUDA implementation of the tree-based Barnes Hut n-body algorithm,” in *GPU Computing Gems Emerald Edition*, 2011, ch. 6.

[3] J. Bedorf, E. Gaburov and S. Portegies Zwart, “A sparse octree gravitational N-body code that runs entirely on the GPU processor,” *J. Comput. Phys.*, vol. 231, no. 7, pp. 2825–2839, 2012.

[4] L. Nyland, M. Harris and J. Prins, “Fast N-body simulation with CUDA,” in *GPU Gems 3*, 2008, ch. 31.

[5] T. Gangavarapu, H. Pal, P. Prakash, S. Hegde and V. Geetha, “Parallel OpenMP and CUDA implementations of the N-body problem,” 2019.
