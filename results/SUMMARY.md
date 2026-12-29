# Measured results

Run UTC 2026-11-28T17:09:22+00:00. Engine source commit `unavailable`.
12th Gen Intel(R) Core(TM) i7-12650H with 10 physical cores and 16 available logical CPUs. The host inventory reported NVIDIA GeForce RTX 3070 Ti Laptop GPU, 620.73.04.

| Backend | N at final size point | Median ms per step | Signed relative energy drift | Drift minus serial |
|---|---:|---:|---:|---:|
| serial | 8,000 | 350.405 | 2.480e-04 | 0.000e+00 |
| omp-static | 32,000 | 1214.314 | 1.739e-05 | — |
| omp-dynamic | 32,000 | 940.417 | 1.739e-05 | — |
| omp-guided | 32,000 | 1187.060 | 1.739e-05 | — |
| mpi-allgather | 16,000 | 418.787 | 1.046e-05 | — |
| cuda-tiled | 65,536 | 65.844 | 2.186e-05 | — |
| barnes-hut | 32,000 | 706.638 | 1.727e-05 | — |
| barnes-hut-omp | 64,000 | 495.861 | -1.733e-05 | — |

At fixed N = 2,000, the highest observed OpenMP static speedup was 2.95× at 15 threads (19.7% parallel efficiency).

`barnes-hut` first beat `serial` at a measured size of N = 4,000 (69.15 ms versus 88.20 ms per step). `barnes-hut-omp` first beat `omp-static` at a measured size of N = 8,000 (52.17 ms versus 70.34 ms per step).

| θ | Relative RMS acceleration error |
|---:|---:|
| 0 | 1.2015e-15 |
| 0.1 | 3.2017e-05 |
| 0.3 | 1.1231e-03 |
| 0.5 | 5.5345e-03 |
| 0.7 | 1.4892e-02 |
| 1 | 4.3221e-02 |

![Strong-scaling speedup](figures/speedup.png)
[PDF](figures/speedup.pdf)

![Strong-scaling parallel efficiency](figures/efficiency.png)
[PDF](figures/efficiency.pdf)

![Strong and weak scaling](figures/scaling.png)
[PDF](figures/scaling.pdf)

![All-pairs throughput](figures/gflops.png)
[PDF](figures/gflops.pdf)

![Barnes–Hut crossover](figures/crossover.png)
[PDF](figures/crossover.pdf)

![CUDA block-size sensitivity](figures/tile_sizes.png)
[PDF](figures/tile_sizes.pdf)

![Barnes–Hut force error versus theta](figures/theta_error.png)
[PDF](figures/theta_error.pdf)
