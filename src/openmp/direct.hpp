#pragma once

#include "core/model.hpp"
#include <omp.h>

namespace nbody {

inline int thread_count(const Options& options) {
    return options.threads == 0 ? omp_get_max_threads() : options.threads;
}

template<class T> class OpenMP final : public Backend<T> {
public:
    explicit OpenMP(const Options& options)
        : threads_(thread_count(options)), gravity_(static_cast<T>(options.gravity)),
          eps2_(static_cast<T>(options.epsilon * options.epsilon)) {
        if (options.backend == "omp-dynamic") schedule_ = omp_sched_dynamic;
        if (options.backend == "omp-guided") schedule_ = omp_sched_guided;
    }

    void accelerate(const State<T>& state, Axes<T>& result) override {
        omp_set_schedule(schedule_, schedule_ == omp_sched_static ? 0 : 8);
        const auto n = static_cast<std::ptrdiff_t>(state.size());
        #pragma omp parallel for schedule(runtime) num_threads(threads_)
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            result.set(i, direct_acceleration(state, i, gravity_, eps2_));
        }
    }

private:
    int threads_;
    omp_sched_t schedule_ = omp_sched_static;
    T gravity_, eps2_;
};

} // namespace nbody
