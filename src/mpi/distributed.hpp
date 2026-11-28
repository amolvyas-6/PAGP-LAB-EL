#pragma once

#include "core/model.hpp"
#include <mpi.h>

#include <type_traits>

namespace nbody {

template<class T> MPI_Datatype mpi_type() {
    if constexpr (std::is_same_v<T, float>) return MPI_FLOAT;
    return MPI_DOUBLE;
}

template<class T> class Distributed final : public Backend<T> {
public:
    explicit Distributed(const Options& options)
        : n_(static_cast<int>(options.n)),
          gravity_(static_cast<T>(options.gravity)), eps2_(static_cast<T>(options.epsilon * options.epsilon)) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks_);
        counts_.resize(ranks_);
        offsets_.resize(ranks_);
        int offset = 0;
        for (int r = 0; r < ranks_; ++r) {
            counts_[r] = n_/ranks_ + (r < n_%ranks_);
            offsets_[r] = offset;
            offset += counts_[r];
        }
        chunk_.resize(4 * counts_[rank_]);
        sources_.resize(4 * n_);
        counts4_ = counts_;
        offsets4_ = offsets_;
        for (auto& count : counts4_) count *= 4;
        for (auto& start : offsets4_) start *= 4;
    }

    State<T> local_state(State<T> global) const override {
        State<T> local(counts_[rank_]);
        for (std::size_t i = 0; i < local.size(); ++i) {
            const auto j = offsets_[rank_] + i;
            local.position.set(i, global.position.at(j));
            local.velocity.set(i, global.velocity.at(j));
            local.mass[i] = global.mass[j];
        }
        return local;
    }

    void accelerate(const State<T>& state, Axes<T>& result) override {
        for (std::size_t i = 0; i < state.size(); ++i) {
            const auto p = state.position.at(i);
            chunk_[4*i] = p.x;
            chunk_[4*i+1] = p.y;
            chunk_[4*i+2] = p.z;
            chunk_[4*i+3] = gravity_ * state.mass[i];
        }
        if (n_ % ranks_ == 0) {
            MPI_Allgather(chunk_.data(), counts4_[rank_], mpi_type<T>(), sources_.data(),
                          counts4_[rank_], mpi_type<T>(), MPI_COMM_WORLD);
        } else {
            MPI_Allgatherv(chunk_.data(), counts4_[rank_], mpi_type<T>(), sources_.data(),
                           counts4_.data(), offsets4_.data(), mpi_type<T>(), MPI_COMM_WORLD);
        }
        for (std::size_t i = 0; i < state.size(); ++i) {
            Vec3<T> acceleration;
            const auto p = state.position.at(i);
            const int target = offsets_[rank_] + static_cast<int>(i);
            for (int j = 0; j < n_; ++j) {
                if (j == target) continue;
                const T* source = sources_.data() + 4*j;
                acceleration += pair_acceleration(p, Vec3<T>{source[0], source[1], source[2]},
                                                  source[3], eps2_);
            }
            result.set(i, acceleration);
        }
    }

    State<T> gathered_state(const State<T>& state) const override {
        State<T> global(root() ? n_ : 0);
        gather(state.position.x, global.position.x);
        gather(state.position.y, global.position.y);
        gather(state.position.z, global.position.z);
        gather(state.velocity.x, global.velocity.x);
        gather(state.velocity.y, global.velocity.y);
        gather(state.velocity.z, global.velocity.z);
        gather(state.mass, global.mass);
        return global;
    }

    bool root() const override { return rank_ == 0; }
    void synchronize() const override { MPI_Barrier(MPI_COMM_WORLD); }
    double max_seconds(double seconds) const override {
        double maximum = 0;
        MPI_Reduce(&seconds, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        return maximum;
    }
    bool broadcast_continue(bool value) const override {
        int flag = value;
        MPI_Bcast(&flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return flag != 0;
    }

private:
    void gather(const std::vector<T>& local, std::vector<T>& global) const {
        MPI_Gatherv(local.data(), counts_[rank_], mpi_type<T>(), global.data(), counts_.data(),
                    offsets_.data(), mpi_type<T>(), 0, MPI_COMM_WORLD);
    }

    int n_, rank_{}, ranks_{};
    T gravity_, eps2_;
    std::vector<int> counts_, offsets_, counts4_, offsets4_;
    std::vector<T> chunk_, sources_;
};

} // namespace nbody
