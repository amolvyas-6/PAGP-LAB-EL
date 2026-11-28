#pragma once

#include "core/model.hpp"

namespace nbody {

template<class T> class Serial final : public Backend<T> {
public:
    explicit Serial(const Options& options)
        : gravity_(static_cast<T>(options.gravity)), eps2_(static_cast<T>(options.epsilon * options.epsilon)) {}

    void accelerate(const State<T>& state, Axes<T>& result) override {
        for (std::size_t i = 0; i < state.size(); ++i) {
            result.set(i, direct_acceleration(state, i, gravity_, eps2_));
        }
    }

private:
    T gravity_, eps2_;
};

} // namespace nbody
