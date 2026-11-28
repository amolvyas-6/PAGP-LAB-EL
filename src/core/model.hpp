#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nbody {

template<class T> struct Vec3 {
    T x{}, y{}, z{};
    Vec3& operator+=(const Vec3& v) { x += v.x; y += v.y; z += v.z; return *this; }
    Vec3 operator-(const Vec3& v) const { return {x - v.x, y - v.y, z - v.z}; }
    Vec3 operator*(T s) const { return {x * s, y * s, z * s}; }
    T norm2() const { return x*x + y*y + z*z; }
};

template<class T> struct Axes {
    std::vector<T> x, y, z;
    explicit Axes(std::size_t n = 0) : x(n), y(n), z(n) {}
    Vec3<T> at(std::size_t i) const { return {x[i], y[i], z[i]}; }
    void set(std::size_t i, const Vec3<T>& v) { x[i] = v.x; y[i] = v.y; z[i] = v.z; }
};

template<class T> struct State {
    Axes<T> position, velocity;
    std::vector<T> mass;
    explicit State(std::size_t n = 0) : position(n), velocity(n), mass(n) {}
    std::size_t size() const { return mass.size(); }
};

struct Options {
    std::string backend = "serial";
    std::string scenario = "plummer";
    std::string precision = "double";
    std::size_t n = 1000;
    std::uint64_t seed = 42;
    double dt = 0.002;
    double epsilon = 0.02;
    double gravity = 1.0;
    double theta = 0.5;
    int threads = 0;
    int block = 128;
};

struct Diagnostics {
    double kinetic{}, potential{};
    Vec3<double> momentum{};
    double momentum_scale{};
    double energy() const { return kinetic + potential; }
};

template<class T>
inline Vec3<T> pair_acceleration(Vec3<T> target, Vec3<T> source, T gm, T eps2) {
    const auto displacement = source - target;
    const T r2 = displacement.norm2() + eps2;
    if (r2 == T(0)) return {}; // Skip coincident pairs when softening is disabled.
    const T inverse = T(1) / std::sqrt(r2);
    return displacement * (gm * inverse * inverse * inverse);
}

template<class T>
inline Vec3<T> direct_acceleration(const State<T>& s, std::size_t i, T gravity, T eps2) {
    Vec3<T> sum;
    const auto target = s.position.at(i);
    for (std::size_t j = 0; j < s.size(); ++j) {
        if (j != i) sum += pair_acceleration(target, s.position.at(j), gravity * s.mass[j], eps2);
    }
    return sum;
}

template<class T> State<T> initial_state(const Options& options);

template<class T>
Diagnostics diagnose(const State<T>& state, const Options& options, std::size_t sample_count = 0);

double relative_drift(const Diagnostics& initial, const Diagnostics& current);

template<class T> class Backend {
public:
    virtual ~Backend() = default;
    virtual void accelerate(const State<T>& state, Axes<T>& acceleration) = 0;
    virtual State<T> local_state(State<T> state) const { return state; }
    virtual State<T> gathered_state(const State<T>& state) const { return state; }
    virtual void synchronize() const {}
    virtual double max_seconds(double seconds) const { return seconds; }
    virtual bool root() const { return true; }
    virtual bool broadcast_continue(bool value) const { return value; }
};

template<class T> std::unique_ptr<Backend<T>> make_backend(const Options& options);

template<class T> class Simulation {
public:
    explicit Simulation(const Options& options)
        : options_(options), backend_(make_backend<T>(options)),
          state_(backend_->local_state(initial_state<T>(options))), acceleration_(state_.size()) {}

    void prepare() { backend_->accelerate(state_, acceleration_); }
    void step() {
        const T dt = static_cast<T>(options_.dt);
        const T half = dt / T(2);
        for (std::size_t i = 0; i < state_.size(); ++i) {
            auto v = state_.velocity.at(i);
            v += acceleration_.at(i) * half;
            state_.velocity.set(i, v);
            auto p = state_.position.at(i);
            p += v * dt;
            state_.position.set(i, p);
        }
        backend_->accelerate(state_, acceleration_);
        for (std::size_t i = 0; i < state_.size(); ++i) {
            auto v = state_.velocity.at(i);
            v += acceleration_.at(i) * half;
            state_.velocity.set(i, v);
        }
    }
    State<T> snapshot() const { return backend_->gathered_state(state_); }
    Backend<T>& backend() { return *backend_; }

private:
    Options options_;
    std::unique_ptr<Backend<T>> backend_;
    State<T> state_;
    Axes<T> acceleration_;
};

struct Availability {
    std::string name;
    bool available;
    std::string reason;
};

std::vector<Availability> availability();

} // namespace nbody
