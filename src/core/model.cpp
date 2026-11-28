#include "core/model.hpp"
#include "serial/direct.hpp"
#include "barnes_hut/tree.hpp"
#ifdef NBODY_OPENMP
#include "openmp/direct.hpp"
#endif
#ifdef NBODY_MPI
#include "mpi/distributed.hpp"
#endif
#ifdef NBODY_CUDA
#include "cuda/direct.hpp"
#endif

#include <algorithm>
#include <random>
#include <stdexcept>

namespace nbody {
namespace {

constexpr double pi = 3.14159265358979323846;

class Sampler {
public:
    explicit Sampler(std::uint64_t seed) : rng_(seed) {}
    double uniform() { return static_cast<double>(rng_() >> 11) * 0x1.0p-53; }
    Vec3<double> direction() {
        const double z = 2 * uniform() - 1;
        const double angle = 2 * pi * uniform();
        const double radius = std::sqrt(1 - z*z);
        return {radius * std::cos(angle), radius * std::sin(angle), z};
    }
    Vec3<double> cube() { return {2*uniform()-1, 2*uniform()-1, 2*uniform()-1}; }
    double plummer_radius() {
        // Truncate the long tail at r=10; this is an inverse CDF draw on [0, 10].
        constexpr double upper_cdf = 0.9851853368415734;
        const double s = std::pow(uniform() * upper_cdf, 2.0 / 3);
        return std::sqrt(s / (1 - s));
    }
    double plummer_speed(double radius) {
        // Rejection sampling of q^2 (1-q^2)^(7/2), with a safe upper bound of 0.1.
        double q, ordinate;
        do {
            q = uniform();
            ordinate = 0.1 * uniform();
        } while (ordinate > q*q * std::pow(1-q*q, 3.5));
        return q * std::sqrt(2.0) / std::pow(1 + radius*radius, 0.25);
    }

private:
    std::mt19937_64 rng_;
};

template<class T> Vec3<T> cast(Vec3<double> v) {
    return {static_cast<T>(v.x), static_cast<T>(v.y), static_cast<T>(v.z)};
}

} // namespace

template<class T> State<T> initial_state(const Options& options) {
    if (options.n == 0) throw std::invalid_argument("N must be positive");
    const auto& scenario = options.scenario;
    if (scenario != "cube" && scenario != "disk" && scenario != "collision" && scenario != "plummer") {
        throw std::invalid_argument("unknown scenario: " + scenario);
    }

    State<T> result(options.n);
    Sampler random(options.seed);
    std::vector<Vec3<double>> velocities(options.n);
    Vec3<double> mean_velocity;
    for (std::size_t i = 0; i < options.n; ++i) {
        Vec3<double> position, velocity;
        if (scenario == "cube") {
            position = random.cube();
            velocity = random.cube() * 0.1;
        } else if (scenario == "disk" || scenario == "collision") {
            const double angle = 2 * pi * random.uniform();
            const double r = std::sqrt(random.uniform());
            const double side = (i % 2 == 0) ? -1 : 1;
            position = {r * std::cos(angle), r * std::sin(angle), 0.04 * (random.uniform() - 0.5)};
            velocity = Vec3<double>{-std::sin(angle), std::cos(angle), 0} * (0.65 * std::sqrt(r));
            if (scenario == "collision") {
                position.x += side * 1.4;
                position.y += side * 0.25;
                velocity.x -= side * 0.45;
            }
        } else {
            const double radius = random.plummer_radius();
            position = random.direction() * radius;
            velocity = random.direction() * random.plummer_speed(radius);
        }
        result.position.set(i, cast<T>(position));
        velocities[i] = velocity;
        mean_velocity += velocity;
    }
    mean_velocity = mean_velocity * (1.0 / options.n);
    for (std::size_t i = 0; i < options.n; ++i) {
        result.velocity.set(i, cast<T>((velocities[i] - mean_velocity) * std::sqrt(options.gravity)));
        result.mass[i] = static_cast<T>(1.0 / options.n);
    }
    return result;
}

template<class T>
Diagnostics diagnose(const State<T>& s, const Options& options, std::size_t sample_count) {
    const std::size_t n = s.size();
    const std::size_t samples = sample_count ? std::min(sample_count, n) : n;
    const double eps2 = options.epsilon * options.epsilon;
    double potential = 0, kinetic = 0, px = 0, py = 0, pz = 0, momentum_scale = 0;
#ifdef NBODY_OPENMP
    const bool parallel = options.backend.rfind("omp-", 0) == 0 || options.backend == "barnes-hut-omp";
    const int threads = parallel ? thread_count(options) : 1;
    #pragma omp parallel for if(parallel) num_threads(threads) reduction(+:kinetic,px,py,pz,momentum_scale)
#endif
    for (std::size_t i = 0; i < n; ++i) {
        const double m = s.mass[i];
        const double vx = s.velocity.x[i], vy = s.velocity.y[i], vz = s.velocity.z[i];
        const double v2 = vx*vx + vy*vy + vz*vz;
        kinetic += 0.5 * m * v2;
        px += m * vx;
        py += m * vy;
        pz += m * vz;
        momentum_scale += m * std::sqrt(v2);
    }
#ifdef NBODY_OPENMP
    #pragma omp parallel for if(parallel) num_threads(threads) schedule(guided) reduction(+:potential)
#endif
    for (std::size_t k = 0; k < samples; ++k) {
        const std::size_t i = k * n / samples;
        const double xi = s.position.x[i], yi = s.position.y[i], zi = s.position.z[i];
        for (std::size_t j = (samples == n ? i + 1 : 0); j < n; ++j) {
            if (j == i) continue;
            const double x = s.position.x[j] - xi;
            const double y = s.position.y[j] - yi;
            const double z = s.position.z[j] - zi;
            const double r2 = x*x + y*y + z*z + eps2;
            if (r2 > 0) potential -= options.gravity * s.mass[i] * s.mass[j] / std::sqrt(r2);
        }
    }
    if (samples != n && samples != 0) potential *= 0.5 * (static_cast<double>(n) / samples);
    return {kinetic, potential, {px, py, pz}, momentum_scale};
}

double relative_drift(const Diagnostics& initial, const Diagnostics& current) {
    const double scale = std::abs(initial.energy());
    return scale == 0 ? current.energy() - initial.energy()
                      : (current.energy() - initial.energy()) / scale;
}

template<class T> std::unique_ptr<Backend<T>> make_backend(const Options& options) {
    if (options.backend == "barnes-hut")
        return std::make_unique<BarnesHut<T>>(options);
    if (options.backend == "serial") return std::make_unique<Serial<T>>(options);
#ifdef NBODY_OPENMP
    if (options.backend == "barnes-hut-omp") return std::make_unique<BarnesHut<T>>(options);
    if (options.backend == "omp-static" || options.backend == "omp-dynamic" || options.backend == "omp-guided")
        return std::make_unique<OpenMP<T>>(options);
#endif
#ifdef NBODY_MPI
    if (options.backend == "mpi-allgather")
        return std::make_unique<Distributed<T>>(options);
#endif
#ifdef NBODY_CUDA
    if (options.backend == "cuda-tiled")
        return make_cuda<T>(options);
#endif
    for (const auto& item : availability()) {
        if (item.name == options.backend) throw std::runtime_error(item.reason);
    }
    throw std::invalid_argument("unknown backend: " + options.backend);
}

std::vector<Availability> availability() {
#ifdef NBODY_OPENMP
    const std::string omp;
#else
    const std::string omp = "OpenMP compiler support unavailable or disabled";
#endif
#ifdef NBODY_MPI
    const std::string mpi;
#else
    const std::string mpi = "MPI headers and libraries unavailable or disabled";
#endif
#ifdef NBODY_CUDA
    const std::string cuda = cuda_unavailable_reason();
#else
    const std::string cuda = "CUDA compiler unavailable or disabled";
#endif
    return {{"serial", true, ""}, {"omp-static", omp.empty(), omp}, {"omp-dynamic", omp.empty(), omp},
            {"omp-guided", omp.empty(), omp}, {"mpi-allgather", mpi.empty(), mpi},
            {"cuda-tiled", cuda.empty(), cuda}, {"barnes-hut", true, ""},
            {"barnes-hut-omp", omp.empty(), omp}};
}

template State<float> initial_state(const Options&);
template State<double> initial_state(const Options&);
template Diagnostics diagnose(const State<float>&, const Options&, std::size_t);
template Diagnostics diagnose(const State<double>&, const Options&, std::size_t);
template std::unique_ptr<Backend<float>> make_backend(const Options&);
template std::unique_ptr<Backend<double>> make_backend(const Options&);

} // namespace nbody
