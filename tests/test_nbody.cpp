#include "core/model.hpp"
#include "core/mpi_session.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <type_traits>

using namespace nbody;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

double norm(Vec3<double> v) { return std::sqrt(v.norm2()); }

void force_test() {
    State<double> state(2);
    state.position.set(1, {2, 0, 0});
    state.mass = {3, 5};
    const auto a = direct_acceleration(state, 0, 1.0, 0.0);
    const auto b = direct_acceleration(state, 1, 1.0, 0.0);
    require(a.x == 1.25 && a.y == 0 && a.z == 0, "two-body analytic acceleration");
    auto net = a * state.mass[0];
    net += b * state.mass[1];
    require(net.norm2() == 0, "mass-weighted action and reaction");
    const auto soft = direct_acceleration(state, 0, 1.0, 1.0);
    require(std::abs(soft.x - 10/std::pow(5.0, 1.5)) < 1e-14 && soft.x < a.x, "softened force");
    state.position.set(1, {});
    require(direct_acceleration(state, 0, 1.0, 1.0).norm2() == 0, "coincident softened bodies");
    const auto energy = diagnose(state, Options{});
    require(std::abs(energy.energy() + 750.0) < 1e-12, "softened potential");
}

void serial_test() {
    force_test();
    Options o;
    o.n = 96;
    for (const auto* scenario : {"plummer", "cube", "collision", "disk"}) {
        o.scenario = scenario;
        const auto first = initial_state<double>(o);
        const auto second = initial_state<double>(o);
        require(first.position.x == second.position.x && first.velocity.y == second.velocity.y,
                "seeded initial conditions are reproducible");
        ++o.seed;
        require(first.position.x != initial_state<double>(o).position.x, "seed changes the system");
    }
    o.scenario = "plummer";
    o.dt = 0.001;
    Simulation<double> sim(o);
    const auto initial = diagnose(sim.snapshot(), o);
    sim.prepare();
    double peak = 0;
    for (int i = 0; i < 500; ++i) {
        sim.step();
        if ((i+1)%10 == 0) peak = std::max(peak, std::abs(relative_drift(initial, diagnose(sim.snapshot(), o))));
    }
    const auto final = diagnose(sim.snapshot(), o);
    require(peak < 5e-4, "peak energy drift after 500 steps: " + std::to_string(peak));
    require(norm(final.momentum - initial.momentum) / initial.momentum_scale < 1e-12, "momentum conservation");
    std::cout << "Peak relative energy drift " << peak << '\n';
}

template<class T>
void compare_backend(const std::string& name, std::size_t count) {
    Options parallel;
    parallel.n = count;
    parallel.backend = name;
    parallel.threads = 3;
    parallel.block = 32;
    if (name.rfind("barnes-hut", 0) == 0) parallel.theta = 0;
    auto options = parallel;
    options.backend = "serial";
    Simulation<T> candidate(parallel);
    Simulation<T> reference(options);
    candidate.prepare();
    reference.prepare();
    for (int step = 0; step < 25; ++step) {
        candidate.step();
        reference.step();
    }
    const auto actual = candidate.snapshot();
    if (!candidate.backend().root()) return;
    const auto expected = reference.snapshot();
    const double tolerance = std::is_same_v<T, float> ? 3e-5 : 1e-10;
    require(actual.size() == expected.size(), "backend lost bodies");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::sqrt((actual.position.at(i) - expected.position.at(i)).norm2()) < tolerance,
                "position differs from serial");
        require(std::sqrt((actual.velocity.at(i) - expected.velocity.at(i)).norm2()) < tolerance,
                "velocity differs from serial");
    }
    const auto initial = diagnose(initial_state<T>(options), options);
    const auto parallel_energy = diagnose(actual, parallel);
    const auto serial_energy = diagnose(expected, options);
    require(std::abs(relative_drift(initial, parallel_energy) - relative_drift(initial, serial_energy))
                < tolerance, "energy drift differs from serial");
    require(norm(parallel_energy.momentum - initial.momentum) < tolerance, "momentum conservation");
}

double relative_force_error(const Axes<double>& actual, const Axes<double>& expected) {
    double delta = 0, scale = 0;
    for (std::size_t i = 0; i < expected.x.size(); ++i) {
        delta += (actual.at(i) - expected.at(i)).norm2();
        scale += expected.at(i).norm2();
    }
    return std::sqrt(delta / scale);
}

void tree_test(const std::string& name) {
    Options o;
    o.n = 512;
    o.threads = 3;
    const auto state = initial_state<double>(o);
    Axes<double> exact(o.n), approximate(o.n);
    make_backend<double>(o)->accelerate(state, exact);
    o.backend = name;
    double previous = 1;
    for (double theta : {1.0, 0.7, 0.5, 0.3, 0.1, 0.0}) {
        o.theta = theta;
        make_backend<double>(o)->accelerate(state, approximate);
        const double error = relative_force_error(approximate, exact);
        std::cout << "theta " << theta << ", relative RMS acceleration error " << error << '\n';
        require(error < previous, "Barnes-Hut error did not shrink on the seeded fixture");
        if (theta == 0.5) require(error < 0.03, "theta 0.5 exceeds RMS tolerance");
        if (theta == 0) require(error < 1e-12, "theta 0 differs from all-pairs beyond roundoff");
        previous = error;
    }
    o.theta = 0.5;
    o.n = 96;
    Simulation<double> sim(o);
    const auto initial = diagnose(sim.snapshot(), o);
    sim.prepare();
    for (int step = 0; step < 200; ++step) sim.step();
    const auto final = diagnose(sim.snapshot(), o);
    require(std::abs(relative_drift(initial, final)) < 0.01, "Barnes-Hut energy drift");
    require(norm(final.momentum - initial.momentum) / initial.momentum_scale < 0.01,
            "Barnes-Hut momentum drift");

    State<double> coincident(2);
    coincident.mass = {1, 1};
    Axes<double> result(2);
    make_backend<double>(o)->accelerate(coincident, result);
    require(result.at(0).norm2() == 0 && result.at(1).norm2() == 0, "tree bucket handles coincident bodies");
}

int main(int argc, char** argv) {
    const std::string backend = argc > 1 ? argv[1] : "serial";
    for (const auto& entry : availability()) {
        if (entry.name == backend && !entry.available) {
            std::cout << "Skipped " << backend << " (" << entry.reason << ")\n";
            return 77;
        }
    }
    MpiSession mpi(backend.rfind("mpi-", 0) == 0, argc, argv);
    try {
        if (backend == "serial") {
            serial_test();
        } else {
            if (backend == "barnes-hut" || backend == "barnes-hut-omp") tree_test(backend);
            compare_backend<double>(backend, 83);
            compare_backend<float>(backend, 83);
            if (backend.rfind("mpi-", 0) == 0) compare_backend<double>(backend, 2);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        mpi.abort();
        return 1;
    }
}
