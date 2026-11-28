#include "core/model.hpp"
#include "core/mpi_session.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using namespace nbody;
using Clock = std::chrono::steady_clock;

struct Command {
    Options options;
    std::size_t steps = 10;
    std::size_t repeats = 1;
    std::size_t warmups = 0;
    std::size_t energy_samples = 0;
    bool stream = false;
    bool interactive = false;
    bool list = false;
    bool force_check = false;
    bool mpi_probe = false;
    bool help = false;
};

template<class T> T integer(const std::string& text) {
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid integer: " + text);
    return value;
}

double number(const std::string& text) {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid number: " + text);
    return value;
}

Command parse(int argc, char** argv) {
    Command c;
    auto& o = c.options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") { c.help = true; continue; }
        if (key == "--force-check") { c.force_check = true; continue; }
        if (key == "--mpi-probe") { c.mpi_probe = true; continue; }
        if (key == "--list") { c.list = true; continue; }
        if (key == "--stream") { c.stream = true; continue; }
        if (key == "--interactive") { c.interactive = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[i];
        if (key == "--backend") o.backend = value;
        else if (key == "--scenario") o.scenario = value;
        else if (key == "--precision") o.precision = value;
        else if (key == "--n") o.n = integer<std::size_t>(value);
        else if (key == "--seed") o.seed = integer<std::uint64_t>(value);
        else if (key == "--steps") c.steps = integer<std::size_t>(value);
        else if (key == "--energy-samples") c.energy_samples = integer<std::size_t>(value);
        else if (key == "--repeats") c.repeats = integer<std::size_t>(value);
        else if (key == "--warmups") c.warmups = integer<std::size_t>(value);
        else if (key == "--dt") o.dt = number(value);
        else if (key == "--eps") o.epsilon = number(value);
        else if (key == "--gravity") o.gravity = number(value);
        else if (key == "--theta") o.theta = number(value);
        else if (key == "--threads") o.threads = integer<int>(value);
        else if (key == "--block") o.block = integer<int>(value);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (!o.n || o.n > 100000000 || (!c.stream && !c.steps) || !c.repeats ||
        c.repeats > 10000 || c.warmups > 10000 || o.dt <= 0 || o.epsilon < 0 ||
        o.theta < 0 || o.gravity <= 0 || o.threads < 0 || o.block < 1 || o.block > 1024 ||
        (o.precision != "float" && o.precision != "double") || (c.interactive && !c.stream)) {
        throw std::invalid_argument("invalid simulation parameters (see --help)");
    }
    return c;
}

template<class T> void append_unsigned(std::vector<unsigned char>& bytes, T value) {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        bytes.push_back(static_cast<unsigned char>(value >> (8*i)));
    }
}

template<class T> void append_real(std::vector<unsigned char>& bytes, T value) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    static_assert(std::numeric_limits<T>::is_iec559);
    Bits bits;
    std::memcpy(&bits, &value, sizeof(bits));
    append_unsigned(bytes, bits);
}

template<class T>
void frame(const State<T>& state, std::uint64_t step, double ms, double energy, double drift) {
    std::vector<unsigned char> bytes{'N', 'B', '0', '1'};
    bytes.reserve(40 + 12 * state.size());
    append_unsigned(bytes, static_cast<std::uint32_t>(state.size()));
    append_unsigned(bytes, step);
    append_real(bytes, ms);
    append_real(bytes, energy);
    append_real(bytes, drift);
    for (std::size_t i = 0; i < state.size(); ++i) {
        const auto p = state.position.at(i);
        append_real(bytes, static_cast<float>(p.x));
        append_real(bytes, static_cast<float>(p.y));
        append_real(bytes, static_cast<float>(p.z));
    }
    std::cout.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    std::cout.flush();
}

template<class T> int stream(const Command& c) {
    Simulation<T> sim(c.options);
    sim.prepare();
    auto state = sim.snapshot();
    const bool root = sim.backend().root();
    const auto initial = diagnose(state, c.options, c.energy_samples);
    if (root) frame(state, 0, 0, initial.energy(), 0);
    for (std::uint64_t i = 1; c.steps == 0 || i <= c.steps; ++i) {
        if (c.interactive && !sim.backend().broadcast_continue(root && std::cin.get() != EOF)) break;
        const auto start = Clock::now();
        sim.step();
        const double ms = 1000 * sim.backend().max_seconds(
            std::chrono::duration<double>(Clock::now() - start).count());
        state = sim.snapshot();
        if (root) {
            const auto current = diagnose(state, c.options, c.energy_samples);
            frame(state, i, ms, current.energy(), relative_drift(initial, current));
        }
    }
    return 0;
}

template<class T>
std::pair<double, double> acceleration_errors(const Axes<T>& actual, const Axes<T>& expected) {
    double error2 = 0, reference2 = 0, max_error = 0, max_reference = 0;
    for (std::size_t i = 0; i < actual.x.size(); ++i) {
        const double error = (actual.at(i) - expected.at(i)).norm2();
        const double reference = expected.at(i).norm2();
        error2 += error;
        reference2 += reference;
        max_error = std::max(error, max_error);
        max_reference = std::max(reference, max_reference);
    }
    return {reference2 ? std::sqrt(error2 / reference2) : 0,
            max_reference ? std::sqrt(max_error / max_reference) : 0};
}

template<class T> int force_check(const Options& options) {
    if (options.backend.rfind("mpi-", 0) == 0)
        throw std::invalid_argument("--force-check expects a non-distributed backend");
    const auto state = initial_state<T>(options);
    Axes<T> approximate(state.size()), exact(state.size());
    make_backend<T>(options)->accelerate(state, approximate);
    Options serial = options;
    serial.backend = "serial";
    make_backend<T>(serial)->accelerate(state, exact);
    const auto [rms, max_error] = acceleration_errors(approximate, exact);
    std::cout << std::setprecision(17) << "{\"theta\":" << options.theta
              << ",\"force_relative_rms\":" << rms << ",\"force_max_scaled\":" << max_error;
    std::cout << "}\n";
    return 0;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size()/2;
    return values.size()%2 ? values[middle] : (values[middle-1] + values[middle])/2;
}

template<class T> int headless(const Command& c) {
    std::vector<double> times;
    Diagnostics initial, last;
    bool root = false;
    for (std::size_t r = 0; r < c.warmups + c.repeats; ++r) {
        Simulation<T> sim(c.options);
        root = sim.backend().root();
        const bool measure = r >= c.warmups;
        const bool first = r == c.warmups;
        const bool final = r + 1 == c.warmups + c.repeats;
        if (first) {
            const auto state = sim.snapshot();
            if (root) initial = diagnose(state, c.options, c.energy_samples);
        }
        sim.prepare();
        sim.backend().synchronize();
        const auto start = Clock::now();
        for (std::size_t i = 0; i < c.steps; ++i) sim.step();
        const double seconds = sim.backend().max_seconds(
            std::chrono::duration<double>(Clock::now() - start).count());
        if (measure) times.push_back(1000 * seconds / c.steps);
        if (final) {
            const auto state = sim.snapshot();
            if (root) last = diagnose(state, c.options, c.energy_samples);
        }
    }
    if (root) {
        const double drift = relative_drift(initial, last);
        if (!std::isfinite(drift) || !std::isfinite(last.momentum.norm2()))
            throw std::runtime_error("diagnostics overflowed; reduce dt or gravity");
        std::cout << std::setprecision(17)
                  << "{\"backend\":\"" << c.options.backend << "\",\"n\":" << c.options.n
                  << ",\"scenario\":\"" << c.options.scenario << "\",\"precision\":\"" << c.options.precision
                  << "\",\"steps\":" << c.steps << ",\"median_ms\":" << median(times)
                  << ",\"energy_initial\":" << initial.energy() << ",\"energy_final\":" << last.energy()
                  << ",\"energy_drift\":" << drift << ",\"momentum_change\":"
                  << std::sqrt((last.momentum - initial.momentum).norm2()) << ",\"samples_ms\":[";
        for (std::size_t i = 0; i < times.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << times[i];
        }
        std::cout << "]}\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto c = parse(argc, argv);
        if (c.help) {
            std::cout << "nbody --list | --backend NAME --n N --steps K --scenario plummer|cube|collision|disk\n"
                      << "      --precision double|float --dt D --eps E --gravity G --theta T --seed S\n"
                      << "      --threads P --block B --repeats R --warmups W --energy-samples K\n"
                      << "      --mpi-probe    (print communicator size from rank 0)\n"
                      << "      --force-check  (initial acceleration error against serial)\n"
                      << "      --stream [--interactive]  (steps=0 streams until stopped)\n";
            return 0;
        }
        if (c.list) {
            std::cout << '[';
            bool first = true;
            for (const auto& item : availability()) {
                if (!first) std::cout << ',';
                first = false;
                std::cout << "{\"name\":\"" << item.name << "\",\"available\":"
                          << (item.available ? "true" : "false")
                          << ",\"reason\":" << std::quoted(item.reason) << '}';
            }
            std::cout << "]\n";
            return 0;
        }
        if (c.mpi_probe) {
            MpiSession mpi(true, argc, argv);
#ifdef NBODY_MPI
            int rank = 0, ranks = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &ranks);
            if (rank == 0) std::cout << ranks << '\n';
#endif
            return 0;
        }
        if (c.force_check)
            return c.options.precision == "float" ? force_check<float>(c.options) : force_check<double>(c.options);
        MpiSession mpi(c.options.backend.rfind("mpi-", 0) == 0, argc, argv);
        try {
            if (c.options.precision == "float") return c.stream ? stream<float>(c) : headless<float>(c);
            return c.stream ? stream<double>(c) : headless<double>(c);
        } catch (const std::exception& error) {
            std::cerr << "nbody: " << error.what() << '\n';
            mpi.abort();
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "nbody: " << error.what() << '\n';
        return 1;
    }
}
