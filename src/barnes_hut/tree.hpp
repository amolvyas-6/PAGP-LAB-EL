#pragma once

#include "core/model.hpp"
#ifdef NBODY_OPENMP
#include "openmp/direct.hpp"
#endif

#include <algorithm>
#include <array>
#include <limits>

namespace nbody {

template<class T> class Octree {
public:
    explicit Octree(const State<T>& bodies) : bodies_(bodies) {
        nodes_.push_back(bounds());
        for (std::size_t i = 0; i < bodies.size(); ++i) insert(0, i, 0);
        summarize(0);
    }

    Vec3<T> acceleration(std::size_t target, T gravity, T eps2, double theta) const {
        Vec3<T> sum;
        visit(0, target, true, gravity, eps2, theta, sum);
        return sum;
    }

private:
    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    static constexpr int max_depth = 48;

    struct Node {
        Vec3<double> origin;
        double width;
        std::size_t first = none;
        std::size_t children = none;
        std::size_t bucket = none;
        Vec3<double> center{};
        double mass = 0;
    };

    Vec3<double> point(std::size_t id) const {
        const auto p = bodies_.position.at(id);
        return {p.x, p.y, p.z};
    }

    Node bounds() const {
        Vec3<double> low = point(0), high = low;
        for (std::size_t i = 1; i < bodies_.size(); ++i) {
            const auto p = point(i);
            low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
            high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
        }
        const auto extent = high - low;
        return {low, std::max({extent.x, extent.y, extent.z, 1e-12})};
    }

    int octant(const Node& node, std::size_t body) const {
        constexpr int order[8] = {0, 1, 4, 5, 3, 2, 7, 6};
        const auto p = point(body);
        const double h = node.width / 2;
        const int bits = (p.x > node.origin.x+h) + 2*(p.y > node.origin.y+h) +
                         4*(p.z > node.origin.z+h);
        return order[bits];
    }

    void split(std::size_t index) {
        constexpr std::array<int,8> bits = {0, 1, 5, 4, 2, 3, 7, 6};
        const auto origin = nodes_[index].origin;
        const double h = nodes_[index].width / 2;
        nodes_[index].children = nodes_.size();
        for (const auto mask : bits) {
            nodes_.push_back({{origin.x + (mask & 1 ? h : 0), origin.y + (mask & 2 ? h : 0),
                               origin.z + (mask & 4 ? h : 0)}, h});
        }
    }

    void insert(std::size_t index, std::size_t body, int depth) {
        const auto first = nodes_[index].first;
        if (first == none) {
            nodes_[index].first = body;
            return;
        }
        if (depth == max_depth) {
            if (nodes_[index].bucket == none) {
                nodes_[index].bucket = buckets_.size();
                buckets_.push_back({first});
            }
            buckets_[nodes_[index].bucket].push_back(body);
            return;
        }
        if (nodes_[index].children == none) {
            split(index);
            const auto& node = nodes_[index];
            nodes_[node.children + octant(node, first)].first = first;
        }
        const auto& node = nodes_[index];
        insert(node.children + octant(node, body), body, depth + 1);
    }

    void summarize(std::size_t index) {
        auto& node = nodes_[index];
        if (node.first == none) return;
        Vec3<double> weighted;
        if (node.children != none) {
            for (std::size_t k = node.children; k < node.children + 8; ++k) {
                summarize(k);
                const auto& child = nodes_[k];
                if (child.first == none) continue;
                node.mass += child.mass;
                weighted += child.center * child.mass;
            }
        } else if (node.bucket != none) {
            for (auto id : buckets_[node.bucket]) {
                node.mass += bodies_.mass[id];
                weighted += point(id) * bodies_.mass[id];
            }
        } else {
            node.mass = bodies_.mass[node.first];
            node.center = point(node.first);
            return;
        }
        if (node.mass > 0) node.center = weighted * (1 / node.mass);
    }

    void visit(std::size_t index, std::size_t target, bool contains_target, T gravity,
               T eps2, double theta, Vec3<T>& sum) const {
        const auto& node = nodes_[index];
        if (node.first == none) return;
        const auto target_position = bodies_.position.at(target);
        if (node.children == none) {
            if (node.bucket != none) {
                for (auto id : buckets_[node.bucket]) {
                    if (id != target) sum += pair_acceleration(target_position, bodies_.position.at(id),
                                                               gravity * bodies_.mass[id], eps2);
                }
            } else if (node.first != target) {
                sum += pair_acceleration(target_position, bodies_.position.at(node.first),
                                         gravity * bodies_.mass[node.first], eps2);
            }
            return;
        }
        const auto source = node.center;
        const double d2 = (source - point(target)).norm2();
        if (!contains_target && d2 > 0 && node.width / std::sqrt(d2) < theta) {
            sum += pair_acceleration(target_position, Vec3<T>{T(source.x), T(source.y), T(source.z)},
                                     gravity * T(node.mass), eps2);
            return;
        }
        const int target_octant = contains_target ? octant(node, target) : -1;
        for (int k = 0; k < 8; ++k) {
            visit(node.children + k, target, k == target_octant, gravity, eps2, theta, sum);
        }
    }

    const State<T>& bodies_;
    std::vector<Node> nodes_;
    std::vector<std::vector<std::size_t>> buckets_;
};

template<class T> class BarnesHut final : public Backend<T> {
public:
    explicit BarnesHut(const Options& options) : options_(options) {}

    void accelerate(const State<T>& state, Axes<T>& result) override {
        const Octree<T> tree(state);
        const auto n = static_cast<std::ptrdiff_t>(state.size());
        const T g = static_cast<T>(options_.gravity);
        const T eps2 = static_cast<T>(options_.epsilon * options_.epsilon);
#ifdef NBODY_OPENMP
        const bool parallel = options_.backend == "barnes-hut-omp";
        if (parallel) {
            const int threads = thread_count(options_);
            #pragma omp parallel for schedule(guided, 8) num_threads(threads)
            for (std::ptrdiff_t i = 0; i < n; ++i) result.set(i, tree.acceleration(i, g, eps2, options_.theta));
            return;
        }
#endif
        for (std::ptrdiff_t i = 0; i < n; ++i) result.set(i, tree.acceleration(i, g, eps2, options_.theta));
    }

private:
    Options options_;
};

} // namespace nbody
