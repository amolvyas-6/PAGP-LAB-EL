// Tiled source reuse follows GPU Gems 3, chapter 31 (Nyland, Harris and Prins).
#include <cuda_runtime.h>

#include "cuda/direct.hpp"

#include <stdexcept>
#include <type_traits>

namespace nbody {
namespace {

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class Entry> class DeviceArray {
public:
    explicit DeviceArray(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&data_), n*sizeof(Entry))); }
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    Entry* get() const { return data_; }

private:
    Entry* data_{};
};

template<class T> using Packed = std::conditional_t<std::is_same_v<T, float>, float4, double4>;

__device__ float inverse_root(float value) { return rsqrtf(value); }
__device__ double inverse_root(double value) { return 1.0 / sqrt(value); }

template<class T>
__device__ void add_pair(Packed<T>& sum, const Packed<T>& target, const Packed<T>& source, T eps2) {
    const T dx = source.x - target.x;
    const T dy = source.y - target.y;
    const T dz = source.z - target.z;
    const T r2 = dx*dx + dy*dy + dz*dz + eps2;
    if (r2 == T(0)) return;
    const T inv = inverse_root(r2);
    const T scale = source.w * inv * inv * inv;
    sum.x += dx * scale;
    sum.y += dy * scale;
    sum.z += dz * scale;
}

template<class T>
__global__ void tiled(const Packed<T>* sources, Packed<T>* result, int n, T eps2) {
    extern __shared__ __align__(32) unsigned char shared[];
    auto* tile = reinterpret_cast<Packed<T>*>(shared);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = i < n;
    const auto target = active ? sources[i] : Packed<T>{};
    Packed<T> sum{};
    const int width = blockDim.x;
    for (int base = 0; base < n; base += width) {
        const int j = base + threadIdx.x;
        if (j < n) tile[threadIdx.x] = sources[j];
        __syncthreads();
        if (active) {
            const int valid = min(width, n - base);
            for (int k = 0; k < valid; ++k) {
                if (base+k != i) add_pair<T>(sum, target, tile[k], eps2);
            }
        }
        __syncthreads();
    }
    if (active) result[i] = sum;
}

int supported_block(int block, std::size_t entry_size) {
    int device;
    cudaDeviceProp properties{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&properties, device));
    if (block > properties.maxThreadsPerBlock || block * entry_size > properties.sharedMemPerBlock)
        throw std::invalid_argument("CUDA block size exceeds the active device limit");
    return block;
}

template<class T> class Cuda final : public Backend<T> {
public:
    explicit Cuda(const Options& options)
        : n_(static_cast<int>(options.n)),
          block_(supported_block(options.block, sizeof(Packed<T>))),
          gravity_(static_cast<T>(options.gravity)), eps2_(static_cast<T>(options.epsilon * options.epsilon)),
          host_(n_), device_input_(n_), device_output_(n_) {}

    void accelerate(const State<T>& state, Axes<T>& result) override {
        for (int i = 0; i < n_; ++i) {
            const auto p = state.position.at(i);
            host_[i] = {p.x, p.y, p.z, gravity_ * state.mass[i]};
        }
        const auto bytes = host_.size() * sizeof(host_.front());
        check(cudaMemcpy(device_input_.get(), host_.data(), bytes, cudaMemcpyHostToDevice));
        const int grid = (n_ + block_ - 1) / block_;
        tiled<T><<<grid, block_, block_ * sizeof(Packed<T>)>>>(device_input_.get(), device_output_.get(), n_, eps2_);
        check(cudaGetLastError());
        check(cudaMemcpy(host_.data(), device_output_.get(), bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n_; ++i) result.set(i, {host_[i].x, host_[i].y, host_[i].z});
    }

private:
    int n_, block_;
    T gravity_, eps2_;
    std::vector<Packed<T>> host_;
    DeviceArray<Packed<T>> device_input_, device_output_;
};

} // namespace

std::string cuda_unavailable_reason() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) return std::string("CUDA runtime: ") + cudaGetErrorString(status);
    return count == 0 ? "No CUDA device detected" : "";
}

template<class T> std::unique_ptr<Backend<T>> make_cuda(const Options& options) {
    const auto reason = cuda_unavailable_reason();
    if (!reason.empty()) throw std::runtime_error(reason);
    return std::make_unique<Cuda<T>>(options);
}

template std::unique_ptr<Backend<float>> make_cuda(const Options&);
template std::unique_ptr<Backend<double>> make_cuda(const Options&);

} // namespace nbody
