#pragma once

#include "core/model.hpp"

namespace nbody {

std::string cuda_unavailable_reason();
template<class T> std::unique_ptr<Backend<T>> make_cuda(const Options& options);

} // namespace nbody
