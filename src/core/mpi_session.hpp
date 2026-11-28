#pragma once

#include <stdexcept>
#include <string>

#ifdef NBODY_MPI
#include <mpi.h>
#endif

namespace nbody {

class MpiSession {
public:
    MpiSession(bool enabled, int& argc, char**& argv) : enabled_(enabled) {
#ifdef NBODY_MPI
        if (enabled_ && MPI_Init(&argc, &argv) != MPI_SUCCESS) throw std::runtime_error("MPI_Init failed");
#else
        (void) argc;
        (void) argv;
        if (enabled_) throw std::runtime_error("MPI was unavailable at build time");
#endif
    }
    ~MpiSession() {
#ifdef NBODY_MPI
        if (enabled_) MPI_Finalize();
#endif
    }
    MpiSession(const MpiSession&) = delete;
    MpiSession& operator=(const MpiSession&) = delete;
    void abort() const {
#ifdef NBODY_MPI
        if (enabled_) MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }

private:
    bool enabled_;
};

} // namespace nbody
