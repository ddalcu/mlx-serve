// `dsv41_row_qmv` alone, for an executable with no server to bind it to: a plugin's own test build (the kit's
// `rowQmvSource`). The server compiles it inside mlx_alloc_shim.cpp, whose error slot `dsv41_alloc_last_error` reads.
#include <stdexcept>
#include <string>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/c/private/array.h"

namespace mx = mlx::core;

namespace {
thread_local std::string g_error;
}  // namespace

#include "dsv41_row_qmv.inc"
