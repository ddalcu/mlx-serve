// The C API over MLX's account table (patches/mlx-allocator-accounts.patch). The patch exports the table as C
// functions over plain C types (mlx_core_account_*, declared in the staged mlx/allocator.h), so nothing here crosses
// the C++ ABI: the shim runs against an MLX built by another compiler and C++ library (Apple clang on macOS, g++ and
// libstdc++ on Linux, MSVC on Windows). A staged MLX without the patch fails this file's compile by name. An
// mlx_array's ctx is the mlx::core::array it holds (mlx-c's private/array.h, mlx_array_get_), which is what the
// patch's array calls take. Re-verify both on every MLX or mlx-c bump.
#include "mlx_account_shim.h"

#include <cstring>
#include <vector>

#include "mlx/allocator.h"

static_assert(sizeof(mlx_account_stat) == sizeof(mlx_core_account_stat), "the stat layouts differ");
static_assert(sizeof(mlx_array) == sizeof(void *), "an mlx_array is one ctx pointer");
static_assert(MLX_ACCOUNT_MAX == mlx::core::allocator::MAX_ACCOUNTS, "the slot counts differ");

extern "C" {

uint32_t mlx_account_scope_set(uint32_t id) {
  return mlx_core_account_scope_set(id);
}

uint32_t mlx_account_scope_get(void) {
  return mlx_core_account_scope_get();
}

int mlx_account_move_arrays(const mlx_array *arrs, size_t n, uint32_t to, uint64_t *moved) {
  if (moved) *moved = 0;
  if (to >= MLX_ACCOUNT_MAX) return -1;
  if (n == 0) return 0;
  if (arrs == nullptr) return -1;
  // Up to 64 arrays on the stack: a slot's sweep walks a few dozen.
  const void *small[64];
  std::vector<const void *> big;
  const void **ctx = small;
  if (n > 64) {
    try {
      big.resize(n);
    } catch (...) {
      return -1;
    }
    ctx = big.data();
  }
  for (size_t i = 0; i < n; i++) ctx[i] = arrs[i].ctx;
  return mlx_core_account_move_arrays(ctx, n, to, moved);
}

uint64_t mlx_account_close(uint32_t id, uint32_t heir) {
  return mlx_core_account_close(id, heir);
}

size_t mlx_account_snapshot(mlx_account_stat *out, size_t n) {
  if (out == nullptr) return MLX_ACCOUNT_MAX;
  return mlx_core_account_snapshot(reinterpret_cast<mlx_core_account_stat *>(out), n);
}

void mlx_account_reset_peak(uint32_t id) {
  mlx_core_account_reset_peak(id);
}

int mlx_account_owner(const mlx_array a, uint32_t *out) {
  if (out == nullptr || a.ctx == nullptr) return -1;
  return mlx_core_account_array_owner(a.ctx, out);
}

void mlx_account_totals(uint64_t *accounts, uint64_t *active) {
  uint64_t sum = 0, act = 0;
  mlx_core_account_totals(&sum, &act);
  if (accounts) *accounts = sum;
  if (active) *active = act;
}

uint64_t mlx_account_sized_bytes(uint64_t bytes) {
  return mlx_core_account_sized_bytes(bytes);
}

mlx_account_stat mlx_account_stat_of(uint32_t id) {
  mlx_account_stat s;
  std::memset(&s, 0, sizeof(s));
  if (id >= MLX_ACCOUNT_MAX) return s;
  // A snapshot of [0, id] reads the slot under the table's lock; 4096 slots are 128 KiB, so copy only up to id.
  std::vector<mlx_core_account_stat> slots;
  try {
    slots.resize(static_cast<size_t>(id) + 1);
  } catch (...) {
    return s;
  }
  mlx_core_account_snapshot(slots.data(), slots.size());
  std::memcpy(&s, &slots[id], sizeof(s));
  return s;
}

uint64_t mlx_account_misses(void) {
  return mlx_core_account_misses();
}

void mlx_account_counts(uint64_t *allocs, uint64_t *frees) {
  mlx_core_account_counts(allocs, frees);
}

int mlx_account_off(void) {
  return mlx_core_account_off();
}

}  // extern "C"
