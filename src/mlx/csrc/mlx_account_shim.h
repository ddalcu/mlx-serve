/* Per-owner accounts over MLX's allocator (patches/macos/mlx-allocator-accounts.patch): every buffer the backend
 * allocator hands out is tagged with the calling thread's account and counted there until it is freed, on any thread.
 * Two figures per buffer: sized, the bytes a fresh allocation of the request takes, and slack, the extra length of a
 * reused pool buffer. The sum of sized + slack over all accounts is the backend's active memory. The recorder counts;
 * it decides nothing. It records only once mlx_account_enable has turned it on. */
#ifndef MLX_SERVE_MLX_ACCOUNT_SHIM_H
#define MLX_SERVE_MLX_ACCOUNT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#include "mlx/c/array.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MLX_ACCOUNT_MAX 4096u
#define MLX_ACCOUNT_UNSCOPED 0u
#define MLX_ACCOUNT_PROCESS 1u

typedef struct {
  uint64_t sized, slack, peak, buffers;
} mlx_account_stat;

/* Turns recording on for the life of the process, before the first buffer: 0, or -1 when MLX already holds active
 * memory (recording stays off). */
int mlx_account_enable(void);
int mlx_account_enabled(void);
/* Sets the calling thread's account; returns the previous. An id at or above MLX_ACCOUNT_MAX changes nothing and
 * returns MLX_ACCOUNT_MAX. */
uint32_t mlx_account_scope_set(uint32_t id);
uint32_t mlx_account_scope_get(void);
/* Moves the unique buffers behind the arrays (evaluated ones only; walk as get_array_buffer_size walks: an array's
 * data buffer, and its siblings/inputs are NOT walked) to account `to`. Buffers not in the table (no-copy aliases from
 * mlx_alloc_shim, unevaluated arrays) are skipped. *moved = the moved buffers' sized+slack (may be NULL). 0 or -1. */
int mlx_account_move_arrays(const mlx_array *arrs, size_t n, uint32_t to, uint64_t *moved);
/* Moves every buffer still tagged `id` to `heir` and zeroes id's slot (peak too); returns the moved sized+slack. */
uint64_t mlx_account_close(uint32_t id, uint32_t heir);
/* Copies slots [0, n) into out; returns MLX_ACCOUNT_MAX. */
size_t mlx_account_snapshot(mlx_account_stat *out, size_t n);
void mlx_account_reset_peak(uint32_t id);
/* The account a buffer behind an evaluated array is tagged with; -1 if none (not evaluated, or not in the table). */
int mlx_account_owner(const mlx_array a, uint32_t *out);
/* Σ sized+slack over all slots, and the backend's active memory less the wide reserve's idle bytes, read under the
   allocator's lock together. */
void mlx_account_totals(uint64_t *accounts, uint64_t *active);
/* The backend's fresh-allocation size for `bytes` (the sized rule): what mlxAllocBytes must agree with. */
uint64_t mlx_account_sized_bytes(uint64_t bytes);

/* Added beside the fixed API. */
/* One account's slot (an id at or above MLX_ACCOUNT_MAX reads zeroes). */
mlx_account_stat mlx_account_stat_of(uint32_t id);
/* Frees of buffers the table did not hold: zero unless an allocator path is not hooked. */
uint64_t mlx_account_misses(void);

#ifdef __cplusplus
}
#endif

#endif
