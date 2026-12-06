constexpr uint TGN   = (uint)TGS;
constexpr uint SIMDW = 32u;
constexpr uint NSIMD = TGN / SIMDW;
constexpr uint BINS  = (DIGITS == 8) ? 256u : 2048u;
constexpr uint NLEV  = (DIGITS == 8) ? 4u : 3u;
constexpr uint KTOP  = (uint)K;
constexpr int  SENTINEL = 2147483647;
// An L2-spilling prefill sheet is cheaper in two DRAM passes than four; gated by
// QSA_SELECT_COMPACT_MIN_NB via COMPACT so shorter sheets keep the smaller footprint.
constexpr uint CAND_CAP = (COMPACT != 0) ? 2048u : 0u;
static_assert(NSIMD <= SIMDW);

union QsaSelectScratch {
  metal::atomic_uint hist[BINS];
  struct {
    uint ord[(CAND_CAP > 0u) ? CAND_CAP : 1u];
    int  idx[(CAND_CAP > 0u) ? CAND_CAP : 1u];
  } cand;
};

threadgroup QsaSelectScratch scratch;
threadgroup metal::atomic_uint tg_hist[(CAND_CAP > 0u) ? 256u : 1u];
threadgroup uint sgs[2u * NSIMD];
threadgroup uint sh[4];

const uint row  = threadgroup_position_in_grid.y;
const uint tid  = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
