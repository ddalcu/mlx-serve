constexpr uint TGN   = (uint)TGS;
constexpr uint SIMDW = 32u;
constexpr uint NSIMD = TGN / SIMDW;
constexpr uint BINS  = (DIGITS == 8) ? 256u : 2048u;
constexpr uint NLEV  = (DIGITS == 8) ? 4u : 3u;
constexpr uint KTOP  = (uint)K;
constexpr int  SENTINEL = 2147483647;
// Early threadgroup compaction activates via template arg COMPACT=1 on long-context
// 11-bit prefill sheets (nb >= 40960, >=160K context) where scores spill L2 into DRAM:
// a single 11-bit radix pass narrows surviving >=threshold candidates to <=2048,
// replacing the remaining DRAM passes and final emit walk with one barrier-free scan
// plus in-threadgroup radix finish and bitonic index restore. Shorter contexts and
// decode widths pass COMPACT=0 so their 8.3 / 1.3 KiB threadgroup footprint (2 TGs/core)
// is untouched.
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
