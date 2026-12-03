static inline half2 exl3_raw_pair(uint2 cw) { return as_type<half2>(ushort2(cw)); }
#undef exl3_pairh
#undef exl3_mma_pairh
#define exl3_pairh exl3_raw_pair
#define exl3_mma_pairh exl3_raw_pair
