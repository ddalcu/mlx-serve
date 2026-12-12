#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// One 16x16 times 16x32 multiply-accumulate on the tensor matmul primitive; every thread holds 8 values of each
// 16x16 fragment.
inline void msv_acemusic_tensor_mma(thread float* c0, thread float* c1, const thread half* a, const thread half* b0, const thread half* b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ta[i] = a[i];
        tb[i] = b0[i]; tb[8 + i] = b1[i];
        tc[i] = c0[i]; tc[8 + i] = c1[i];
    }
    op.run(ta, tb, tc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}
