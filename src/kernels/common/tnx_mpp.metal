// TurboNAX's one header for Apple's tensor ops (MetalPerformancePrimitives' matmul2d), and the one rule for reading the
// elements of a matmul2d op's cooperative destination. Every TurboNAX kernel on the tensor ops takes this header.
//
// MPP spreads a destination over the threads of the op's execution scope. Which elements a thread holds, and which of
// them are outputs, is MPP's choice: the OS's MPP library makes it from the descriptor, the operand and destination
// types and the thread count (MPPTensorOpsMatMul2dImpl.h: get_capacity, is_valid_element and
// get_multidimensional_index are external functions of those inputs). MPPTensorOpsMatMul2d.h: "not all threads and even
// all elements within a thread need be valid. Use the valid element check". An unused element's index is not an
// output's coordinate. For example, 32-simdgroup int8 ops of MR x 128 leave elements unused at MR 64, 128, 192, 320 and
// 448, and none at 256, 384 or 512 (mlx-serve race 1968). So a test that passes proves a layout only at its own shape,
// on its own OS.
//
// The rule, for every kernel that reads an element of a destination as an output or turns it into a coordinate:
//   1. An element becomes a (row, column) only through TNX_FOR_HELD or TNX_FOR_HELD_IN. Nothing else calls
//      get_multidimensional_index.
//   2. A loop over a thread's elements stops at get_capacity() (TNX_FOR_HELD, TNX_FOR_HELD_V) or, where the kernel keeps
//      per-element arrays of a fixed size CAP, at CAP with the bits of tnx_held_mask<CAP> (TNX_FOR_HELD_IN,
//      TNX_FOR_HELD_IN_V). CAP is only an upper bound. When get_capacity() is past CAP, tnx_held_mask sets `over`, and
//      the kernel writes NaN (TNX_NAN) to its outputs. It never drops elements without a sign.
//   3. An unused element is skipped. It never gets a sentinel index.
//   4. cooperative_tensor::store() writes only the used elements, so a full tile stored with it needs no check.
// src/mpp_layout.zig checks every launched (descriptor, simdgroups, types) against the MPP map of the OS it runs on:
// the used elements are exactly the M x N outputs, the capacity fits each kernel's CAP, and each hand-coded layout is
// MPP's map.
//
// mlx-serve core's msv_held and msv_held_mask (src/kernels/qmm/w8a8_src.metal) are this header's tnx_held and
// tnx_held_mask.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// tnx_held: whether element i of this thread's cooperative destination `c` is one of the op's outputs.
template <typename C>
inline bool tnx_held(thread C& c, short i) {
  return i < short(c.get_capacity()) && c.is_valid_element(i);
}

// tnx_held_mask: tnx_held of elements 0 .. CAP - 1 as bits, asked once a run (bit i set: element i is an output), for a
// kernel whose per-element arrays hold CAP elements. Elements at or past get_capacity() have no bit, so a loop over the
// bits stops at the capacity. `over`: the capacity is past CAP, a layout the CAP-sized arrays cannot hold. The kernel
// then writes NaN to its outputs.
template <int CAP, typename C>
inline ulong tnx_held_mask(thread C& c, thread bool& over) {
  static_assert(CAP <= 64, "one bit an element");
  over = over || short(c.get_capacity()) > CAP;
  ulong m = 0;
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
  return m;
}

// Whether bit i of a tnx_held_mask is set.
#define TNX_HELD_BIT(hm, i) ((((hm) >> (i)) & 1ul) != 0ul)

// The poison of rule 2 (a quiet NaN).
#define TNX_NAN as_type<float>(0x7fc00000u)

// TNX_FOR_HELD(c, i, row, col) body: the body runs once for each used element i (ushort) of destination `c`, up to
// get_capacity(), with `row` and `col` (int) its coordinates in the op's tile (get_multidimensional_index: [0] the
// column, [1] the row). In the body, `continue` and `break` both go on to the next element.
#define TNX_FOR_HELD(c, i, row, col)                                                       \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)              \
    if ((c).is_valid_element(i))                                                           \
      for (bool i##_go = true; i##_go; i##_go = false)                                     \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_V(c, i) body: each used element i of `c` up to get_capacity(), for a body that reads or writes only its
// value.
#define TNX_FOR_HELD_V(c, i)                                                  \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i) \
    if ((c).is_valid_element(i))

// TNX_FOR_HELD_IN(hm, CAP, c, i, row, col) body: TNX_FOR_HELD over elements 0 .. CAP - 1 (short i, a constant bound
// the compiler can unroll: put `#pragma clang loop unroll(full)` before it), each with its bit of hm =
// tnx_held_mask<CAP>(c', over), where c' is a destination of the same op and types as `c`, or one that src/mpp_layout.zig
// shows has the same map.
#define TNX_FOR_HELD_IN(hm, CAP, c, i, row, col)                                            \
  for (short i = 0; i < short(CAP); ++i)                                                    \
    if (TNX_HELD_BIT(hm, i))                                                                \
      for (bool i##_go = true; i##_go; i##_go = false)                                      \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_IN_V(hm, CAP, i) body: elements 0 .. CAP - 1 with their bit of hm set, for a value-only body.
#define TNX_FOR_HELD_IN_V(hm, CAP, i) \
  for (short i = 0; i < short(CAP); ++i) \
    if (TNX_HELD_BIT(hm, i))
