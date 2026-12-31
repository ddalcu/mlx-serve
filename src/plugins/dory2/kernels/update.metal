// Each intermediate rounds to BF16, including both residual additions.
const uint i = thread_position_in_grid.x;
const uint j = thread_position_in_grid.y*3072+i;
const bfloat base = state[j];
const bfloat beta = sigtab[as_type<ushort>(logits[j])] * alpha[i];
// Named temporaries prevent Metal from contracting either multiply-add.
const bfloat delta = candidate[j] - base;
const bfloat change = beta * delta;
const bfloat next = base + change;
const bfloat distance = next - base;
const bfloat shift = exit_gate[i] * distance;
updated[j] = base + shift;
