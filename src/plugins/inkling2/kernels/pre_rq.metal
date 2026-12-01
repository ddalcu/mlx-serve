// PF_INT8 >= 1, after pre.metal (a prompt's first pass: MSG 0, ONE_TG): the row's J inputs as pre.metal stores them
// in X, staged for rq_rows.metal.
static_assert(ONE_TG && !MSG, "the int8 copy is of a prompt row's X");
threadgroup T rq_x[J * D];
for (uint i = t, k = 0; i < D; i += TG, k++) for (uint j = 0; j < J; j++) {
    const uint c = min(j, QC - 1);
    const float nw = float(j == 0 ? NW0[i] : (j == 1 ? NW1[i] : NW2[i]));
    rq_x[j * D + i] = T(mine[k * R2 + c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
}
