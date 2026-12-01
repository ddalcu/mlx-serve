// PF_INT8 >= 1, after norm.metal (a prompt's rows: ROW 1, no router threads): the row's J streams as norm.metal stores
// them in X, staged for rq_rows.metal.
static_assert(ROW && E == 0, "the int8 copy is of a prompt row's X");
threadgroup T rq_x[J * D];
for (uint q = 0; q < D / TG; q++) for (uint j = 0; j < J; j++) {
    const uint c = t + q * TG;
    const float nw = float(j == 0 ? NW0[c] : (j == 1 ? NW1[c] : NW2[c]));
    rq_x[j * D + c] = T(mine[j][q] * ss[j] * nw);
}
