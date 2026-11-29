// EXPERTS_I8, after norm.metal (a prompt's rows: ROW 1, one stream, no router threads): X's values as norm.metal
// stores them, for i8_rows.metal.
static_assert(ROW && J == 1 && E == 0, "the int8 copy is of a prompt row's X");
float q8v[D / TG];
for (uint q = 0; q < D / TG; q++) q8v[q] = float(T(mine[0][q] * ss[0] * float(NW0[t + q * TG])));
