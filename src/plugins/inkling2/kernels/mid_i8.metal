// EXPERTS_I8, after mid.metal (a prompt's rows, MSG 0, ONE_TG): X's values as mid.metal stores them, for i8_rows.metal.
static_assert(ONE_TG && !MSG, "the int8 copy is of a prompt row's X");
float q8v[D / TG];
for (uint i = t, k = 0; i < D; i += TG, k++) q8v[k] = float(XT(mine[k] * metal::precise::rsqrt(ss + PR[1]) * float(PN[i])));
