const uint t = thread_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
const T gl = GL[row];
const auto y = T(1) / (T(1) + metal::precise::exp(metal::abs(gl)));
const T g = T((gl < T(0)) ? y : (T(1) - y));
const size_t base = size_t(row) * uint(D);
const device T* es_row = ES + base;
const device T* dn_row = DN + base;
device T* out_row = OUT + base;

if ((D & 7) == 0) {
  for (uint col = t * 8u; col < uint(D); col += 256u * 8u) {
    const vec<T, 4> e0 = *((const device vec<T, 4>*)(es_row + col));
    const vec<T, 4> d0 = *((const device vec<T, 4>*)(dn_row + col));
    const vec<T, 4> e1 = *((const device vec<T, 4>*)(es_row + col + 4u));
    const vec<T, 4> d1 = *((const device vec<T, 4>*)(dn_row + col + 4u));
    const vec<T, 4> p0 = g * d0;
    const vec<T, 4> p1 = g * d1;
    *((device vec<T, 4>*)(out_row + col)) = e0 + p0;
    *((device vec<T, 4>*)(out_row + col + 4u)) = e1 + p1;
  }
} else {
  for (uint col = t; col < uint(D); col += 256u) {
    const T p = g * dn_row[col];
    out_row[col] = es_row[col] + p;
  }
}
