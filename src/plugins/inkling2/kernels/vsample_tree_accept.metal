// Inkling 2: fused greedy PMASS-reduction + tree walk (2-launch greedy path: vsample_tree_mass -> vsample_tree_accept).
// grid (B, 1, 1), threadgroup (1, 1, 1).
// PMASS [B * W, SHARDS, 5] f32 = { max, sum, adm, as_type<float>(argmax), floor }.
// RESULT [B, 2 + 2 * W] i32: { accepted, next_token, path_rows[0..W-1], emitted_tokens[0..W-1] }.
const uint b = threadgroup_position_in_grid.x;
const uint B = ACCEPT_CAP_shape[0];
if (b >= B) return;

const uint n_stops = N_STOPS[0];
auto is_stop = [&](int tok) -> bool {
    for (uint i = 0u; i < n_stops; ++i) if (STOPS[i] == tok) return true;
    return false;
};

const uint cap = min(ACCEPT_CAP[b], uint(W - 1));
const size_t base = size_t(b) * uint(W);
const size_t out = size_t(b) * uint(2 + 2 * W);

int sel[W];
for (uint r = 0u; r < uint(W); ++r) {
    float gmx = -INFINITY;
    int gid = 0;
    const size_t row_base = (base + r) * uint(SHARDS) * 5u;
    for (uint s = 0u; s < uint(SHARDS); ++s) {
        const float sm = PMASS[row_base + s * 5u + 0u];
        const int si = as_type<int>(PMASS[row_base + s * 5u + 3u]);
        if (sm > gmx || (sm == gmx && si < gid)) { gmx = sm; gid = si; }
    }
    sel[r] = gid;
}

int path[W];
int emitted[W];
for (uint i = 0u; i < uint(W); ++i) { path[i] = 0; emitted[i] = 0; }

uint cur = 0u;
uint accepted = 0u;
path[0] = 0;
emitted[0] = TOKENS[base + 0u];
int next_tok = sel[0];

while (true) {
    const int tok = sel[cur];
    next_tok = tok;
    if (accepted >= cap || is_stop(tok)) break;
    uint matched = 0u;
    for (uint child = cur + 1u; child < uint(W); ++child) {
        if (PARENT[base + child] == int(cur) && TOKENS[base + child] == tok) {
            matched = child;
            break;
        }
    }
    if (matched == 0u) break;
    ++accepted;
    path[accepted] = int(matched);
    emitted[accepted] = tok;
    cur = matched;
}

RESULT[out + 0u] = int(accepted);
RESULT[out + 1u] = next_tok;
for (uint i = 0u; i < uint(W); ++i) {
    RESULT[out + 2u + i] = path[i];
    RESULT[out + 2u + uint(W) + i] = emitted[i];
}
