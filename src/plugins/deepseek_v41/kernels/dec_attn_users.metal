// dec_attn's first line for a batch of states (decode/attn.zig cuts it in): a query row has its own position, and its
// state's window ring, compressed rows and picks. meta is 8 ints a row: {position, compressed rows, window, ring cap,
// state, the row's index in its state's block, 0, 0}. A launch holds up to 8 states.
const int row_ = int(threadgroup_position_in_grid.y);
const int p0 = meta[8 * row_] - row_, nc = meta[8 * row_ + 1], window = meta[8 * row_ + 2], cap = meta[8 * row_ + 3];
const int user_ = meta[8 * row_ + 4], urow_ = meta[8 * row_ + 5];
const device T* ring = user_ == 0 ? ring0 : user_ == 1 ? ring1 : user_ == 2 ? ring2 : user_ == 3 ? ring3
                     : user_ == 4 ? ring4 : user_ == 5 ? ring5 : user_ == 6 ? ring6 : ring7;
const device T* comp = user_ == 0 ? comp0 : user_ == 1 ? comp1 : user_ == 2 ? comp2 : user_ == 3 ? comp3
                     : user_ == 4 ? comp4 : user_ == 5 ? comp5 : user_ == 6 ? comp6 : comp7;
const device int* topk = user_ == 0 ? topk0 : user_ == 1 ? topk1 : user_ == 2 ? topk2 : user_ == 3 ? topk3
                       : user_ == 4 ? topk4 : user_ == 5 ? topk5 : user_ == 6 ? topk6 : topk7;
