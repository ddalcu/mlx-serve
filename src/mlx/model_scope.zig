//! The model whose forward the calling thread runs, as its recorder account (`mlx/accounts.zig`): the engine marks it
//! when it opens a forward's account (a prompt's work account, a model's step account), and the host's `model_scope`
//! (`abi/host.zig`) enters it for a plugin's model-level build inside that forward. 0 = none marked.

/// The marked model account of this thread.
threadlocal var current: u32 = 0;

/// Marks `id` as the thread's model account; returns the mark before.
pub fn mark(id: u32) u32 {
    const prev = current;
    current = id;
    return prev;
}

pub fn get() u32 {
    return current;
}
