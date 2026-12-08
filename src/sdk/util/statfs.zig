//! The C `struct statfs` and `statfs(2)`, which std does not bind: one Zig type for the SSD tier's volume probe and
//! Recall's free-space floor.

const builtin = @import("builtin");

/// macOS `struct statfs`, leading fields only; the rest is slack.
const Darwin = extern struct {
    f_bsize: u32,
    f_iosize: i32,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    tail: [4096]u8,
};

/// Linux glibc `struct statfs` (LP64: __fsword_t = long, fsblkcnt_t = unsigned long).
const Linux = extern struct {
    f_type: i64,
    f_bsize: i64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: extern struct { val: [2]i32 },
    f_namelen: i64,
    f_frsize: i64,
    f_flags: i64,
    f_spare: [4]i64,
};

pub const Statfs = if (builtin.os.tag.isDarwin()) Darwin else Linux;
pub extern "c" fn statfs(path: [*:0]const u8, buf: *Statfs) c_int;
