//! The single-unit server owns both sides of the engine interface.
const server = @import("main.zig");
pub const main = server.main;
pub const env = server.env;
pub const mlx = server.mlx;
pub const io_util = server.io_util;
pub const log = server.log;
pub const http_routes = @import("host/http/router.zig");
pub const source_revision = @import("cli_version").revision;
pub const mlx_scheduler = @import("engines/mlx/scheduler.zig");

comptime {
    _ = @import("engines/mlx/api.zig");
}
