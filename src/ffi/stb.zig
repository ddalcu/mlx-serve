//! Static C extern bindings to the private stb_image decoder in `lib/stb_image_impl.c`.

pub const stbi_load_from_memory = mlxserve_stbi_load_from_memory;
pub const stbi_info_from_memory = mlxserve_stbi_info_from_memory;
pub const stbi_image_free = mlxserve_stbi_image_free;

extern "c" fn mlxserve_stbi_load_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    channels_in_file: ?*c_int,
    desired_channels: c_int,
) ?[*]u8;

extern "c" fn mlxserve_stbi_info_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    comp: ?*c_int,
) c_int;

extern "c" fn mlxserve_stbi_image_free(retval_from_stbi_load: ?*anyopaque) void;
