//! Static C extern bindings matching `lib/stb_image.h` (stb_image v2.30).
//! Re-verify signatures against `lib/stb_image.h` on upstream bumps.

pub extern "c" fn stbi_load_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    channels_in_file: ?*c_int,
    desired_channels: c_int,
) ?[*]u8;

pub extern "c" fn stbi_info_from_memory(
    buffer: [*]const u8,
    len: c_int,
    x: ?*c_int,
    y: ?*c_int,
    comp: ?*c_int,
) c_int;

pub extern "c" fn stbi_image_free(retval_from_stbi_load: ?*anyopaque) void;
