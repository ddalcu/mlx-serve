//! Static C extern bindings matching `libwebp >= 1.6.0` `webp/decode.h` (and `src/windows_stubs.c` on Windows).
//! Re-verify signatures against `webp/decode.h` on libwebp bumps.

pub extern "c" fn WebPDecodeRGBA(
    data: [*]const u8,
    data_size: usize,
    width: ?*c_int,
    height: ?*c_int,
) ?[*]u8;

pub extern "c" fn WebPDecodeRGB(
    data: [*]const u8,
    data_size: usize,
    width: ?*c_int,
    height: ?*c_int,
) ?[*]u8;

pub extern "c" fn WebPFree(ptr: ?*anyopaque) void;
