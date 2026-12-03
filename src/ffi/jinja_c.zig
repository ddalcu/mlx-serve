//! Static C extern bindings matching `lib/jinja_cpp/jinja_wrapper.h` (vendored jinja.cpp wrapper).
//! Re-verify signatures against `jinja_wrapper.h` whenever `lib/jinja_cpp/` changes.

pub extern "c" fn jinja_render_chat(
    template_str: ?[*:0]const u8,
    messages_json: ?[*:0]const u8,
    tools_json: ?[*:0]const u8,
    extra_json: ?[*:0]const u8,
    add_generation_prompt: c_int,
    out_len: ?*usize,
) ?[*]u8;

/// Pins the clock `strftime_now` reads (UTC) for every later render; a negative value restores the real clock.
pub extern "c" fn jinja_set_clock(unix_seconds: c_longlong) void;

pub extern "c" fn jinja_str_free(s: ?[*]u8) void;

pub extern "c" fn jinja_last_error() ?[*:0]const u8;
