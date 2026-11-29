//! Static C extern bindings for lib/jinja_cpp/jinja_wrapper.h.

pub extern "c" fn jinja_render_chat(
    template_str: ?[*:0]const u8,
    messages_json: ?[*:0]const u8,
    tools_json: ?[*:0]const u8,
    extra_json: ?[*:0]const u8,
    add_generation_prompt: c_int,
    out_len: ?*usize,
) ?[*]u8;

pub extern "c" fn jinja_str_free(s: ?[*]u8) void;

pub extern "c" fn jinja_last_error() ?[*:0]const u8;
