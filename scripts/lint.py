#!/usr/bin/env python3
"""The house-rule lint over src/ (plan section 10); `zig build lint` runs it, `zig build lint-test` its tests.

  python3 scripts/lint.py [--all] [--json PATH] [--strict]

Every rule reports its violations; the exit status is 0 unless --strict and a rule named in
scripts/lint_enforced.txt has a violation. Run from the repo root. Reuses census.py's line parser.
"""
import bisect, collections, fnmatch, glob, json, os, re, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census  # noqa: E402

# The one list of media plugins: the 16 media backends plus the per-request job plugins (.bb/decisions.md P0); they
# reach only sdk/, mlx/, abi/. Moves to src/abi/media.zig's registry once plugins register (P3).
MEDIA_PLUGINS = {"flux2", "krea", "mage_flow", "qwen_image", "moss_image", "ltx", "minimax_h3", "hunyuan3d",
                 "trellis2", "pixal3d", "idol", "acestep", "music3", "stable_audio3", "yue2", "heartmula", "qwen3_tts", "kokoro",
                 "d1", "clef", "nemotron_diarization"}

SRC = "src"
SOFT_CAP = census.SOFT_CAP
DETAIL_CAP = 20
PINS = "scripts/lint_pins.txt"
FULL_TEST_ROOT = "src/tests.zig"
SPLIT_TEST_ROOTS = ("src/tests_core.zig", "src/tests_llm.zig", "src/tests_media.zig", "src/tests_contracts.zig")
ENFORCED = "scripts/lint_enforced.txt"

# Spellings of a plugin's model in code besides its folder name (compared as lowercase word runs).
PLUGIN_ALIASES = {"qwen4_exp": ["qwen4"], "glm5_next": ["glm5", "glm"], "deepseek_v41": ["dsv41", "deepseek41"],
                  "deepseek_v4": ["dsv4", "deepseek"], "nemotron_h": ["nemotron"],
                  "minimax_h3": ["h3"], "prism_hadamard_qwen35": ["prism", "bonsai"], "muse_glimmer": ["muse"],
                  "flux2": ["flux"], "moss_image": ["moss"]}
# Model names with no plugin folder yet: they still make an `is<Model>()` call a model-identity check.
EXTRA_MODELS = ["inkling", "embeddinggemma", "embeddinggemma2", "gemma3", "qwen3", "laguna", "kolibri1", "mimo", "flint",
                "spark25", "k2horizon", "hyv3", "bailing", "minicpm", "gptoss", "mistral"]

RULES = [
    ("host-imports-engine", "src/host/ imports a file under src/engines/"),
    ("host-imports-plugin", "src/host/ imports a file under src/plugins/"),
    ("engine-imports-plugin", "src/engines/mlx/ imports a file under src/plugins/"),
    ("plugin-imports-core", "a plugin imports a file outside src/sdk/, src/mlx/, src/abi/, src/plugins/"),
    ("media-plugin-imports-engine", "a media plugin imports a file under src/engines/"),
    ("model-type-compare", "a model_type string compare outside src/plugins/"),
    ("model-predicate", "an is<Model>() call outside src/plugins/"),
    ("plugin-name", "a plugin identity (code identifier or model-type string) in src/engines/ or src/host/"),
    ("raw-mlx-c", "raw mlx-c (`mlx.mlx_*`) outside src/mlx/"),
    ("env-read", "an environment read (env API, or an MLX_SERVE_ name passed to an env helper) outside src/env.zig"),
    ("env-mention", "any other MLX_SERVE_ string outside src/env.zig (logs, test names)"),
    ("inline-kernel", "Metal/CUDA source in a Zig multiline string (one per string)"),
    ("file-header", "a .zig file that does not open with `//!`"),
    ("history-comment", "a comment carrying \"PR #\", an ISO date, a P1 move marker or \"this/it/we/code used to\""),
    ("source-scan-test", "a test that @embedFile's a .zig file, directly or through a const"),
    ("graph-scope", "a fn taking *Graph and returning an Array without a scope()"),
    ("pin-unmatched", "a scripts/lint_pins.txt line no file matches (a `!` line: one some file holds)"),
    ("test-root-split", "a test file src/tests.zig imports that no -Dunits root (src/tests_<suite>.zig) imports"),
    ("file-over-cap", f"a file over {SOFT_CAP} production lines"),
    ("extern-twin", "a second Zig type for one C value: an extern struct repeating another's fields outside the ABI's "
                    "two sides, a C function type naming MLX's array, or a @ptrCast between array-handle slices"),
    ("cached-pack-read", "a safetensors read (`mlx_load_safetensors`, `_reader`) outside the weight reader "
                         "(sdk/weights/load.zig `readSafetensors`), a test or SAFETENSORS_READERS"),
]
RULE_IDS = [r for r, _ in RULES]

LEX = re.compile(r'"(?:[^"\\]|\\.)*"?|\'(?:[^\'\\]|\\.)*\'?|//.*')
IMPORT = re.compile(r'(?:(?:pub\s+)?const\s+(\w+)\s*=\s*)?@import\("([^"]+\.zig)"\)')
WORD = re.compile(r'[A-Z]{2,}\d*(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+\d*|[A-Z]\d*|\d+')
IDENT = re.compile(r'\b[A-Za-z_]\w*')
IS_CALL = re.compile(r'\bis([A-Z0-9]\w*)\s*\(')
ENV = re.compile(r'\b(?:get|set|unset)env\s*\(|\b(?:get|has)Env\w*\s*\(|\bEnvMap\b|\benviron\b')
# An MLX_SERVE_ name handed to an env helper (`envFlagCached(&x, "MLX_SERVE_…")`, `readEnvUsize("MLX_SERVE_…")`).
ENV_HELPER = re.compile(r'\b\w*(?:env|Env)\w*\s*\((?:[^()"]|"(?:[^"\\]|\\.)*")*"MLX_SERVE_')
HISTORY = re.compile(r'\bPR ?#\d|\b(?:19|20)\d\d-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b'
                     r'|\b[Ss]plit out of\b|\(P1\b|\b(?:[Tt]his|[Ii]t|[Ww]e|[Cc]ode) used to\b')
# Words that make a name a chat/tool dialect fact rather than a model identity (GLM `<arg_key>` tags, muse channels).
DIALECT = {"tool", "tools", "tag", "tags", "dialect", "arg", "args", "key", "call", "calls", "think", "channel",
           "channels", "header", "template", "eom", "msg", "message", "harmony", "hermes", "reasoning", "opener"}
MODEL_TYPE_STR = re.compile(r'^[A-Za-z][\w.\-]*$')
FILE_EXT = re.compile(r'\.[a-z]{2,8}$')
GRAPH_PARAM = re.compile(r'(\w+)\s*:\s*\*(?:\w+\.)*Graph\b')
RETURNS_ARRAY = re.compile(r'\)\s*(?:\w+)?!?(?:\w+\.)*Array\s*\{')
FOLD = str.maketrans("", "", "_.")
FORK = re.compile(r'^//!\s*copied_from:\s*(\S+)')


class Src:
    """One Zig file: lines, test flags, and per line the code (strings blanked), string contents and comment."""

    def __init__(self, path, text):
        self.path = path
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        self.lines = lines
        self.is_test, self.tests = parse_tests(lines)
        self.code, self.strs, self.comment, self.multiline = [], [], [], []
        for l in lines:
            ml = bool(census.MULTILINE.match(l))
            self.multiline.append(ml)
            if ml:
                self.code.append(""); self.strs.append([l.lstrip()[2:]]); self.comment.append("")
                continue
            if '"' not in l and "'" not in l and "//" not in l:
                self.code.append(l); self.strs.append([]); self.comment.append("")
                continue
            code, strs, com, last = [], [], "", 0
            for m in LEX.finditer(l):
                t = m.group(0)
                code.append(l[last:m.start()])
                if t.startswith("//"):
                    com = t[2:]
                    last = len(l)
                    break
                if t[0] == '"':
                    strs.append(t[1:-1] if len(t) > 1 and t.endswith('"') else t[1:])
                code.append(" ")
                last = m.end()
            code.append(l[last:])
            self.code.append("".join(code)); self.strs.append(strs); self.comment.append(com)
        self.imports = []  # (line index, alias or None, resolved path)
        for i, (l, c) in enumerate(zip(lines, self.code)):
            if "@import" in c:
                for m in IMPORT.finditer(l):
                    self.imports.append((i, m.group(1), os.path.normpath(os.path.join(os.path.dirname(path), m.group(2)))))

    @property
    def prod_lines(self):
        return len(self.lines) - sum(self.is_test)


def parse_tests(lines):
    """census.parse over lines in memory: (is_test per line, test blocks as (start, end))."""
    is_test, blocks, i = [False] * len(lines), [], 0
    while i < len(lines):
        if census.TESTS_MARKER.match(lines[i]):
            for k in range(i, len(lines)):
                is_test[k] = True
        m = census.TEST_OPEN.match(lines[i])
        if m:
            e = census.block_end(lines, i, m.group(1))
            blocks.append((i, e))
            for k in range(i, e + 1):
                is_test[k] = True
            i = e + 1
            continue
        i += 1
    return is_test, blocks


def under(path, *dirs):
    return any(path == d or path.startswith(d.rstrip("/") + "/") for d in dirs)


def plugin_of(path):
    parts = path.split("/")
    return parts[2] if len(parts) > 3 and parts[:2] == ["src", "plugins"] else None


def words(s):
    return [w.lower() for w in WORD.findall(s)]


def runs_matching(ws, tokens):
    """Tokens equal to a run of up to four consecutive words; a token of three characters or fewer (`h3`, `ltx`)
    only as one whole word, so `h_3d` is not `h3`."""
    hits = set()
    for i in range(len(ws)):
        acc = ""
        for j in range(i, min(i + 4, len(ws))):
            acc += ws[j]
            if acc in tokens and (j == i or len(acc) > 3):
                hits.add(acc)
    return hits


class Ctx:
    """What rules read beyond one file: plugin names and their model tokens."""

    def __init__(self, plugins):
        self.token_plugin = {}
        for p in plugins:
            for t in [p.replace("_", "")] + PLUGIN_ALIASES.get(p, []):
                self.token_plugin[t] = p
        self.model_tokens = set(self.token_plugin) | set(EXTRA_MODELS)
        alts = sorted(self.token_plugin, key=len, reverse=True)
        # A cheap prefilter over a whole file: a line names a plugin only if a token appears in it once
        # lowercased with `_` and `.` dropped.
        self.prefilter = re.compile("|".join(re.escape(t) for t in alts)) if alts else None


# ── rules: each takes (Src, Ctx) and yields (line index, message) ──

def r_imports(pred, label):
    def rule(f, ctx):
        for i, _, dest in f.imports:
            if pred(f.path, dest):
                yield i, f"{label} {dest}"
    return rule


def host_engine(src, dest):
    return under(src, "src/host") and under(dest, "src/engines")


def host_plugin(src, dest):
    return under(src, "src/host") and under(dest, "src/plugins")


def engine_plugin(src, dest):
    return under(src, "src/engines/mlx") and under(dest, "src/plugins")


def plugin_core(src, dest):
    return plugin_of(src) is not None and not under(dest, "src/sdk", "src/mlx", "src/abi", "src/plugins")


def media_engine(src, dest):
    return plugin_of(src) in MEDIA_PLUGINS and under(dest, "src/engines")


def r_model_type_compare(f, ctx):
    if plugin_of(f.path):
        return
    for i, l in enumerate(f.lines):
        if "model_type" in f.code[i]:
            uncommented = l[:len(l) - len(f.comment[i]) - 2] if f.comment[i] else l
            if census.mem_calls_on(uncommented, "model_type"):
                yield i, l.strip()[:120]


def r_model_predicate(f, ctx):
    if plugin_of(f.path):
        return
    for i, c in enumerate(f.code):
        if "is" not in c:
            continue
        for m in IS_CALL.finditer(c):
            hit = runs_matching(words(m.group(1)), ctx.model_tokens)
            if hit:
                yield i, f"is{m.group(1)}() names {', '.join(sorted(hit))}"


def ident_identity(t, ctx, code_idents):
    """Plugin tokens a code identifier names as an identity. Facts are not identity: SCREAMING_CASE constants
    (`MUSE_EOM_TAG`), snake_case names that only start with a model (`diffusion_max_steps`), dialect names
    (`museThinkOpenerAt`, `glmArgKey`), and a bare two-character variable (`d1`)."""
    if t.upper() == t:
        return set()
    ws = words(t)
    if DIALECT.intersection(ws):
        return set()
    toks = runs_matching(ws, ctx.token_plugin)
    if "_" in t and t == t.lower() and t.replace("_", "") not in ctx.token_plugin:
        toks = {k for k in toks if not any("".join(ws[:n]) == k for n in range(1, 5))}
    return {k for k in toks if not (len(k) <= 2 and t.lower() == k and t in code_idents)}


def str_identity(s, ctx):
    """Plugin tokens a string literal names as an identity: a whole model-type-like token (`"qwen3_5_moe"`), never
    a sentence, a log label, a path, a file name or a SCREAMING_CASE name."""
    s = s.strip()
    if not MODEL_TYPE_STR.match(s) or FILE_EXT.search(s) or s.upper() == s:
        return set()
    ws = words(s)
    return set() if DIALECT.intersection(ws) else runs_matching(ws, ctx.token_plugin)


def r_plugin_name(f, ctx):
    if not under(f.path, "src/engines", "src/host") or ctx.prefilter is None:
        return
    folded = "\n".join(f.lines).lower().translate(FOLD)
    starts = [0] + [m.end() for m in re.finditer("\n", folded)]
    candidates = sorted({bisect.bisect_right(starts, m.start()) - 1 for m in ctx.prefilter.finditer(folded)})
    for i in candidates:
        code_idents = IDENT.findall(f.code[i])
        toks = set()
        for t in code_idents:
            toks |= ident_identity(t, ctx, code_idents)
        if not f.multiline[i]:
            for st in f.strs[i]:
                toks |= str_identity(st, ctx)
        if toks:
            yield i, f"{', '.join(sorted({ctx.token_plugin[k] for k in toks}))}: {f.lines[i].strip()[:100]}"


def r_raw_mlx_c(f, ctx):
    if under(f.path, "src/mlx"):
        return
    aliases = {"mlx"} | {a for _, a, d in f.imports if a and d == "src/mlx/ffi.zig"}
    pat = re.compile(r'\b(?:' + "|".join(sorted(aliases)) + r')\.mlx_\w+')
    for i, c in enumerate(f.code):
        if ".mlx_" in c:
            n = len(pat.findall(c))
            if n:
                yield i, f"{n} raw mlx-c reference{'s' if n > 1 else ''}"


# The guest agent is its own binary (its own module root, the VM's environment), and the example engine an outside
# plugin built from the kit: neither can reach src/env.zig.
ENV_EXEMPT = {"src/env.zig", "src/host/sandbox/vz_agent.zig", "src/plugins/_example_engine/plugin.zig"}


def env_lines(f):
    """(line index, is a read) for every line outside ENV_EXEMPT touching the environment or an MLX_SERVE_ name."""
    if f.path in ENV_EXEMPT:
        return
    for i, c in enumerate(f.code):
        named = not f.multiline[i] and any("MLX_SERVE_" in s for s in f.strs[i])
        if ENV.search(c):
            yield i, True
        elif named:
            l = f.lines[i]
            yield i, bool(ENV_HELPER.search(l[:len(l) - len(f.comment[i]) - 2] if f.comment[i] else l))


def r_env_read(f, ctx):
    for i, read in env_lines(f):
        if read:
            yield i, f.lines[i].strip()[:120]


def r_env_mention(f, ctx):
    for i, read in env_lines(f):
        if not read:
            yield i, f.lines[i].strip()[:120]


def r_inline_kernel(f, ctx):
    i = 0
    while i < len(f.lines):
        if f.multiline[i]:
            j = i
            while j < len(f.lines) and f.multiline[j]:
                j += 1
            if census.KERNEL.search("\n".join(f.lines[i:j])):
                yield i, f"{j - i} lines"
            i = j
        else:
            i += 1


def r_file_header(f, ctx):
    if not f.lines or not f.lines[0].startswith("//!"):
        yield 0, "no //! header"


def r_history_comment(f, ctx):
    for i, com in enumerate(f.comment):
        if com:
            m = HISTORY.search(com)
            if m:
                yield i, f"\"{m.group(0)}\": {com.lstrip('/!').strip()[:100]}"


def r_source_scan_test(f, ctx):
    if not f.tests:
        return
    embed_names = set()
    for l, t in zip(f.lines, f.is_test):
        if not t and "@embedFile" in l:
            embed_names.update(re.findall(r'(?:const|var)\s+(\w+)\s*(?::[^=]*)?=\s*@embedFile\("[^"]+\.zig"\)', l))
    name_re = re.compile(r'\b(?:' + "|".join(sorted(embed_names)) + r')\b') if embed_names else None
    for s, e in f.tests:
        body = "\n".join(f.lines[s:e + 1])
        if re.search(r'@embedFile\("[^"]+\.zig"\)', body) or (name_re and name_re.search(body)):
            yield s, f.lines[s].strip()[:100]


def r_graph_scope(f, ctx):
    if under(f.path, "src/mlx"):
        return
    for i, l in enumerate(f.lines):
        m = census.FN_OPEN.match(l)
        if not m or f.is_test[i]:
            continue
        sig_end = i
        while sig_end < len(f.lines) - 1 and not f.lines[sig_end].rstrip().endswith("{"):
            sig_end += 1
        sig = " ".join(f.lines[i:sig_end + 1])
        g = GRAPH_PARAM.search(sig)
        if not g or not RETURNS_ARRAY.search(sig):
            continue
        body = "\n".join(f.code[sig_end:census.block_end(f.lines, i, m.group(1)) + 1])
        if re.search(rf'\b{g.group(1)}\b', body.split("{", 1)[-1]) and ".scope()" not in body:
            yield i, f"fn {m.group(2)}"


# The plugin ABI's two sides. src/abi/ does not import MLX, so its handles repeat src/mlx/ffi.zig's layouts on purpose;
# a value crosses between them only by a per-value copy (`.{ .ctx = x.ctx }`, plugin/driver.zig).
ABI_SIDES = ("src/abi", "src/mlx/ffi.zig")
EXTERN_STRUCT = re.compile(r'\bextern\s+struct\s*\{')
DECL_NAME = re.compile(r'(?:const|var)\s+(\w+)\s*(?::[^=]*)?=\s*$')
MEMBER_KEYWORD = re.compile(r'^(?:pub|const|var|fn|comptime|test|usingnamespace|export|extern|inline)\b')
FIELD = re.compile(r'^(\w+)\s*:\s*(.+)$', re.S)
C_FN = re.compile(r'\bfn\b[^;{]*?callconv\(\.c\)[^{,;=]*', re.S)
HANDLE_SLICE_CAST = re.compile(r'@ptrCast\b.*\[\*?\](?:const\s+)?(?:\w+\.)*(?:Array|mlx_array)\b'
                               r'|\[\*?\](?:const\s+)?(?:\w+\.)*(?:Array|mlx_array)\b.*@ptrCast\b')
# A name declared as a slice, many-pointer or fixed array of array handles (`out: []Array`, `var buf: [64]ops.Array`).
HANDLE_SLICE_DECL = re.compile(r'(\w+)\s*:\s*\[[*\d\w]*\](?:const\s+)?(?:\w+\.)*(?:Array|mlx_array)\b')
MLX_ARRAY_MODULES = ("src/mlx/ops.zig", "src/sdk/bases/block.zig")
# Twins main already holds, listed until their owners fold them: the ANE engine's copy of abi's AneIo, and two copies
# of macOS's struct statfs. A new twin is not added here; it gets one type.
EXTERN_TWIN_KNOWN = {("src/engines/ane/rt.zig", "Io"), ("src/plugins/deepseek_v41/prompt/engram_direct.zig", "Statfs"),
                     ("src/sdk/weights/streamed/expert/io.zig", "Statfs")}
# Slice casts main already holds, by enclosing fn: HostGpu's shim calls in the process's table, and the expert stream's
# event gate that calls them.
EXTERN_TWIN_KNOWN_CASTS = {("src/sdk/host_process.zig", "arrays"), ("src/sdk/host_process.zig", "wait"),
                           ("src/sdk/host_process.zig", "signal"), ("src/sdk/weights/streamed/expert/event.zig", "wait"),
                           ("src/sdk/weights/streamed/expert/event.zig", "signal")}


def split_members(body):
    """A container body's top-level members: split at depth-0 `,` and `;`, and after a depth-0 `}`."""
    out, cur, depth = [], [], 0
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and ch in ",;":
            out.append("".join(cur)); cur = []
            continue
        cur.append(ch)
        if depth == 0 and ch == "}":
            out.append("".join(cur)); cur = []
    out.append("".join(cur))
    return out


def extern_layouts(f):
    """(line index, name, fields) per extern struct in f; fields = ((name, type with whitespace dropped), ...)."""
    text = "\n".join(f.code)
    for m in EXTERN_STRUCT.finditer(text):
        depth, k = 1, m.end()
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        fields = []
        for mem in split_members(text[m.end():k - 1]):
            mem = mem.strip()
            fm = FIELD.match(mem)
            if not mem or MEMBER_KEYWORD.match(mem) or not fm:
                continue
            ty = re.split(r'=(?![=>])', fm.group(2), maxsplit=1)[0]
            fields.append((fm.group(1), re.sub(r'\s+', "", ty)))
        if fields:
            i = text.count("\n", 0, m.start())
            line_start = text.rfind("\n", 0, m.start()) + 1
            dn = DECL_NAME.search(text[line_start:m.start()])
            yield i, dn.group(1) if dn else "(anonymous)", tuple(fields)


def extern_twins(srcs):
    """(path, line index, message) per extern struct outside ABI_SIDES whose fields repeat another extern struct's:
    two Zig types for one C value, which then meet through a cast or refuse to (an `@bitCast` between them)."""
    groups = collections.defaultdict(list)
    for f in srcs:
        for i, name, fields in extern_layouts(f):
            groups[fields].append((f.path, i, name))
    for decls in groups.values():
        if len(decls) < 2:
            continue
        for path, i, name in decls:
            if under(path, *ABI_SIDES) or (path, name) in EXTERN_TWIN_KNOWN:
                continue
            op, oi, on = next(d for d in decls if d[:2] != (path, i))
            yield path, i, f"{name} repeats {op}:{oi + 1} {on}'s fields: one C value gets one Zig type"


def mlx_array_names(f):
    """A regex for the names this file gives MLX's array: `x.mlx_array`, `ops.Array` through any alias of an
    MLX_ARRAY_MODULES import, and local consts naming either."""
    mods = {a for _, a, d in f.imports if a and d in MLX_ARRAY_MODULES}
    alts = [r'\b\w+\.mlx_array\b'] + [rf'(?<![.\w]){re.escape(a)}\.Array\b' for a in sorted(mods)]
    pat = re.compile("|".join(alts))
    local = set()
    for l, c in zip(f.lines, f.code):
        m = re.match(r'\s*(?:pub\s+)?const\s+(\w+)\s*=\s*(.+?);', c)
        if m and (pat.search(m.group(2)) or re.search(r'@import\("[^"]*(?:mlx/ops|bases/block)\.zig"\)\.Array\b', l)):
            local.add(m.group(1))
    alts += [rf'(?<![.\w]){re.escape(a)}\b' for a in sorted(local)]
    return re.compile("|".join(alts))


def r_extern_twin(f, ctx):
    """Per file: a C function type naming MLX's array (the ABI's C hooks take abi.Array; MLX's closures take
    mlx_vector_array), and a @ptrCast on a line naming a slice of array handles, or of one its fn declares as such
    (copy `.ctx` per value instead)."""
    if under(f.path, *ABI_SIDES):
        return
    text = "\n".join(f.code)
    if "callconv(.c)" in text:
        names = mlx_array_names(f)
        for m in C_FN.finditer(text):
            hit = names.search(m.group(0))
            if hit:
                at = text.count("\n", 0, m.start())
                yield at, f"C function type names {hit.group(0)}: an ABI hook takes abi.Array"
    fn_start, fn_name = 0, ""
    for i, c in enumerate(f.code):
        m = census.FN_OPEN.match(f.lines[i])
        if m:
            fn_start, fn_name = i, m.group(2)
        if "@ptrCast" not in c or (f.path, fn_name) in EXTERN_TWIN_KNOWN_CASTS:
            continue
        held = {d.group(1) for d in HANDLE_SLICE_DECL.finditer("\n".join(f.code[fn_start:i + 1]))}
        arg = held and re.search(r'@ptrCast\(\s*&?(?:' + "|".join(sorted(held)) + r')(?:\.ptr)?\s*\)', c)
        if HANDLE_SLICE_CAST.search(c) or arg:
            yield i, "@ptrCast between array-handle slices: copy `.ctx` per value"


# The files that may call MLX's safetensors readers, each with its reason. Every other pack read goes through
# sdk/weights/load.zig, which reads past the page cache on macOS: a cached read leaves each pack byte in the page cache
# beside the MLX buffer that keeps it, up to twice the pack at the load's peak.
SAFETENSORS_READERS = {
    "src/mlx/ffi.zig": "the extern declarations",
    "src/sdk/weights/load.zig": "the weight reader (Linux and Windows read cached)",
    "src/sdk/weights/nocache_reader.zig": "the reader past the page cache, and its byte-identity test against MLX's",
    "src/mlx/array.zig": "the slow-reader guard of the waits-for-reads patch: a test reader, not a pack",
    "src/engines/mlx/cache/ssd/disk_tier.zig": "KV-cache files the engine wrote, not pack bytes",
    "src/engines/mlx/cache/prefix_cache.zig": "KV-cache files the engine wrote, not pack bytes",
}
# Test fixtures (outside test blocks too) and the frozen in-tree DeepSeek runner, which keeps its own reads.
SAFETENSORS_READER_GLOBS = ("src/sdk/testing/*", "src/*_test.zig", "src/plugins/deepseek_v4*/*")
SAFETENSORS_READ = re.compile(r'\bmlx_load_safetensors(?:_reader)?\b')


def r_cached_pack_read(f, ctx):
    if f.path in SAFETENSORS_READERS or any(fnmatch.fnmatch(f.path, g) for g in SAFETENSORS_READER_GLOBS):
        return
    for i, c in enumerate(f.code):
        if not f.is_test[i] and SAFETENSORS_READ.search(c):
            yield i, f"{f.lines[i].strip()[:100]}: read it through sdk/weights/load.zig (kit.weights.load)"


def r_file_over_cap(f, ctx):
    if f.prod_lines > SOFT_CAP:
        yield 0, f"{f.prod_lines} production lines"


FILE_RULES = {
    "host-imports-engine": r_imports(host_engine, "imports"),
    "host-imports-plugin": r_imports(host_plugin, "imports"),
    "engine-imports-plugin": r_imports(engine_plugin, "imports"),
    "plugin-imports-core": r_imports(plugin_core, "imports"),
    "media-plugin-imports-engine": r_imports(media_engine, "imports"),
    "model-type-compare": r_model_type_compare,
    "model-predicate": r_model_predicate,
    "plugin-name": r_plugin_name,
    "raw-mlx-c": r_raw_mlx_c,
    "env-read": r_env_read,
    "env-mention": r_env_mention,
    "inline-kernel": r_inline_kernel,
    "file-header": r_file_header,
    "history-comment": r_history_comment,
    "source-scan-test": r_source_scan_test,
    "graph-scope": r_graph_scope,
    "file-over-cap": r_file_over_cap,
    "extern-twin": r_extern_twin,
    "cached-pack-read": r_cached_pack_read,
}


def read_pins(text):
    """Pin lines as (line number, glob, needle, rule); `#` lines and blank lines skipped."""
    pins = []
    for n, l in enumerate(text.split("\n"), 1):
        if not l.strip() or l.lstrip().startswith("#"):
            continue
        parts = l.split("\t")
        pins.append((n, *(parts + ["", "", ""])[:3]))
    return pins


def check_pins(pins, files):
    """(pin line, message) for each pin whose glob matches no file holding its needle, or, for a `!needle`, some file
    that holds it; files: path → text."""
    for n, pat, needle, rule in pins:
        forbid = needle.startswith("!")
        needle = needle[1:] if forbid else needle
        if not pat or not needle:
            yield n, f"malformed pin (want glob<TAB>needle<TAB>rule): {pat!r}"
            continue
        hits = [p for p, t in files.items() if fnmatch.fnmatch(p, pat) and needle in t]
        if forbid and hits:
            yield n, f"{hits[0]}: {needle!r} is forbidden ({rule or 'no rule'})"
        elif not forbid and not hits:
            yield n, f"{pat}: {needle!r} not found ({rule or 'no rule'})"


def split_root_gaps(files):
    """(line index, message) per file src/tests.zig imports inside a test block that no split test root imports: macOS
    builds with -Dunits by default, which compiles only the split roots."""
    if FULL_TEST_ROOT not in files:
        return
    covered = {p for r in SPLIT_TEST_ROOTS if r in files for _, _, p in Src(r, files[r]).imports}
    full = Src(FULL_TEST_ROOT, files[FULL_TEST_ROOT])
    for i, _, p in full.imports:
        if full.is_test[i] and p not in covered:
            yield i, f"{p} runs only under -Dunits=false: import it from a src/tests_<suite>.zig root too"


def read_text(p):
    with open(p, errors="replace") as f:
        return f.read()


def pin_files(pins_text, files):
    """The files a pin glob names beyond the scanned .zig ones (kernel .metal), for the pins alone."""
    out = {}
    for _, pat, _, _ in read_pins(pins_text):
        for p in glob.glob(pat):
            if p not in files and os.path.isfile(p):
                out[p] = read_text(p)
    return out


def folder_of(path):
    """The reporting folder: src/<area>/<name> under engines, plugins, host, sdk; else src/<area>."""
    parts = path.split("/")
    if len(parts) <= 2:
        return "src"
    if parts[1] in ("engines", "plugins", "host", "sdk") and len(parts) > 3:
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def fork_age(path, line):
    """(ISO date, age in days) of a line from git blame; ('uncommitted', 0) when it is not in a commit yet."""
    try:
        out = subprocess.run(["git", "blame", "--porcelain", "-L", f"{line + 1},{line + 1}", "--", path],
                             capture_output=True, text=True, timeout=10).stdout
        t = int(re.search(r'^author-time (\d+)', out, re.M).group(1))
        if out.startswith("0" * 40):
            return "uncommitted", 0
        return time.strftime("%Y-%m-%d", time.localtime(t)), int((time.time() - t) // 86400)
    except (AttributeError, OSError, subprocess.SubprocessError):
        return "unknown", -1


def forks(f):
    for i, l in enumerate(f.lines):
        if not l.startswith("//!"):
            break
        m = FORK.match(l)
        if m:
            yield i, m.group(1)


def run(files, pins_text, enforced):
    """Lint every file. files: path → text. Returns the report dict."""
    plugins = sorted({plugin_of(p) for p in files if plugin_of(p)})
    ctx = Ctx(plugins)
    viol = {r: [] for r in RULE_IDS}  # (path, line index, message, in test)
    prod_by_folder, fork_list, srcs = collections.Counter(), [], []
    for path in sorted(files):
        f = Src(path, files[path])
        srcs.append(f)
        prod_by_folder[folder_of(path)] += f.prod_lines
        for rid, rule in FILE_RULES.items():
            for i, msg in rule(f, ctx):
                viol[rid].append((path, i, msg, f.is_test[i] if i < len(f.is_test) else False))
        for i, src in forks(f):
            fork_list.append((path, i, src))
    for n, msg in check_pins(read_pins(pins_text), {**files, **pin_files(pins_text, files)}):
        viol["pin-unmatched"].append((PINS, n - 1, msg, False))
    for i, msg in split_root_gaps(files):
        viol["test-root-split"].append((FULL_TEST_ROOT, i, msg, True))
    by_path = {f.path: f for f in srcs}
    for path, i, msg in extern_twins(srcs):
        viol["extern-twin"].append((path, i, msg, by_path[path].is_test[i]))
    return {"viol": viol, "prod_by_folder": prod_by_folder, "forks": fork_list, "enforced": enforced,
            "files": len(files)}


def load_tree():
    files = {}
    for p in census.zig_files(SRC):
        files[p] = read_text(p)
    pins = read_text(PINS) if os.path.exists(PINS) else ""
    enforced = []
    if os.path.exists(ENFORCED):
        enforced = [l.strip() for l in open(ENFORCED) if l.strip() and not l.lstrip().startswith("#")]
    return files, pins, enforced


def report(res, seconds, show_all, json_path):
    viol, enforced = res["viol"], res["enforced"]
    print(f"mlx-serve lint: {len(RULES)} rules over {res['files']} files of src/ in {seconds:.2f} s; "
          f"enforced: {', '.join(enforced) or 'none (report-only)'}")
    print(f"\n {'#':>2}  {'rule':<28} {'total':>7} {'prod':>7}  {'enf':<3}  description")
    for n, (rid, desc) in enumerate(RULES, 1):
        v = viol[rid]
        print(f" {n:>2}  {rid:<28} {len(v):>7} {sum(1 for x in v if not x[3]):>7}  "
              f"{'yes' if rid in enforced else '':<3}  {desc}")

    per_folder = collections.defaultdict(collections.Counter)
    for rid, v in viol.items():
        for path, *_ in v:
            per_folder[folder_of(path) if path.startswith("src/") else path][rid] += 1
    print("\n== violations per folder (columns = rule #)")
    print(f"{'folder':<34}" + "".join(f"{n:>6}" for n in range(1, len(RULES) + 1)))
    for folder in sorted(per_folder):
        print(f"{folder:<34}" + "".join(f"{per_folder[folder][r] or '.':>6}" for r in RULE_IDS))

    for n, (rid, desc) in enumerate(RULES, 1):
        v = viol[rid]
        if not v:
            continue
        shown = v if show_all else v[:DETAIL_CAP]
        print(f"\n== {n}. {rid}: {len(v)} ({desc})")
        by_file = collections.Counter(x[0] for x in v)
        if len(by_file) > 1:
            top = by_file.most_common(None if show_all else 10)
            print("  per file: " + ", ".join(f"{p} {c}" for p, c in top) + (" ..." if len(top) < len(by_file) else ""))
        for path, i, msg, tst in shown:
            print(f"  {path}:{i + 1}{' [test]' if tst else ''}  {msg}")
        if len(shown) < len(v):
            print(f"  ... {len(v) - len(shown)} more (--all)")

    print(f"\n== forks (`//! copied_from:`): {len(res['forks'])}")
    fork_rows = []
    for path, i, src in res["forks"]:
        date, age = fork_age(path, i)
        fork_rows.append({"file": path, "line": i + 1, "copied_from": src, "date": date, "age_days": age})
        print(f"  {path}:{i + 1}  from {src}  {date} ({age} days)")

    print("\n== ratchet: production lines per folder")
    for folder, n in sorted(res["prod_by_folder"].items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{n:9d}  {folder}")

    if json_path:
        out = {"files": res["files"], "seconds": round(seconds, 3), "enforced": enforced,
               "rules": {rid: {"description": desc, "total": len(viol[rid]),
                               "prod": sum(1 for x in viol[rid] if not x[3]), "enforced": rid in enforced,
                               "by_folder": {fo: c[rid] for fo, c in sorted(per_folder.items()) if c[rid]},
                               "by_file": dict(sorted(collections.Counter(x[0] for x in viol[rid]).items()))}
                         for rid, desc in RULES},
               "forks": fork_rows, "prod_lines_by_folder": dict(sorted(res["prod_by_folder"].items()))}
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w") as fh:
            json.dump(out, fh, indent=1)


def failed_rules(res):
    """Enforced rules with at least one violation: what --strict fails on."""
    return [r for r in res["enforced"] if res["viol"][r]]


def main(argv):
    show_all, strict, json_path = "--all" in argv, "--strict" in argv, None
    if "--json" in argv:
        json_path = argv[argv.index("--json") + 1]
    t0 = time.time()
    files, pins, enforced = load_tree()
    unknown = [r for r in enforced if r not in RULE_IDS]
    if unknown:
        print(f"lint: unknown rule in {ENFORCED}: {', '.join(unknown)}", file=sys.stderr)
        return 2
    res = run(files, pins, enforced)
    report(res, time.time() - t0, show_all, json_path)
    failed = failed_rules(res)
    if strict and failed:
        print(f"\nlint: FAILED (strict): {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
