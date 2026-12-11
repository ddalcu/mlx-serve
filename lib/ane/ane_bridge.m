#import "ane_bridge.h"

#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

struct msv_ane_model {
    void *model;
    void *requests; /* NSArray<_ANERequest *>, one per procedure */
    void *options;  /* NSDictionary passed at compile/load/eval */
    char *staging_directory;
    double compile_seconds;
    bool cache_hit;
};

/* Instance affinity (oMLX, qwen35_prefill/csrc/qwen35_ane.mm:381). BOTH
 * keys are required together: the scheduler only honours an instance hint
 * for its single-ANE procedure variant, so naming a die without the variant
 * hint is silently ignored. Instance 0 = no hint at all, byte-identical to
 * the empty dict every single-ANE build has always passed. */
static NSDictionary *bridge_options(int ane_instance) {
    if (ane_instance <= 0) return @{};
    return @{ @"kANEFProcedureVariantHint" : @1,
              @"kANEFAneInstanceHint" : @(ane_instance) };
}

static void bridge_fail(char *error, size_t error_size, const char *format,
                        ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static double bridge_seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

typedef struct {
    const char *cls;
    bool is_meta;
    const char *selector;
    const char *encoding;
} bridge_abi_spec;

/* An encoding's call shape: arm64 frame offsets follow from the types, and the
 * tag of a struct behind a pointer never reaches the call, so both drop out. */
static void bridge_call_shape(const char *enc, char *out, size_t cap) {
    size_t n = 0;
    int depth = 0;
    for (; *enc && n + 1 < cap; enc++) {
        char c = *enc;
        if (c == '{' && depth++ == 0) out[n++] = c;
        else if (c == '}' && --depth == 0) out[n++] = c;
        else if (depth == 0 && (c < '0' || c > '9')) out[n++] = c;
    }
    out[n] = 0;
}

static bool bridge_same_call(const char *got, const char *expected) {
    char a[256], b[256];
    if (!got) return false;
    bridge_call_shape(got, a, sizeof a);
    bridge_call_shape(expected, b, sizeof b);
    return strcmp(a, b) == 0;
}

static bool bridge_check_method(const char *cls_name, bool is_meta,
                                const char *sel_name, const char *expected,
                                bool log_mismatch) {
    if (!cls_name || !sel_name || !expected) return false;
    Class cls = objc_lookUpClass(cls_name);
    if (!cls) {
        if (log_mismatch)
            fprintf(stderr, "[ane] ObjC ABI missing class: %s\n", cls_name);
        return false;
    }
    SEL sel = sel_registerName(sel_name);
    Method m = is_meta ? class_getClassMethod(cls, sel)
                       : class_getInstanceMethod(cls, sel);
    if (!m) {
        if (log_mismatch)
            fprintf(stderr, "[ane] ObjC ABI missing method: %s %s\n",
                    cls_name, sel_name);
        return false;
    }
    const char *got = method_getTypeEncoding(m);
    if (!bridge_same_call(got, expected)) {
        if (log_mismatch)
            fprintf(stderr,
                    "[ane] ObjC ABI mismatch: %s %s (expected %s, got %s)\n",
                    cls_name, sel_name, expected, got ? got : "<null>");
        return false;
    }
    return true;
}

static bool bridge_instance_abi_ok(id obj, SEL sel, const char *expected) {
    if (!obj || ![obj respondsToSelector:sel]) return false;
    Method m = class_getInstanceMethod(object_getClass(obj), sel);
    const char *got = m ? method_getTypeEncoding(m) : NULL;
    return bridge_same_call(got, expected);
}

int msv_ane_abi_check(const char *cls, bool is_meta, const char *selector,
                      const char *expected_encoding) {
    return bridge_check_method(cls, is_meta, selector, expected_encoding,
                               false) ? 1 : 0;
}

int msv_ane_bridge_available(void) {
    static int state = 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        void *handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
            "AppleNeuralEngine", RTLD_NOW);
        if (!handle) return;
        static const bridge_abi_spec specs[] = {
            {"_ANEInMemoryModelDescriptor", true,
             "modelWithMILText:weights:optionsPlist:", "@40@0:8@16@24@32"},
            {"_ANEInMemoryModel", true,
             "inMemoryModelWithDescriptor:", "@24@0:8@16"},
            {"_ANEInMemoryModel", false,
             "hexStringIdentifier", "@16@0:8"},
            {"_ANEInMemoryModel", false,
             "compileWithQoS:options:error:", "B36@0:8I16@20^@28"},
            {"_ANEInMemoryModel", false,
             "loadWithQoS:options:error:", "B36@0:8I16@20^@28"},
            {"_ANEInMemoryModel", false,
             "unloadWithQoS:error:", "B28@0:8I16^@20"},
            {"_ANEInMemoryModel", false,
             "evaluateWithQoS:options:request:error:", "B44@0:8I16@20@28^@36"},
            {"_ANEIOSurfaceObject", true,
             "objectWithIOSurface:", "@24@0:8^{__IOSurface=}16"},
            {"_ANERequest", true,
             "requestWithInputs:inputIndices:outputs:outputIndices:"
             "weightsBuffer:perfStats:procedureIndex:",
             "@72@0:8@16@24@32@40@48@56@64"},
        };
        for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
            if (!bridge_check_method(specs[i].cls, specs[i].is_meta,
                                     specs[i].selector, specs[i].encoding,
                                     true))
                return;
        }
        if (msv_ane_abi_check("_ANEDeviceInfo", true, "hasANE", "B16@0:8")) {
            Class dev = NSClassFromString(@"_ANEDeviceInfo");
            if (!((BOOL(*)(Class, SEL))objc_msgSend)(dev, @selector(hasANE)))
                return;
        }
        state = 1;
    });
    return state;
}

IOSurfaceRef msv_ane_bridge_surface(size_t bytes) {
    size_t aligned = (bytes + 16383u) & ~(size_t)16383u;
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(aligned),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(aligned),
        (id)kIOSurfaceAllocSize: @(aligned),
        (id)kIOSurfacePixelFormat: @0});
}

static NSString *bridge_cache_root(void) {
    const char *override = getenv("MLX_SERVE_ANE_CACHE_DIR");
    NSString *root = override ? @(override) :
        [NSHomeDirectory() stringByAppendingPathComponent:@".mlx-serve/ane-cache"];
    [[NSFileManager defaultManager] createDirectoryAtPath:root
        withIntermediateDirectories:YES attributes:nil error:nil];
    return root;
}

static void bridge_write_sources(NSString *directory, NSData *program,
                                 NSData *weights) {
    NSFileManager *files = [NSFileManager defaultManager];
    [files createDirectoryAtPath:
        [directory stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [program writeToFile:
        [directory stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [weights writeToFile:
        [directory stringByAppendingPathComponent:@"weights/weight.bin"]
        atomically:YES];
}

static NSString *bridge_cache_entry(NSString *identifier) {
    return [[bridge_cache_root()
        stringByAppendingPathComponent:@"entries"]
        stringByAppendingPathComponent:identifier];
}

/* Hardlink a directory tree (same volume, so links are free); copy as the
 * fallback. The destination is replaced. */
static bool bridge_mirror(NSString *from, NSString *to) {
    NSFileManager *files = [NSFileManager defaultManager];
    [files removeItemAtPath:to error:nil];
    [files createDirectoryAtPath:[to stringByDeletingLastPathComponent]
        withIntermediateDirectories:YES attributes:nil error:nil];
    if ([files linkItemAtPath:from toPath:to error:nil]) return true;
    [files removeItemAtPath:to error:nil];
    return [files copyItemAtPath:from toPath:to error:nil];
}

/* The model unload deletes its staging directory, so compiled artifacts are
 * preserved in a content-addressed entry next to it and restored on reuse. */
static bool bridge_cache_restore(NSString *identifier, NSString *directory) {
    NSString *entry = bridge_cache_entry(identifier);
    NSFileManager *files = [NSFileManager defaultManager];
    if (![files fileExistsAtPath:
            [entry stringByAppendingPathComponent:@"compiled.ok"]])
        return false;
    [files setAttributes:@{NSFileModificationDate : [NSDate date]}
            ofItemAtPath:entry
                   error:nil];
    if (!bridge_mirror(entry, directory)) return false;
    [files removeItemAtPath:
        [directory stringByAppendingPathComponent:@"compiled.ok"] error:nil];
    return true;
}

/* Entries are content-addressed and never invalidated, so every distinct
 * (weights x shape) combination adds a ~250 MB entry FOREVER — a share sweep
 * grew the cache to 49 GB and ran the disk to 100%, after which ANECCompile
 * fails bare mid-build and the offload silently ships partial layer coverage
 * (measured 2026-08-18). Two prunes run on the cold-compile path:
 *  1. LINEAGE: the caller names the group (seam + shape) and variant (share)
 *     the coming build belongs to; entries of the same group at another
 *     variant go first — a share sweep replaces its predecessors rather than
 *     stacking one program set per value (7.9 GB for five shares observed).
 *  2. BYTES: oldest-first past the cap. The cap is the LESSER of the
 *     configured ceiling (MLX_SERVE_ANE_CACHE_CAP_GB, default 40) and what
 *     the volume can hold while keeping CACHE_DISK_RESERVE free for the
 *     build's own staging burst — a cap above free space is not a cap, and
 *     that is how two small-disk boxes shipped `ready: N/M` on 2026-09-10.
 * Restores touch the entry mtime so the byte policy is LRU, not insertion
 * order. */
#define CACHE_DISK_RESERVE (8ull << 30)

static char lineage_group[128];
static char lineage_variant[32];
/* When the current lineage was named: every entry its build restores or
 * stores is touched after it (`msv_ane_cache_sweep`). */
static NSTimeInterval lineage_since;

void msv_ane_cache_lineage(const char *group, const char *variant) {
    snprintf(lineage_group, sizeof lineage_group, "%s", group ? group : "");
    snprintf(lineage_variant, sizeof lineage_variant, "%s", variant ? variant : "");
    lineage_since = [NSDate date].timeIntervalSince1970;
}

/* Tag an entry with the current lineage (no-op when untagged). A build that
 * restores a set built under another tag re-tags it, so the tag always names
 * the build that last used it. */
static void bridge_cache_tag(NSString *entry) {
    if (!lineage_group[0]) return;
    [[NSString stringWithFormat:@"%s\n%s\n", lineage_group, lineage_variant]
        writeToFile:[entry stringByAppendingPathComponent:@"lineage"]
         atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

static unsigned long long bridge_cache_cap_bytes(void) {
    const char *env = getenv("MLX_SERVE_ANE_CACHE_CAP_GB");
    long gb = env ? atol(env) : 40;
    if (gb <= 0) gb = 40;
    return (unsigned long long)gb << 30;
}

static unsigned long long bridge_dir_bytes(NSFileManager *files, NSString *path) {
    unsigned long long bytes = 0;
    for (NSString *sub in [files enumeratorAtPath:path])
        bytes += [[files attributesOfItemAtPath:
            [path stringByAppendingPathComponent:sub] error:nil] fileSize];
    return bytes;
}

/* "group\nvariant\n" as stored beside the entry; nil when untagged. */
static NSArray<NSString *> *bridge_entry_lineage(NSString *path) {
    NSString *text = [NSString stringWithContentsOfFile:
        [path stringByAppendingPathComponent:@"lineage"]
        encoding:NSUTF8StringEncoding error:nil];
    NSArray<NSString *> *parts = [text componentsSeparatedByString:@"\n"];
    return parts.count >= 2 ? parts : nil;
}

void msv_ane_cache_variant(const char *group, char *out, int out_len) {
    @autoreleasepool {
        out[0] = 0;
        NSString *root = [bridge_cache_root() stringByAppendingPathComponent:@"entries"];
        NSFileManager *files = [NSFileManager defaultManager];
        NSDate *newest = nil;
        for (NSString *name in [files contentsOfDirectoryAtPath:root error:nil]) {
            NSString *path = [root stringByAppendingPathComponent:name];
            NSArray<NSString *> *lineage = bridge_entry_lineage(path);
            if (!lineage || ![lineage[0] isEqualToString:@(group)]) continue;
            NSDate *date = [[files attributesOfItemAtPath:path error:nil]
                fileModificationDate] ?: [NSDate distantPast];
            if (newest && [date compare:newest] != NSOrderedDescending) continue;
            newest = date;
            snprintf(out, out_len, "%s", lineage[1].UTF8String);
        }
    }
}

static void bridge_cache_prune(void) {
    NSString *root = [bridge_cache_root() stringByAppendingPathComponent:@"entries"];
    NSFileManager *files = [NSFileManager defaultManager];
    NSArray<NSString *> *names = [files contentsOfDirectoryAtPath:root error:nil];
    if (!names.count) return;
    NSMutableArray<NSArray *> *entries = [NSMutableArray array];
    unsigned long long total = 0;
    for (NSString *name in names) {
        NSString *path = [root stringByAppendingPathComponent:name];
        unsigned long long bytes = bridge_dir_bytes(files, path);
        NSArray<NSString *> *lineage = bridge_entry_lineage(path);
        bool same_group = lineage && lineage_group[0] &&
            [lineage[0] isEqualToString:@(lineage_group)];
        if (same_group && ![lineage[1] isEqualToString:@(lineage_variant)]) {
            [files removeItemAtPath:path error:nil];
            continue;
        }
        total += bytes;
        // The set being built is never evicted: its entries not yet restored
        // would be recompiled, evicting more of the set in turn.
        if (same_group) continue;
        NSDate *date = [[files attributesOfItemAtPath:path error:nil]
            fileModificationDate] ?: [NSDate distantPast];
        [entries addObject:@[ date, name, @(bytes) ]];
    }
    unsigned long long cap = bridge_cache_cap_bytes();
    NSNumber *free = [[files attributesOfFileSystemForPath:root error:nil]
        objectForKey:NSFileSystemFreeSize];
    if (free) {
        unsigned long long room = free.unsignedLongLongValue + total;
        room = room > CACHE_DISK_RESERVE ? room - CACHE_DISK_RESERVE : 0;
        if (room < cap) cap = room;
    }
    if (total <= cap) return;
    [entries sortUsingComparator:^NSComparisonResult(NSArray *a, NSArray *b) {
        return [a[0] compare:b[0]];
    }];
    for (NSArray *entry in entries) {
        if (total <= cap) break;
        [files removeItemAtPath:[root stringByAppendingPathComponent:entry[1]]
                          error:nil];
        total -= [entry[2] unsignedLongLongValue];
    }
}

void msv_ane_cache_prune(void) { bridge_cache_prune(); }

/* A build of the current group is done: the group's entries it did not touch
 * (an older engine's, whose programs it no longer emits) go. Whole seconds:
 * filesystem times may be truncated. */
void msv_ane_cache_sweep(void) {
    if (!lineage_group[0]) return;
    NSString *root = [bridge_cache_root() stringByAppendingPathComponent:@"entries"];
    NSFileManager *files = [NSFileManager defaultManager];
    for (NSString *name in [files contentsOfDirectoryAtPath:root error:nil]) {
        NSString *path = [root stringByAppendingPathComponent:name];
        NSArray<NSString *> *lineage = bridge_entry_lineage(path);
        if (!lineage || ![lineage[0] isEqualToString:@(lineage_group)]) continue;
        NSDate *date = [[files attributesOfItemAtPath:path error:nil] fileModificationDate];
        if (!date || date.timeIntervalSince1970 < floor(lineage_since))
            [files removeItemAtPath:path error:nil];
    }
}

/* Only the compiled artifacts are kept: `data` embeds the constants, so the
 * weights copy and the MIL text are dead weight in an entry. */
static void bridge_cache_store(NSString *identifier, NSString *directory) {
    NSString *entry = bridge_cache_entry(identifier);
    NSFileManager *files = [NSFileManager defaultManager];
    [files removeItemAtPath:entry error:nil];
    if (![files createDirectoryAtPath:entry withIntermediateDirectories:YES
                           attributes:nil error:nil]) return;
    for (NSString *name in
         [files contentsOfDirectoryAtPath:directory error:nil]) {
        if ([name isEqualToString:@"weights"] ||
            [name isEqualToString:@"model.mil"] ||
            [name isEqualToString:@"msv-ane.pid"]) continue;
        NSString *from = [directory stringByAppendingPathComponent:name];
        NSString *to = [entry stringByAppendingPathComponent:name];
        if (![files linkItemAtPath:from toPath:to error:nil]) {
            [files removeItemAtPath:to error:nil];
            if (![files copyItemAtPath:from toPath:to error:nil]) return;
        }
    }
    bridge_cache_tag(entry);
    [[NSData data] writeToFile:
        [entry stringByAppendingPathComponent:@"compiled.ok"] atomically:YES];
}

/* Symbol indices for one procedure: oMLX query the model rather than
 * assuming 0..count-1 (qwen35_ane.mm:724-731), because a bank's procedures
 * do NOT share one symbol numbering — the identity mapping serves procedure
 * 0 and fails EVERY other one with a bare "Program Inference error"
 * (measured 2026-08-20: 200 of 252 evals dead on a 42-procedure bank).
 *
 * The selectors live on `_ANEModel`, and `_ANEInMemoryModel` is NOT a
 * subclass of it (checked: `instancesRespondToSelector:` is NO) — it OWNS
 * one, reachable through its `-model` accessor once the net is loaded. So
 * the lookup unwraps first and only then falls back to identity. */
static id bridge_inner_model(id in_memory_model) {
    if (!bridge_instance_abi_ok(in_memory_model, @selector(model), "@16@0:8"))
        return nil;
    return ((id(*)(id, SEL))objc_msgSend)(in_memory_model, @selector(model));
}

static NSArray *bridge_symbol_indices(id in_memory_model, bool want_input,
                                      uint32_t proc, uint32_t count) {
    id model = bridge_inner_model(in_memory_model) ?: in_memory_model;
    NSString *key = want_input ? @"ANEFModelInputSymbolIndexArray"
                               : @"ANEFModelOutputSymbolIndexArray";
    if (bridge_instance_abi_ok(model, @selector(procedureInfoForProcedureIndex:),
                               "@20@0:8I16")) {
        id info = ((id(*)(id, SEL, unsigned int))objc_msgSend)(
            model, @selector(procedureInfoForProcedureIndex:), proc);
        if ([info isKindOfClass:[NSDictionary class]]) {
            id indices = ((NSDictionary *)info)[key];
            if ([indices isKindOfClass:[NSArray class]] &&
                [(NSArray *)indices count] == count)
                return indices;
        }
    }
    NSMutableArray *identity = [NSMutableArray array];
    for (uint32_t i = 0; i < count; i++) [identity addObject:@(i)];
    return identity;
}

/* Whether the loaded model can answer the symbol query at all. A bank of
 * more than one procedure CANNOT be served without it — identity indices
 * make every procedure past the first fail at eval, which reads as a slow
 * offload rather than a broken one — so the create is refused by name and
 * the caller's split ladder walks down to banks of one. */
static bool bridge_has_symbol_api(id in_memory_model) {
    id model = bridge_inner_model(in_memory_model) ?: in_memory_model;
    return bridge_instance_abi_ok(
        model, @selector(procedureInfoForProcedureIndex:), "@20@0:8I16");
}

/* Whether a failed compile is one of the compiler's nondeterministic internal errors ("Couldn't do
 * topological sort", "Attention branch must have ..."): the same program compiles on a later try. */
static bool bridge_retryable(NSError *failure) {
    NSString *text = failure.description;
    return text && [text rangeOfString:@"Compiler internal error"].location != NSNotFound;
}

#define BRIDGE_COMPILE_TRIES 10
/* A bare failure ("ANECCompile() FAILED", a load with no error) can pass on a retry when several
 * builds are in flight. */
#define BRIDGE_BARE_TRIES 3

/* The models loaded now, every user's: weak, so one freed without an unload drops out too. */
static NSHashTable *bridge_resident_set(void) {
    static NSHashTable *set;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ set = [NSHashTable weakObjectsHashTable]; });
    return set;
}

static void bridge_mark_resident(id model, bool resident) {
    NSHashTable *set = bridge_resident_set();
    @synchronized (set) {
        if (resident) [set addObject:model];
        else [set removeObject:model];
    }
}

uint32_t msv_ane_resident(void) {
    NSHashTable *set = bridge_resident_set();
    @synchronized (set) {
        return (uint32_t)set.allObjects.count;
    }
}

/* Unloads `model`; it no longer counts as resident whatever the runtime answers. */
static BOOL bridge_unload(id model, NSError **failure) {
    bridge_mark_resident(model, false);
    return ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, failure);
}

/* Load `model`, again after a pause when the runtime refuses. */
static BOOL bridge_load(id model, NSDictionary *options, NSError **failure) {
    for (int attempt = 0;; attempt++) {
        *failure = nil;
        if (((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, @selector(loadWithQoS:options:error:), 21, options, failure)) {
            bridge_mark_resident(model, true);
            return YES;
        }
        if (attempt + 1 >= BRIDGE_BARE_TRIES) return NO;
        usleep(200000);
    }
}

/* Compile (or restore from the compile cache) and load the program in `descriptor` as `model`;
 * the staging directory it serves from is returned in `staging` (the framework's contract: it
 * stays for the model's life). Returns false with `error` set and nothing left on disk. */
static bool bridge_compile_load(const char *name, id model, NSData *program,
                                NSData *weights, NSDictionary *compile_options,
                                NSDictionary *options, NSString **staging, bool *cache_hit,
                                char *error, size_t error_size) {
    NSError *failure = nil;
    NSString *identifier = ((id(*)(id, SEL))objc_msgSend)(
        model, @selector(hexStringIdentifier));
    // Staging MUST stay in $TMPDIR: the compile/load runs in aned, a
    // separate daemon that cannot read this user's home directory
    // (ANECCompile() fails bare on a ~/.mlx-serve staging path —
    // measured 2026-08-17). Only the persistent cache entries live
    // under ~/.mlx-serve/ane-cache; $TMPDIR and home share the APFS
    // Data volume, so the hardlink mirror stays free.
    //
    // The staging LOCATION is the framework's contract, not ours:
    // _ANEInMemoryModel saves and compiles at $TMPDIR/<identifier>
    // exactly (moving our writes under a subdirectory fails EVERY
    // compile with a bare ANECCompile() FAILED — measured). A killed or
    // crashed server never frees its staging, and the leaked dirs
    // (8-20 GB per big model) marched the disk to 0 across restarts —
    // at which point the framework's own model save fails ("Write
    // weightsFilePath failed" in the unified log) and surfaces as a
    // bare "compile failed: ?" with silent partial layer coverage
    // (live 2026-08-18: 112 -> 63 -> 36 -> 29 programs as the orphans
    // accumulated). So each dir gets a pid MARKER file, and the first
    // create of a process reaps any marked dir whose owner is dead.
    static dispatch_once_t reap_once;
    dispatch_once(&reap_once, ^{
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *tmp = NSTemporaryDirectory();
        for (NSString *entry in [fm contentsOfDirectoryAtPath:tmp error:nil]) {
            NSString *dir = [tmp stringByAppendingPathComponent:entry];
            NSString *marker = [dir stringByAppendingPathComponent:@"msv-ane.pid"];
            NSString *owner_text = [NSString stringWithContentsOfFile:marker
                                                             encoding:NSUTF8StringEncoding
                                                                error:nil];
            if (!owner_text) continue;
            pid_t owner = (pid_t)owner_text.integerValue;
            if (owner <= 0 || owner == getpid()) continue;
            // ESRCH = the owning process is gone; EPERM = alive but
            // not ours to signal — keep those.
            if (kill(owner, 0) != 0 && errno == ESRCH)
                [fm removeItemAtPath:dir error:nil];
        }
    });
    NSString *directory = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
    NSFileManager *files = [NSFileManager defaultManager];
    bool cached = bridge_cache_restore(identifier, directory);
    if (cached) bridge_cache_tag(bridge_cache_entry(identifier));
    if (!cached) bridge_write_sources(directory, program, weights);
    [[NSString stringWithFormat:@"%d", getpid()]
        writeToFile:[directory stringByAppendingPathComponent:@"msv-ane.pid"]
         atomically:YES
           encoding:NSUTF8StringEncoding
              error:nil];
    bool loaded = cached && bridge_load(model, options, &failure);
    if (cached && !loaded) {
        failure = nil;
        bridge_write_sources(directory, program, weights);
    }
    if (!loaded) {
        bool compiled = false;
        for (int attempt = 0; attempt < BRIDGE_COMPILE_TRIES && !compiled; attempt++) {
            failure = nil;
            compiled = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, @selector(compileWithQoS:options:error:), 21, compile_options, &failure);
            if (!compiled && !bridge_retryable(failure) && attempt + 1 >= BRIDGE_BARE_TRIES) break;
        }
        if (!compiled) {
            bridge_fail(error, error_size, "ANE %s compile failed: %s", name,
                        failure ? failure.localizedDescription.UTF8String : "?");
            if (failure && failure.userInfo[NSUnderlyingErrorKey])
                bridge_fail(error, error_size, "ANE %s compile failed: %s", name,
                            [failure.userInfo[NSUnderlyingErrorKey] description].UTF8String);
            [files removeItemAtPath:directory error:nil];
            return false;
        }
        if (!bridge_load(model, options, &failure)) {
            bridge_fail(error, error_size, "ANE %s load failed: %s", name,
                        failure ? failure.localizedDescription.UTF8String : "?");
            [files removeItemAtPath:directory error:nil];
            return false;
        }
        bridge_cache_prune();
        bridge_cache_store(identifier, directory);
    }
    /* The staging weights blob and MIL text are COMPILE inputs only —
     * the warm-restore path loads AND SERVES from a mirror that never
     * had them (bridge_cache_store skips both) — so they are deleted
     * once the net is loaded, halving the cold build's staging burst
     * (the ~2x-compiled-bytes burst that ran the disk out mid-build,
     * bare "compile failed" from layer ~50 on). The COMPILED artifacts
     * must stay for the handle's life: aned demand-reads the program
     * from staging during serving, so deleting the whole directory
     * passes a single immediate eval and then fails later evals with
     * "ANEProgramProcessRequestDirect ... Program Inference error"
     * (measured, 352 failures over one 32k benchmark serve). */
    [files removeItemAtPath:[directory stringByAppendingPathComponent:@"weights"] error:nil];
    [files removeItemAtPath:[directory stringByAppendingPathComponent:@"model.mil"] error:nil];
    *staging = directory;
    *cache_hit = loaded;
    return true;
}

static id bridge_descriptor(NSData *program, NSData *weights) {
    return ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
        NSClassFromString(@"_ANEInMemoryModelDescriptor"),
        @selector(modelWithMILText:weights:optionsPlist:), program,
        @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": weights}}, nil);
}

static id bridge_model(id descriptor) {
    return ((id(*)(Class, SEL, id))objc_msgSend)(
        NSClassFromString(@"_ANEInMemoryModel"),
        @selector(inMemoryModelWithDescriptor:), descriptor);
}

msv_ane_model *msv_ane_model_create(const char *name, const char *mil,
                                  void *weight_bytes_owned, size_t weight_bytes,
                                  IOSurfaceRef *input_surfaces,
                                  uint32_t input_count, IOSurfaceRef output,
                                  uint32_t procedure_count, int ane_instance,
                                  char *error, size_t error_size) {
    if (!procedure_count) procedure_count = 1;
    if (!msv_ane_bridge_available()) {
        free(weight_bytes_owned);
        bridge_fail(error, error_size, "the Neural Engine bridge is "
                    "unavailable");
        return NULL;
    }
    msv_ane_model *handle = calloc(1, sizeof(*handle));
    if (!handle) {
        free(weight_bytes_owned);
        bridge_fail(error, error_size, "out of memory creating ANE %s", name);
        return NULL;
    }
    @autoreleasepool {
        NSData *weights = [NSData dataWithBytesNoCopy:weight_bytes_owned
                                               length:weight_bytes
                                         freeWhenDone:YES];
        NSData *program = [NSData dataWithBytes:mil length:strlen(mil)];
        Class requestClass = NSClassFromString(@"_ANERequest");
        Class surfaceClass = NSClassFromString(@"_ANEIOSurfaceObject");
        id descriptor = bridge_descriptor(program, weights);
        if (!descriptor) {
            bridge_fail(error, error_size, "ANE %s descriptor rejected", name);
            free(handle);
            return NULL;
        }
        id model = bridge_model(descriptor);
        if (!model) {
            bridge_fail(error, error_size, "ANE %s model rejected", name);
            free(handle);
            return NULL;
        }
        NSDictionary *options = bridge_options(ane_instance);
        double started = bridge_seconds();
        NSString *directory = nil;
        bool loaded = false;
        if (!bridge_compile_load(name, model, program, weights, options, options, &directory,
                                 &loaded, error, error_size)) {
            free(handle);
            return NULL;
        }
        handle->staging_directory = strdup(directory.UTF8String);
        handle->cache_hit = loaded;
        handle->compile_seconds = bridge_seconds() - started;
        NSMutableArray *inputs = [NSMutableArray array];
        for (uint32_t index = 0; index < input_count; index++)
            [inputs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                surfaceClass, @selector(objectWithIOSurface:),
                input_surfaces[index])];
        id wrapped = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            surfaceClass, @selector(objectWithIOSurface:), output);
        /* One request per procedure: a bank's procedures share the surfaces
         * but each carries its own procedureIndex. */
        if (procedure_count > 1 && !bridge_has_symbol_api(model)) {
            bridge_fail(error, error_size, "ANE %s: this framework build "
                        "exposes no per-procedure symbol indices, so a bank "
                        "of %u cannot be dispatched", name, procedure_count);
            handle->model = (__bridge_retained void *)model;
            msv_ane_model_free(handle);
            return NULL;
        }
        NSMutableArray *requests = [NSMutableArray array];
        for (uint32_t proc = 0; proc < procedure_count; proc++) {
            NSArray *in_indices =
                bridge_symbol_indices(model, true, proc, input_count);
            NSArray *out_indices =
                bridge_symbol_indices(model, false, proc, 1);
            id request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))
                          objc_msgSend)(
                requestClass,
                @selector(requestWithInputs:inputIndices:outputs:outputIndices:
                          weightsBuffer:perfStats:procedureIndex:),
                inputs, in_indices, @[wrapped], out_indices, nil, nil,
                @(proc));
            if (!request) {
                bridge_fail(error, error_size,
                            "ANE %s request rejected for procedure %u", name,
                            proc);
                handle->model = (__bridge_retained void *)model;
                msv_ane_model_free(handle);
                return NULL;
            }
            [requests addObject:request];
        }
        handle->model = (__bridge_retained void *)model;
        handle->requests = (__bridge_retained void *)requests;
        handle->options = (__bridge_retained void *)options;
    }
    return handle;
}

int msv_ane_model_eval(msv_ane_model *handle, uint32_t procedure, char *error,
                       size_t error_size) {
    if (!handle || !handle->model || !handle->requests) {
        bridge_fail(error, error_size, "the ANE model is not loaded");
        return 0;
    }
    int ok = 0;
    @autoreleasepool {
        NSArray *requests = (__bridge NSArray *)handle->requests;
        if (procedure >= requests.count) {
            bridge_fail(error, error_size, "ANE procedure %u is outside the "
                        "bank's %lu procedures", procedure,
                        (unsigned long)requests.count);
            return 0;
        }
        NSError *failure = nil;
        ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            (__bridge id)handle->model,
            @selector(evaluateWithQoS:options:request:error:), 21,
            (__bridge id)handle->options, requests[procedure],
            &failure) ? 1 : 0;
        if (!ok)
            bridge_fail(error, error_size, "ANE evaluation failed: %s",
                        failure ?
                        failure.localizedDescription.UTF8String : "?");
    }
    return ok;
}

int msv_ane_model_unload(msv_ane_model *handle, char *error, size_t error_size) {
    if (!handle || !handle->model) {
        bridge_fail(error, error_size, "no ANE model to unload");
        return 0;
    }
    @autoreleasepool {
        NSError *failure = nil;
        if (!bridge_unload((__bridge id)handle->model, &failure)) {
            bridge_fail(error, error_size, "ANE unload failed: %s",
                        failure ?
                        failure.localizedDescription.UTF8String : "?");
            return 0;
        }
    }
    return 1;
}

int msv_ane_model_reload(msv_ane_model *handle, char *error, size_t error_size) {
    if (!handle || !handle->model || !handle->staging_directory) {
        bridge_fail(error, error_size, "no ANE model to reload");
        return 0;
    }
    @autoreleasepool {
        NSString *directory = @(handle->staging_directory);
        bridge_cache_restore(directory.lastPathComponent, directory);
        NSError *failure = nil;
        if (!bridge_load((__bridge id)handle->model,
                         handle->options ? (__bridge id)handle->options : @{}, &failure)) {
            bridge_fail(error, error_size, "ANE reload failed: %s",
                        failure ?
                        failure.localizedDescription.UTF8String : "?");
            return 0;
        }
    }
    return 1;
}

void msv_ane_model_free(msv_ane_model *handle) {
    if (!handle) return;
    @autoreleasepool {
        if (handle->model) {
            id model = (__bridge_transfer id)handle->model;
            NSError *failure = nil;
            bridge_unload(model, &failure);
        }
        if (handle->requests) {
            id requests = (__bridge_transfer id)handle->requests;
            (void)requests;
        }
        if (handle->options) {
            id options = (__bridge_transfer id)handle->options;
            (void)options;
        }
        if (handle->staging_directory) {
            [[NSFileManager defaultManager]
                removeItemAtPath:@(handle->staging_directory) error:nil];
            free(handle->staging_directory);
        }
    }
    free(handle);
}

double msv_ane_model_compile_seconds(const msv_ane_model *handle) {
    return handle ? handle->compile_seconds : 0.0;
}

bool msv_ane_model_cache_hit(const msv_ane_model *handle) {
    return handle ? handle->cache_hit : false;
}

/* ── programs: several functions, several outputs, bound by name ── */

struct msv_ane_program {
    void *models;      /* NSArray of _ANEInMemoryModel, one per instance */
    void *attributes;  /* NSDictionary: the first instance's modelAttributes */
    void *options;
    char *staging_directory;
    double compile_seconds;
    bool cache_hit;
};

struct msv_ane_request {
    void *model;
    void *request;
    void *options;
};

static NSDictionary *program_attributes(msv_ane_program *p) {
    return (__bridge NSDictionary *)p->attributes;
}

static NSDictionary *program_procedure(msv_ane_program *p, uint32_t proc) {
    NSArray *procs = program_attributes(p)[@"ANEFModelDescription"][@"ANEFModelProcedures"];
    for (NSDictionary *d in procs)
        if ([d[@"ANEFModelProcedureID"] unsignedIntValue] == proc) return d;
    return proc < procs.count ? procs[proc] : nil;
}

static NSString *program_procedure_name(msv_ane_program *p, uint32_t proc) {
    NSDictionary *map = program_attributes(p)[@"ANEFModelDescription"][@"kANEFModelProcedureNameToIDMapKey"];
    for (NSString *key in map)
        if ([map[key] unsignedIntValue] == proc) return key;
    return nil;
}

/* The live I/O list of `proc` (its NetworkStatusList entry, by procedure name). */
static NSArray *program_live(msv_ane_program *p, uint32_t proc, int output) {
    NSArray *nets = program_attributes(p)[@"NetworkStatusList"];
    NSString *pname = program_procedure_name(p, proc);
    NSDictionary *net = nil;
    for (NSDictionary *n in nets)
        if (pname && [n[@"Name"] isEqualToString:pname]) net = n;
    if (!net && proc < nets.count) net = nets[proc];
    return net[output ? @"LiveOutputList" : @"LiveInputList"];
}

static NSArray *program_indices(msv_ane_program *p, uint32_t proc, int output) {
    return program_procedure(p, proc)[output ? @"ANEFModelOutputSymbolIndexArray"
                                             : @"ANEFModelInputSymbolIndexArray"];
}

/* Staging directories are named by program content, so two live programs of one text (a
 * weight-free program on two packs of one shape) share one, and aned reads it while serving: only
 * the last program to go removes it. */
static NSMutableDictionary<NSString *, NSNumber *> *bridge_staging_users(void) {
    static NSMutableDictionary *users;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ users = [NSMutableDictionary dictionary]; });
    return users;
}

static void bridge_staging_retain(const char *directory) {
    NSMutableDictionary *users = bridge_staging_users();
    @synchronized(users) {
        NSString *key = @(directory);
        users[key] = @([users[key] intValue] + 1);
    }
}

/* Whether this was the directory's last user. */
static bool bridge_staging_release(const char *directory) {
    NSMutableDictionary *users = bridge_staging_users();
    @synchronized(users) {
        NSString *key = @(directory);
        int left = [users[key] intValue] - 1;
        if (left > 0) {
            users[key] = @(left);
            return false;
        }
        [users removeObjectForKey:key];
        return true;
    }
}

msv_ane_program *msv_ane_program_create(const char *name, const char *mil,
                                        void *weights_owned, size_t weight_bytes,
                                        uint32_t instances, const uint32_t *ane_hints,
                                        char *error, size_t error_size) {
    if (!instances) instances = 1;
    if (!msv_ane_bridge_available()) {
        free(weights_owned);
        bridge_fail(error, error_size, "the Neural Engine bridge is unavailable");
        return NULL;
    }
    msv_ane_program *p = calloc(1, sizeof(*p));
    if (!p) {
        free(weights_owned);
        bridge_fail(error, error_size, "out of memory creating ANE %s", name);
        return NULL;
    }
    @autoreleasepool {
        NSData *weights = [NSData dataWithBytesNoCopy:weights_owned length:weight_bytes freeWhenDone:YES];
        NSData *program = [NSData dataWithBytes:mil length:strlen(mil)];
        id descriptor = bridge_descriptor(program, weights);
        NSMutableArray *models = [NSMutableArray array];
        NSMutableArray *options_list = [NSMutableArray array];
        double started = bridge_seconds();
        for (uint32_t i = 0; i < instances; i++) {
            NSDictionary *options = bridge_options(ane_hints ? (int)ane_hints[i] : 0);
            [options_list addObject:options];
            id model = descriptor ? bridge_model(descriptor) : nil;
            if (!model) {
                bridge_fail(error, error_size, "ANE %s model rejected", name);
                goto fail;
            }
            if (i == 0) {
                NSString *directory = nil;
                if (!bridge_compile_load(name, model, program, weights, @{}, options, &directory,
                                         &p->cache_hit, error, error_size))
                    goto fail;
                p->staging_directory = strdup(directory.UTF8String);
                bridge_staging_retain(p->staging_directory);
            } else {
                /* Same identifier, same staging directory: the second load maps the compiled
                 * program the first one made (one weight copy, its own queue). */
                NSError *failure = nil;
                if (!bridge_load(model, options, &failure)) {
                    bridge_fail(error, error_size, "ANE %s instance %u load failed: %s", name, i,
                                failure ? failure.localizedDescription.UTF8String : "?");
                    goto fail;
                }
            }
            [models addObject:model];
        }
        p->compile_seconds = bridge_seconds() - started;
        p->models = (__bridge_retained void *)models;
        p->options = (__bridge_retained void *)options_list;
        {
            id inner = bridge_inner_model(models[0]);
            NSDictionary *attrs = bridge_instance_abi_ok(
                inner, @selector(modelAttributes), "@16@0:8") ?
                ((id(*)(id, SEL))objc_msgSend)(inner, @selector(modelAttributes)) : nil;
            if (![attrs isKindOfClass:[NSDictionary class]] || !attrs[@"NetworkStatusList"]) {
                bridge_fail(error, error_size, "ANE %s: no model attributes to bind by", name);
                msv_ane_program_free(p);
                return NULL;
            }
            p->attributes = (__bridge_retained void *)attrs;
        }
        return p;
    fail:
        for (id m in models) {
            NSError *failure = nil;
            bridge_unload(m, &failure);
        }
        if (p->staging_directory) {
            if (bridge_staging_release(p->staging_directory))
                [[NSFileManager defaultManager] removeItemAtPath:@(p->staging_directory) error:nil];
            free(p->staging_directory);
        }
        free(p);
        return NULL;
    }
}

void msv_ane_program_free(msv_ane_program *p) {
    if (!p) return;
    @autoreleasepool {
        if (p->models) {
            NSArray *models = (__bridge_transfer NSArray *)p->models;
            for (id m in models) {
                NSError *failure = nil;
                bridge_unload(m, &failure);
            }
        }
        if (p->attributes) {
            id a = (__bridge_transfer id)p->attributes;
            (void)a;
        }
        if (p->options) {
            id o = (__bridge_transfer id)p->options;
            (void)o;
        }
        if (p->staging_directory) {
            if (bridge_staging_release(p->staging_directory)) {
                [[NSFileManager defaultManager] removeItemAtPath:@(p->staging_directory) error:nil];
            }
            free(p->staging_directory);
        }
    }
    free(p);
}

int msv_ane_program_procedure(msv_ane_program *p, const char *function) {
    NSDictionary *map = program_attributes(p)[@"ANEFModelDescription"][@"kANEFModelProcedureNameToIDMapKey"];
    NSNumber *id_ = map[@(function)];
    return id_ ? id_.intValue : -1;
}

uint32_t msv_ane_program_io_count(msv_ane_program *p, uint32_t proc, int output) {
    return (uint32_t)program_indices(p, proc, output).count;
}

int msv_ane_program_io(msv_ane_program *p, uint32_t proc, int output, uint32_t index,
                       msv_ane_io *out) {
    @autoreleasepool {
        NSArray *indices = program_indices(p, proc, output);
        if (index >= indices.count) return 0;
        NSArray *symbols = program_attributes(p)[@"ANEFModelDescription"]
            [output ? @"kANEFModelOutputSymbolsArrayKey" : @"kANEFModelInputSymbolsArrayKey"];
        NSString *symbol = symbols[[indices[index] unsignedIntValue]];
        NSDictionary *live = nil;
        for (NSDictionary *d in program_live(p, proc, output))
            if ([d[@"Symbol"] isEqualToString:symbol] || [d[@"Name"] isEqualToString:symbol]) live = d;
        if (!live) return 0;
        memset(out, 0, sizeof(*out));
        NSString *bare = [[symbol componentsSeparatedByString:@"@"] firstObject];
        snprintf(out->name, sizeof out->name, "%s", bare.UTF8String);
        NSString *type = live[@"Type"];
        out->dtype = [type isEqualToString:@"Float16"] ? 0 : [type isEqualToString:@"Float32"] ? 1 :
                     [type isEqualToString:@"Int8"] ? 2 : [type isEqualToString:@"UInt8"] ? 3 : 9;
        out->batches = [live[@"Batches"] unsignedIntValue];
        out->channels = [live[@"Channels"] unsignedIntValue];
        out->depth = [live[@"Depth"] unsignedIntValue];
        out->height = [live[@"Height"] unsignedIntValue];
        out->width = [live[@"Width"] unsignedIntValue];
        out->batch_stride = [live[@"BatchStride"] unsignedLongLongValue];
        out->depth_stride = [live[@"DepthStride"] unsignedLongLongValue];
        out->plane_stride = [live[@"PlaneStride"] unsignedLongLongValue];
        out->row_stride = [live[@"RowStride"] unsignedLongLongValue];
        return 1;
    }
}

msv_ane_request *msv_ane_request_create(msv_ane_program *p, uint32_t instance, uint32_t proc,
                                        IOSurfaceRef *inputs, uint32_t input_count,
                                        IOSurfaceRef *outputs, uint32_t output_count,
                                        char *error, size_t error_size) {
    @autoreleasepool {
        NSArray *models = (__bridge NSArray *)p->models;
        if (instance >= models.count) {
            bridge_fail(error, error_size, "ANE instance %u of %lu", instance, (unsigned long)models.count);
            return NULL;
        }
        NSArray *in_idx = program_indices(p, proc, 0);
        NSArray *out_idx = program_indices(p, proc, 1);
        if (in_idx.count != input_count || out_idx.count != output_count) {
            bridge_fail(error, error_size, "ANE procedure %u takes %lu inputs and %lu outputs, got %u and %u",
                        proc, (unsigned long)in_idx.count, (unsigned long)out_idx.count, input_count, output_count);
            return NULL;
        }
        Class surfaceClass = NSClassFromString(@"_ANEIOSurfaceObject");
        NSMutableArray *ins = [NSMutableArray array], *outs = [NSMutableArray array];
        for (uint32_t i = 0; i < input_count; i++)
            [ins addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(surfaceClass, @selector(objectWithIOSurface:), inputs[i])];
        for (uint32_t i = 0; i < output_count; i++)
            [outs addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(surfaceClass, @selector(objectWithIOSurface:), outputs[i])];
        id request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            NSClassFromString(@"_ANERequest"),
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            ins, in_idx, outs, out_idx, nil, nil, @(proc));
        if (!request) {
            bridge_fail(error, error_size, "ANE request rejected for procedure %u", proc);
            return NULL;
        }
        msv_ane_request *r = calloc(1, sizeof(*r));
        if (!r) return NULL;
        r->model = (__bridge_retained void *)models[instance];
        r->request = (__bridge_retained void *)request;
        r->options = (__bridge_retained void *)((__bridge NSArray *)p->options)[instance];
        return r;
    }
}

int msv_ane_request_eval(msv_ane_request *r, char *error, size_t error_size) {
    int ok = 0;
    @autoreleasepool {
        NSError *failure = nil;
        ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            (__bridge id)r->model, @selector(evaluateWithQoS:options:request:error:), 21,
            (__bridge id)r->options, (__bridge id)r->request, &failure) ? 1 : 0;
        if (!ok)
            bridge_fail(error, error_size, "ANE evaluation failed: %s",
                        failure ? failure.localizedDescription.UTF8String : "?");
    }
    return ok;
}

void msv_ane_request_free(msv_ane_request *r) {
    if (!r) return;
    @autoreleasepool {
        id m = (__bridge_transfer id)r->model;
        id q = (__bridge_transfer id)r->request;
        id o = (__bridge_transfer id)r->options;
        (void)m;
        (void)q;
        (void)o;
    }
    free(r);
}

double msv_ane_program_compile_seconds(const msv_ane_program *p) {
    return p ? p->compile_seconds : 0.0;
}

bool msv_ane_program_cache_hit(const msv_ane_program *p) {
    return p ? p->cache_hit : false;
}
