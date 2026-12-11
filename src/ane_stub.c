// Linux stubs for the ANE prefill-MLP offload C ABI (lib/ane/ane_mlp.h).
//
// The real implementations are ARC Objective-C against the private Apple
// Neural Engine framework — macOS-only. Linux compiles this file instead
// (see build.zig addLinuxServe); every entry point reports "unavailable"
// so ane.zig's `available()` gate is false and no other path is reached.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#if !defined(_WIN32) && !defined(__APPLE__)
#include <netdb.h>
#include <sys/socket.h>
#endif

typedef struct MsvAneMlp MsvAneMlp;
typedef struct MsvAneBank MsvAneBank;
typedef struct MsvAnePlane MsvAnePlane;

int msv_ane_available(void) { return 0; }
uint64_t msv_ane_internal_free_disk(void) { return 0; }
void msv_ane_cache_lineage(const char *group, const char *variant) {
    (void)group;
    (void)variant;
}
void msv_ane_cache_variant(const char *group, char *out, int out_len) {
    (void)group;
    (void)out;
    (void)out_len;
}
void msv_ane_cache_prune(void) {}
void msv_ane_cache_sweep(void) {}

// lib/ane/ane_bridge.h's LM engine programs (src/engines/ane/rt.zig).
typedef struct msv_ane_program msv_ane_program;
typedef struct msv_ane_request msv_ane_request;
int msv_ane_bridge_available(void) { return 0; }
int msv_ane_abi_check(const char *cls, _Bool is_meta, const char *selector,
                      const char *expected_encoding) {
    (void)cls; (void)is_meta; (void)selector; (void)expected_encoding;
    return 0;
}
uint32_t msv_ane_resident(void) { return 0; }
void *msv_ane_bridge_surface(size_t bytes) {
    (void)bytes;
    return NULL;
}
msv_ane_program *msv_ane_program_create(const char *name, const char *mil, void *weights,
                                        size_t weight_bytes, uint32_t instances,
                                        const uint32_t *ane_hints, char *error, size_t error_size) {
    (void)name; (void)mil; (void)weights; (void)weight_bytes; (void)instances; (void)ane_hints;
    if (error != NULL && error_size > 0)
        snprintf(error, error_size, "ANE unavailable on this platform");
    return NULL;
}
void msv_ane_program_free(msv_ane_program *program) { (void)program; }
int msv_ane_program_procedure(msv_ane_program *program, const char *function) {
    (void)program; (void)function;
    return -1;
}
uint32_t msv_ane_program_io_count(msv_ane_program *program, uint32_t procedure, int output) {
    (void)program; (void)procedure; (void)output;
    return 0;
}
int msv_ane_program_io(msv_ane_program *program, uint32_t procedure, int output,
                       uint32_t index, void *out) {
    (void)program; (void)procedure; (void)output; (void)index; (void)out;
    return -1;
}
msv_ane_request *msv_ane_request_create(msv_ane_program *program, uint32_t instance,
                                        uint32_t procedure, void *const *inputs, uint32_t n_in,
                                        void *const *outputs, uint32_t n_out,
                                        char *error, size_t error_size) {
    (void)program; (void)instance; (void)procedure; (void)inputs; (void)n_in;
    (void)outputs; (void)n_out;
    if (error != NULL && error_size > 0)
        snprintf(error, error_size, "ANE unavailable on this platform");
    return NULL;
}
int msv_ane_request_eval(msv_ane_request *request, char *error, size_t error_size) {
    (void)request;
    if (error != NULL && error_size > 0)
        snprintf(error, error_size, "ANE unavailable on this platform");
    return -1;
}
void msv_ane_request_free(msv_ane_request *request) { (void)request; }
double msv_ane_program_compile_seconds(const msv_ane_program *program) {
    (void)program;
    return 0;
}
_Bool msv_ane_program_cache_hit(const msv_ane_program *program) {
    (void)program;
    return 0;
}

MsvAnePlane *msv_ane_plane_create(size_t bytes) {
    (void)bytes;
    return NULL;
}
void msv_ane_plane_free(MsvAnePlane *p) { (void)p; }
uint16_t *msv_ane_plane_base(MsvAnePlane *p) {
    (void)p;
    return NULL;
}

MsvAneBank *msv_ane_bank_create(void) { return NULL; }
void msv_ane_bank_free(MsvAneBank *b) { (void)b; }
uint32_t msv_ane_bank_count(const MsvAneBank *b) {
    (void)b;
    return 0;
}
uint64_t msv_ane_bank_bytes(const MsvAneBank *b) {
    (void)b;
    return 0;
}
int msv_ane_bank_add_mlp(MsvAneBank *b, uint32_t hidden, uint32_t ffn,
                         uint32_t rows, const int8_t *gate_q,
                         const float *gate_s, const int8_t *up_q,
                         const float *up_s, const int8_t *down_q,
                         const float *down_s, float limit, char *err,
                         size_t err_size) {
    (void)b; (void)hidden; (void)ffn; (void)rows; (void)gate_q; (void)gate_s;
    (void)up_q; (void)up_s; (void)down_q; (void)down_s; (void)limit;
    if (err != NULL && err_size > 0)
        snprintf(err, err_size, "ANE unavailable on Linux");
    return -1;
}
int msv_ane_bank_add_gdn(MsvAneBank *b, uint32_t hidden, uint32_t qkv_out,
                         uint32_t z_out, uint32_t rows, const int8_t *qkv_q,
                         const float *qkv_s, const int8_t *z_q,
                         const float *z_s, char *err, size_t err_size) {
    (void)b; (void)hidden; (void)qkv_out; (void)z_out; (void)rows;
    (void)qkv_q; (void)qkv_s; (void)z_q; (void)z_s;
    if (err != NULL && err_size > 0)
        snprintf(err, err_size, "ANE unavailable on Linux");
    return -1;
}
MsvAneMlp *msv_ane_bank_finish(MsvAneBank *b, const char *name,
                               int ane_instance, MsvAnePlane *input_plane,
                               MsvAnePlane *output_plane, char *err,
                               size_t err_size) {
    (void)b; (void)name; (void)ane_instance; (void)input_plane;
    (void)output_plane;
    if (err != NULL && err_size > 0)
        snprintf(err, err_size, "ANE unavailable on Linux");
    return NULL;
}

void msv_ane_mlp_free(MsvAneMlp *m) { (void)m; }
uint16_t *msv_ane_mlp_input(MsvAneMlp *m) {
    (void)m;
    return NULL;
}
uint16_t *msv_ane_mlp_output(MsvAneMlp *m) {
    (void)m;
    return NULL;
}
int msv_ane_mlp_eval(MsvAneMlp *m, uint32_t procedure, char *err,
                     size_t err_size) {
    (void)m; (void)procedure;
    if (err != NULL && err_size > 0)
        snprintf(err, err_size, "ANE unavailable on Linux");
    return -1;
}
double msv_ane_mlp_compile_seconds(const MsvAneMlp *m) {
    (void)m;
    return 0.0;
}
int msv_ane_mlp_cache_hit(const MsvAneMlp *m) {
    (void)m;
    return 0;
}

// kv_disk_cache.zig's "what would a write actually get" probe (ANE bridge on
// macOS: purgeable space released on demand). 0 = "no better estimate", which
// makes volumeSpace() fall back to statfs' f_bavail — the correct Linux answer.
uint64_t msv_volume_free_for_use(const char *path) {
    (void)path;
    return 0;
}

#if !defined(_WIN32) && !defined(__APPLE__)
// Avahi's libdns_sd compat layer (Linux Bonjour) does not implement
// DNSServiceGetAddrInfo, so resolve the peer's host with getaddrinfo (nss-mdns /
// systemd-resolved answer .local) and deliver every IPv4 answer synchronously:
// *ref stays NULL and lan.zig's pump sees the reply already done. The call blocks
// the LAN thread for the resolver's own timeout, not pumpUntil's deadline.
typedef void (*mlxserve_addr_reply)(void *ref, unsigned int flags, unsigned int interface, int err,
                                     const char *hostname, const struct sockaddr *address,
                                     unsigned int ttl, void *ctx);
int DNSServiceGetAddrInfo(void **ref, unsigned int flags, unsigned int interface,
                          unsigned int protocol, const char *hostname,
                          void *cb, void *ctx) {
    (void)flags; (void)interface; (void)protocol;
    if (ref != NULL)
        *ref = NULL;
    struct addrinfo hints = { .ai_family = AF_INET, .ai_socktype = SOCK_STREAM };
    struct addrinfo *res = NULL;
    if (getaddrinfo(hostname, NULL, &hints, &res) != 0)
        return -65554; /* kDNSServiceErr_NoSuchRecord */
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next)
        ((mlxserve_addr_reply)cb)(NULL, ai->ai_next ? 0x1u /* MoreComing */ : 0u, 0, 0,
                                  hostname, ai->ai_addr, 0, ctx);
    freeaddrinfo(res);
    return 0;
}
#endif
