#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <inttypes.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/file.h>
#include "core.h"
#include "backend/cpu/cpu.h"
#ifdef GPU_BUILD
#include "backend/gpu/gpu.h"
#endif
#ifdef METAL_BUILD
#include "backend/metal/metal.h"
#include "backend/metal/metal_op.h"
#endif
#include "pthreads.h"
#include "mm.h"
#include "slog.h"
#include <math.h>
#include "utils.h"
#include "model/model.h"

#define GGUF_MAGIC              0x46554747u /* "GGUF", little endian. */
#define GGUF_VALID_VERSION      3           /* GGUF valid version, only support 3. */
#define GGUF_MAX_DIMS           8           /* GGUF max dims. */
#define GGUF_DEFAULT_ALIGNMENT  32          /* GGUF default alignment. */

typedef enum {
    GGUF_VALUE_UINT8   = 0,
    GGUF_VALUE_INT8    = 1,
    GGUF_VALUE_UINT16  = 2,
    GGUF_VALUE_INT16   = 3,
    GGUF_VALUE_UINT32  = 4,
    GGUF_VALUE_INT32   = 5,
    GGUF_VALUE_FLOAT32 = 6,
    GGUF_VALUE_BOOL    = 7,
    GGUF_VALUE_STRING  = 8,
    GGUF_VALUE_ARRAY   = 9,
    GGUF_VALUE_UINT64  = 10,
    GGUF_VALUE_INT64   = 11,
    GGUF_VALUE_FLOAT64 = 12,
} GGUFValueType;

typedef struct {
    const char *name;
    u32 block_elems;
    u32 block_bytes;
} GGUFTypeInfo;

static const GGUFTypeInfo gguf_types[] = {
    [0]  = {"f32",      1,   4},
    [1]  = {"f16",      1,   2},
    [2]  = {"q4_0",    32,  18},
    [3]  = {"q4_1",    32,  20},
    [6]  = {"q5_0",    32,  22},
    [7]  = {"q5_1",    32,  24},
    [8]  = {"q8_0",    32,  34},
    [9]  = {"q8_1",    32,  40},
    [10] = {"q2_k",   256,  84},
    [11] = {"q3_k",   256, 110},
    [12] = {"q4_k",   256, 144},
    [13] = {"q5_k",   256, 176},
    [14] = {"q6_k",   256, 210},
    [15] = {"q8_k",   256, 292},
    [16] = {"iq2_xxs",256,  66},
    [17] = {"iq2_xs", 256,  74},
    [18] = {"iq3_xxs",256,  98},
    [19] = {"iq1_s",  256, 110},
    [20] = {"iq4_nl",  32,  18},
    [21] = {"iq3_s",  256, 110},
    [22] = {"iq2_s",  256,  82},
    [23] = {"iq4_xs", 256, 136},
    [24] = {"i8",       1,   1},
    [25] = {"i16",      1,   2},
    [26] = {"i32",      1,   4},
    [27] = {"i64",      1,   8},
    [28] = {"f64",      1,   8},
    [29] = {"iq1_m",  256,  56},
    [30] = {"bf16",     1,   2},
    [40] = {"nvfp4",   64,  36},
};

/* Read a single f32/f16/bf16/quantised weight from a GGUF tensor at index i.
 * Supports all GGUF v3 types. Delegates to gguf_dequant() for per-type
 * unpacking. */
float tensor_get_f32(TensorInfo *ti, u64 i) {
    if (i >= ti->n_element) {
        char name[128];
        snprintf(name, sizeof(name), "%.*s",
                 ti->key.len < 127 ? ti->key.len : 127, ti->key.content);
        slog(WARN, "tensor_get_f32 OOB: tensor='%s' n_element=%llu "
             "index=%llu type=%u ndim=%u",
             name, (unsigned long long)ti->n_element,
             (unsigned long long)i, ti->type, ti->ndim);
        if (ti->ndim > 0) {
            slog(WARN, "  dims: [%llu%s%s",
                 (unsigned long long)ti->dim[0],
                 ti->ndim > 1 ? "," : "]",
                 ti->ndim > 1 ? "" : "");
            for (u32 d = 1; d < ti->ndim && d < 8; d++)
                slog(WARN, "         %llu%s",
                     (unsigned long long)ti->dim[d],
                     d + 1 < ti->ndim ? "," : "]");
        }
        slog(ERROR, "Fatal: out-of-bounds tensor access");
    }
    return gguf_dequant(ti, i);
}

/* Batch version of tensor_get_f32: dequantises nb contiguous elements
 * starting at i0 into out[0..nb-1].  Uses NEON SIMD for full blocks. */
void tensor_get_f32_batch(TensorInfo *ti, u64 i0, u64 nb, float *out) {
    if (i0 + nb > ti->n_element || nb == 0) {
        char name[128];
        snprintf(name, sizeof(name), "%.*s", ti->key.len < 127 ? ti->key.len : 127, ti->key.content);
        slog(WARN, "tensor_get_f32_batch OOB: tensor='%s' n_element=%llu "
             "range=[%llu,%llu) type=%u",
             name, (unsigned long long)ti->n_element,
             (unsigned long long)i0, (unsigned long long)(i0 + nb), ti->type);
        if (ti->ndim > 0) {
            slog(WARN, "  dims: [%llu%s%s",
                 (unsigned long long)ti->dim[0],
                 ti->ndim > 1 ? "," : "]",
                 ti->ndim > 1 ? "" : "");
            for (u32 d = 1; d < ti->ndim && d < 8; d++)
                slog(WARN, "         %llu%s",
                     (unsigned long long)ti->dim[d],
                     d + 1 < ti->ndim ? "," : "]");
        }
        slog(ERROR, "Fatal: out-of-bounds batch tensor access");
    }
    gguf_dequant_batch(ti, i0, nb, out);
}

/* Return the other dimension of a 2-D tensor when one equals `known`. */
u32 tensor_other_dim(TensorInfo *ti, u32 known) {
    if (!ti || ti->ndim < 2) return 0;
    u64 d0 = (u64)ti->dim[0], d1 = (u64)ti->dim[1];
    if (d0 == known) return d1 > UINT32_MAX ? 0 : (u32)d1;
    if (d1 == known) return d0 > UINT32_MAX ? 0 : (u32)d0;
    return 0;
}

/* Byte cursor over the mmap'd model file: sequential, bounds-checked
 * reader.  base = mapped bytes, size = file size, post = current
 * read offset, error = first failure message (empty until an error). */
typedef struct {
    u8 *base;
    u64 size;
    u64 post;
    char error[125];
} Cursor;

/* fd of the held instance lock file (-1 when not locked). */
static int global_lock_fd = -1;

/* Create a cursor positioned at byte offset post. */
static Cursor cursor_at(u8 *base, u64 size, u64 post) {
    Cursor c = {
        .base = base,
        .size = size,
        .post = post,
        .error = {0}
    };
    return c;
}

/* Record the first error message (with the byte offset at failure).
 * Later calls are ignored so the earliest error is preserved. */
static void cursor_error(Cursor *c, const char *msg) {
    if (c->error[0] == '\0') {
        snprintf(c->error,  sizeof(c->error), "%s at byte %" PRIu64, msg, c->post);
    }
}

/* Bounds check: can n bytes be read from c->post without passing
 * the end of the mapped file? */
static bool cursor_has(Cursor *c, u64 n) {
    if (n > c->size || c->post + n > c->size) {
        cursor_error(c, "Truncated GGUF file");
        return false;
    }
    return true;
}

/* Advance the cursor by n bytes (bounds-checked). */
static bool cursor_skip(Cursor *c, u64 n) {
    if (!cursor_has(c, n)) return false;
    c->post += n;
    return true;
}

/* Read n bytes into dest and advance the cursor (bounds-checked). */
static bool cursor_read(Cursor *c, void *dest, u64 n) {
    if (!cursor_has(c, n)) return false;
    memcpy(dest, c->base + c->post, (size_t)n);
    c->post += n;
    return true;
}

/* Typed single-value reads (host byte order matches the little-endian
 * GGUF on-disk layout). */
static bool cursor_i32(Cursor *c, i32 *v) {
    return cursor_read(c, v, sizeof(*v));
}

static bool cursor_u32(Cursor *c, u32 *v) {
    return cursor_read(c, v, sizeof(*v));
}

static bool cursor_float(Cursor *c, float *v) {
    return cursor_read(c, v, sizeof(*v));
}

static bool cursor_u64(Cursor *c, u64 *v) {
    return cursor_read(c, v, sizeof(*v));
}

/* Read a length-prefixed GGUF string into a Key.  content points
 * directly into the mmap'd bytes (no copy), valid while mapped. */
static bool cursor_key(Cursor *c, Key *k) {
    u64 len;
    if (!cursor_u64(c, &len)) return false;
    if (!cursor_has(c, len)) return false;
    k->content = (char *)(c->base + c->post);
    k->len = len;
    c->post += len;
    return true;
}

/* Skip a metadata value of the given GGUF type without reading it,
 * recursing into arrays.  depth guards against pathological nesting. */
static bool cursor_skip_value(Cursor *c, GGUFValueType type, int depth) {
    if (depth > GGUF_MAX_DIMS) {
        cursor_error(c, "Metadata array nesting is too deep");
        return false;
    }

    switch (type) {
        case GGUF_VALUE_UINT8: case GGUF_VALUE_INT8: case GGUF_VALUE_BOOL:
            return cursor_skip(c, 1);
        case GGUF_VALUE_UINT16: case GGUF_VALUE_INT16:
            return cursor_skip(c, 2);
        case GGUF_VALUE_UINT32: case GGUF_VALUE_INT32: case GGUF_VALUE_FLOAT32:
            return cursor_skip(c, 4);
        case GGUF_VALUE_UINT64: case GGUF_VALUE_INT64: case GGUF_VALUE_FLOAT64:
            return cursor_skip(c, 8);
        case GGUF_VALUE_STRING: {
            Key ignore;
            return cursor_key(c, &ignore);
        }
        case GGUF_VALUE_ARRAY: {
            u32 item_type;
            u64 len;
            
            if (!cursor_u32(c, &item_type)) return false;
            if (!cursor_u64(c, &len)) return false;
            for (u64 i = 0; i < len; i++) {
                if (!cursor_skip_value(c, item_type, depth + 1)) return false;
            }

            return true;
        }
        default:
            cursor_error(c, "Unknown GGUF metadata type");
            return false;
    }
}

/* Open-addressing hash table (power-of-two capacity) mapping token
 * pieces / merge strings to their IDs / ranks. */
static void tokenizer_table_init(TokenizerTable *table, u64 expected) {
    table->cap = next_pow2(expected * 2 + 16);
    table->used = 0;
    table->entry = scalloc(table->cap, sizeof(table->entry[0]));
}

/* Free a tokenizer hash table. */
static void tokenizer_table_free(TokenizerTable *table) {
    if (table) {
        sfree(table->entry);
        memset(table, 0, sizeof(*table));
    }
}

/* Insert or update key -> value, probing linearly on hash conflict. */
static void tokenizer_table_put(TokenizerTable *table, Key key, i32 value) {
    u64 mask = table->cap - 1;
    u64 hash = hash_bytes(key.content, key.len);
    u64 i = hash & mask;
    
    while (table->entry[i].used) {
        if (key_eq(table->entry[i].key, key)) {
            table->entry[i].value = value;
            return;
        }
        i = (i + 1) & mask;
    }
    
    table->entry[i].used = true;
    table->entry[i].key = key;
    table->entry[i].value = value;
    table->used++;
}

/* Look up key; on a hit set *value and return true. */
static bool tokenizer_table_get(TokenizerTable *table, Key key, i32 *value) {
    if (table->cap == 0) return false;

    u64 mask = table->cap - 1;
    u64 hash = hash_bytes(key.content, key.len);
    u64 i = hash & mask;

    while (table->entry[i].used) {
        if (key_eq(table->entry[i].key, key)) {
            *value = table->entry[i].value;
            return true;
        }
        i = (i + 1) & mask;
    }
    return false;
}


/* Human-readable name of a GGUF metadata value type (model summary). */
static const char *gguf_value_type_name(u32 type) {
    switch (type) {
        case GGUF_VALUE_UINT8:   return "u8";
        case GGUF_VALUE_INT8:    return "i8";
        case GGUF_VALUE_UINT16:  return "u16";
        case GGUF_VALUE_INT16:   return "i16";
        case GGUF_VALUE_UINT32:  return "u32";
        case GGUF_VALUE_INT32:   return "i32";
        case GGUF_VALUE_FLOAT32: return "f32";
        case GGUF_VALUE_BOOL:    return "bool";
        case GGUF_VALUE_STRING:  return "string";
        case GGUF_VALUE_UINT64:  return "u64";
        case GGUF_VALUE_INT64:   return "i64";
        case GGUF_VALUE_FLOAT64: return "f64";
        default:                 return "unknown";
    }
}

/* Fallback metadata key prefix for an architecture.  When the model
 * stores its own arch name (e.g. "qwen35") that is preferred. */
static const char *arch_key_prefix(ModelArch arch) {
    switch (arch) {
        case ARCH_LLAMA:     return "llama";
        case ARCH_QWEN2:     return "qwen2";
        case ARCH_QWEN3:     return "qwen3";
        case ARCH_QWEN4EXP:  return "qwen4";
        case ARCH_DEEPSEEK:  return "deepseek2";
        case ARCH_FALCON:    return "falcon";
        case ARCH_FALCON_H1: return "falcon-h1";
        case ARCH_GEMMA3:    return "gemma3";
        case ARCH_INKLING2:  return "inkling2";
        default:             return "llama";
    }
}

/* GGUF type-info lookup by type ID; NULL for unknown types. */
static const GGUFTypeInfo *tensor_type(u32 type) {
    u32 n = sizeof(gguf_types) / sizeof(gguf_types[0]);
    if (type >= n || gguf_types[type].name == NULL) return NULL;
    else return &gguf_types[type];
}

/* Storage size in bytes for n_element elements of `type`, rounded up
 * to whole blocks (e.g. 256 elements per K-quant block). */
static bool tensor_bytes(u32 type, u64 n_element, u64 *bytes) {
    const GGUFTypeInfo *info = tensor_type(type);
    if (info == NULL || info->block_elems == 0) return false;
    u64 blocks = (n_element + info->block_elems - 1) / info->block_elems;
    if (blocks > UINT64_MAX / info->block_bytes) return false;
    *bytes = blocks * info->block_bytes;
    return true;
}

/* Release the instance lock file (registered via atexit). */
static void release_instance_lock(void) {
    if (global_lock_fd >= 0) {
        close(global_lock_fd);
        global_lock_fd = -1;
    }
}

/* Single-instance guard: take an exclusive flock on a lock file
 * (path from TINY_LLAMA_LOCK, default /tmp/tiny_llama.lock) and
 * write this process's PID into it.  Refuses to start if another
 * tiny_llama process already holds the lock. */
static void acquire_instance_lock(void) {
    const char *path = getenv("TINY_LLAMA_LOCK");
    if (!path || !path[0]) path = "/tmp/tiny_llama.lock";

    const int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) slog_errno("Fail to open lock file");
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK) {
            char buf[64];
            ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
            long owner = -1;
            if (n > 0) {
                buf[n] = '\0';
                owner = parse_long(buf);
            }
            close(fd);
            if (owner > 0) {
                slog(ERROR, "Found another tiny_llama process is already running (pid %ld); refusing to start.", owner);
            } else {
                slog(ERROR, "Found another tiny_llama process is already running; refusing to start.");
            }
        }

        close(fd);
        slog_errno("Failed to lock %s", path);
    }

    if (ftruncate(fd, 0) != 0) {
        close(fd);
        slog_errno("Failed to truncated lock file:", path);
    }

    (void)dprintf(fd, "%ld", (long)getpid());
    global_lock_fd = fd;
    atexit(release_instance_lock);
}

/* Find a metadata KV by key name, or NULL. */
static KV *model_find_kv(Model *m, char *s) {
    for (u64 i = 0; i < m->n_kv; i++) {
        if (key_streq(m->kv[i].key, s)) return &m->kv[i];
    }
    return NULL;
}

/* Read a string-typed metadata value into a Key (mmap-backed). */
static bool model_get_key(Model *m, char *s, Key *out) {
    KV *kv = model_find_kv(m, s);
    if (!kv || kv->type != GGUF_VALUE_STRING) return false;
    Cursor c = cursor_at(m->map, m->size, kv->value_pos);
    return cursor_key(&c, out);
}

/* Read an array-typed metadata value header (item type + count);
 * out->data_pos points at the first element. */
static bool model_get_array(Model *m, char *s, ArrayRef *out) {
    KV *kv = model_find_kv(m, s);
    if (!kv || kv->type != GGUF_VALUE_ARRAY) return false;
    Cursor c = cursor_at(m->map, m->size, kv->value_pos);
    if (!cursor_u32(&c, &out->type)) return false;
    if (!cursor_u64(&c, &out->len)) return false;
    out->data_pos = c.post;
    return true;
}

/* Read a u32-typed metadata value (GGUF stores ints as u32). */
bool model_get_i32(Model *m, const char *key, i32 *out) {
    KV *kv = model_find_kv(m, (char *)key);
    if (!kv || kv->type != GGUF_VALUE_UINT32) return false;
    Cursor c = cursor_at(m->map, m->size, kv->value_pos);
    return cursor_i32(&c, out);
}

/* Read one element of an integer array metadata value (u8/i8/u32/i32/bool).
 * Used by architectures that store per-layer head counts or flags as arrays. */
bool model_get_i32_at(Model *m, const char *key, u32 idx, i32 *out) {
    ArrayRef a;
    if (!model_get_array(m, (char *)key, &a)) return false;
    if (idx >= a.len) return false;

    Cursor c = cursor_at(m->map, m->size, a.data_pos);
    for (u32 i = 0; i <= idx; i++) {
        i32 v;
        switch (a.type) {
            case GGUF_VALUE_UINT8:
            case GGUF_VALUE_INT8:
            case GGUF_VALUE_BOOL: {
                u8 x;
                if (!cursor_read(&c, &x, 1)) return false;
                v = (i32)x;
                break;
            }
            case GGUF_VALUE_UINT16:
            case GGUF_VALUE_INT16: {
                u16 x;
                if (!cursor_read(&c, &x, 2)) return false;
                v = (i32)x;
                break;
            }
            case GGUF_VALUE_UINT32:
            case GGUF_VALUE_INT32: {
                i32 x;
                if (!cursor_i32(&c, &x)) return false;
                v = x;
                break;
            }
            default:
                return false;
        }
        if (i == idx) { *out = v; return true; }
    }
    return false;
}

/* Read one element of an integer array metadata value as u64
 * (u8/i8/u16/i16/u32/i32/u64/i64/bool).  Used for 64-bit PLE tables. */
bool model_get_u64_at(Model *m, const char *key, u32 idx, u64 *out) {
    ArrayRef a;
    if (!model_get_array(m, (char *)key, &a)) return false;
    if (idx >= a.len) return false;

    Cursor c = cursor_at(m->map, m->size, a.data_pos);
    for (u32 i = 0; i <= idx; i++) {
        u64 v;
        switch (a.type) {
            case GGUF_VALUE_UINT8:
            case GGUF_VALUE_BOOL: {
                u8 x;
                if (!cursor_read(&c, &x, 1)) return false;
                v = x;
                break;
            }
            case GGUF_VALUE_INT8: {
                i8 x;
                if (!cursor_read(&c, &x, 1)) return false;
                v = (u64)(i64)x;
                break;
            }
            case GGUF_VALUE_UINT16: {
                u16 x;
                if (!cursor_read(&c, &x, 2)) return false;
                v = x;
                break;
            }
            case GGUF_VALUE_INT16: {
                i16 x;
                if (!cursor_read(&c, &x, 2)) return false;
                v = (u64)(i64)x;
                break;
            }
            case GGUF_VALUE_UINT32: {
                u32 x;
                if (!cursor_read(&c, &x, 4)) return false;
                v = x;
                break;
            }
            case GGUF_VALUE_INT32: {
                i32 x;
                if (!cursor_i32(&c, &x)) return false;
                v = (u64)(i64)x;
                break;
            }
            case GGUF_VALUE_UINT64:
            case GGUF_VALUE_INT64: {
                u64 x;
                if (!cursor_read(&c, &x, 8)) return false;
                v = x;
                break;
            }
            default:
                return false;
        }
        if (i == idx) { *out = v; return true; }
    }
    return false;
}

/* Read an f32-typed metadata value. */
bool model_get_f32(Model *m, const char *key, float *out) {
    KV *kv = model_find_kv(m, (char *)key);
    if (!kv || kv->type != GGUF_VALUE_FLOAT32) return false;
    Cursor c = cursor_at(m->map, m->size, kv->value_pos);
    return cursor_float(&c, out);
}

/* Build the candidate keys for an arch-prefixed metadata suffix. */
static int model_arch_keys(Model *m, const char *suffix, char keys[2][160]) {
    int n = 0;
    const char *gpfx = arch_key_prefix(m->arch);
    const char *pfx  = m->arch_name[0] ? m->arch_name : gpfx;
    int len = snprintf(keys[n], 160, "%s.%s", pfx, suffix);
    if (len > 0 && len < 160) n++;
    if (strcmp(pfx, gpfx) != 0) {
        len = snprintf(keys[n], 160, "%s.%s", gpfx, suffix);
        if (len > 0 && len < 160) n++;
    }
    return n;
}

bool model_get_arch_i32(Model *m, const char *suffix, i32 *out) {
    char keys[2][160];
    int n = model_arch_keys(m, suffix, keys);
    for (int i = 0; i < n; i++)
        if (model_get_i32(m, keys[i], out)) return true;
    return false;
}

bool model_get_arch_i32_at(Model *m, const char *suffix, u32 idx, i32 *out) {
    char keys[2][160];
    int n = model_arch_keys(m, suffix, keys);
    for (int i = 0; i < n; i++)
        if (model_get_i32_at(m, keys[i], idx, out)) return true;
    return false;
}

bool model_get_arch_u64_at(Model *m, const char *suffix, u32 idx, u64 *out) {
    char keys[2][160];
    int n = model_arch_keys(m, suffix, keys);
    for (int i = 0; i < n; i++)
        if (model_get_u64_at(m, keys[i], idx, out)) return true;
    return false;
}

bool model_get_arch_f32(Model *m, const char *suffix, float *out) {
    char keys[2][160];
    int n = model_arch_keys(m, suffix, keys);
    for (int i = 0; i < n; i++)
        if (model_get_f32(m, keys[i], out)) return true;
    return false;
}

u32 model_get_arch_u32(Model *m, const char *suffix, u32 def) {
    i32 v;
    if (model_get_arch_i32(m, suffix, &v) && v > 0) return (u32)v;
    return def;
}

/* Detect the architecture from "general.architecture" and remember
 * the arch name string (e.g. "qwen35") for metadata key lookups. */
static ModelArch model_detect_arch(Model *m) {
    Key arch_name;
    if (!model_get_key(m, "general.architecture", &arch_name)) return ARCH_UNKNOWN;
    /* Store the architecture name for metadata key lookups. */
    u32 n = arch_name.len < sizeof(m->arch_name) - 1 ? arch_name.len : (u32)sizeof(m->arch_name) - 1;
    memcpy(m->arch_name, arch_name.content, n);
    m->arch_name[n] = '\0';
    if (key_streq(arch_name, "llama"))     return ARCH_LLAMA;
    if (key_streq(arch_name, "qwen2"))     return ARCH_QWEN2;
    if (key_streq(arch_name, "qwen35"))    return ARCH_QWEN3;
    if (key_streq(arch_name, "qwen4exp"))  return ARCH_QWEN4EXP;
    if (key_streq(arch_name, "deepseek2")) return ARCH_DEEPSEEK;
    if (key_streq(arch_name, "falcon"))    return ARCH_FALCON;
    if (key_streq(arch_name, "falcon-h1")) return ARCH_FALCON_H1;
    if (key_streq(arch_name, "gemma3"))    return ARCH_GEMMA3;
    if (key_streq(arch_name, "inkling2") ||
        key_streq(arch_name, "inkling2_loop")) return ARCH_INKLING2;
    slog(ERROR, "Unknown architecture: %s, can't to support.", get_key_name(arch_name));
    return ARCH_UNKNOWN;
}

/* Find a tensor by name, or NULL. */
TensorInfo *model_find_tensor(Model *m, const char *name) {
    for (u64 i = 0; i < m->n_tensor; i++) {
        if (key_streq(m->tensor[i].key, (char *)name))
            return &m->tensor[i];
    }
    return NULL;
}

/* Count layers: scan tensor names of the form "blk.{N}...." and
 * return the maximum N + 1. */
static u32 model_count_layers(Model *m) {
    u32 max_n = 0;
    for (u64 i = 0; i < m->n_tensor; i++) {
        Key *k = &m->tensor[i].key;
        if (k->len < 5 || memcmp(k->content, "blk.", 4) != 0) continue;
        u32 n = 0;
        u32 j;
        for (j = 4; j < k->len && k->content[j] >= '0' && k->content[j] <= '9'; j++)
            n = n * 10 + (u32)(k->content[j] - '0');
        if (j > 4 && j < k->len && k->content[j] == '.' && n >= max_n)
            max_n = n;
    }
    return max_n + 1;
}

/* Parse the metadata (KV) section into an array of KV entries; also
 * records the file alignment from "general.alignment" if present. */
KV *kv_load(Model *m, Cursor *c) {
    KV *kv = scalloc(m->n_kv, sizeof(m->kv[0]));
    m->alignment = GGUF_DEFAULT_ALIGNMENT;

    for (u64 i = 0; i < m->n_kv; i++) {
        KV *v = &kv[i];

        if (!cursor_key(c, &v->key)) slog(ERROR, c->error);
        if (!cursor_u32(c, &v->type)) slog(ERROR, c->error);
        v->value_pos = c->post;

        if (key_streq(v->key, "general.alignment") &&
            v->type == GGUF_VALUE_UINT32
        ) {
            u32 alignment;
            Cursor tmp = cursor_at(c->base, c->size, v->value_pos);
            if (cursor_u32(&tmp, &alignment) && alignment != 0) m->alignment = alignment;
        }
        
        if (!cursor_skip_value(c, v->type, 0)) slog(ERROR, c->error);
    }

    return kv;
}

/* Parse the tensor-info section: name, dims, type and offset, plus
 * derived fields (element count, byte size, padded last-dim stride). */
TensorInfo *tensor_load(Model *m, Cursor *c) {
    TensorInfo *tensor = scalloc(m->n_tensor, sizeof(m->tensor[0]));
    
    for (u64 i = 0; i < m->n_tensor; i++) {
        TensorInfo *t = &tensor[i];

        if (!cursor_key(c, &t->key)) slog(ERROR, c->error);
        if (!cursor_u32(c, &t->ndim)) slog(ERROR, c->error);
        if (t->ndim == 0 || t->ndim > GGUF_MAX_DIMS) slog(ERROR, "Tensor has an unsupported number of dimensions: %d", t->ndim);

        t->n_element = 1;
        for (u32 d = 0; d < t->ndim; d++) {
            if (!cursor_u64(c, &t->dim[d])) slog(ERROR, c->error);
            if (t->dim[d] != 0 && t->n_element > UINT64_MAX / t->dim[d]) slog(ERROR, "Tensor element count overflow");
            t->n_element *= t->dim[d];
        }

        /* GGUF stores dimensions with dim[0] as the fastest-varying
          * (innermost) dimension.  Swapping dim[0]↔ dim[1] makes dim[0]
          * the row count and dim[1] the column count, matching the
          * row-major convention used by the inference code. */
        if (t->ndim == 2) {
            u64 tmp = t->dim[0];
            t->dim[0] = t->dim[1];
            t->dim[1] = tmp;
        }

        if (!cursor_u32(c, &t->type)) slog(ERROR, c->error);
        if (!cursor_u64(c, &t->offset)) slog(ERROR, c->error);
        if (!tensor_bytes(t->type, t->n_element, &t->bytes)) slog(WARN, "Tensor %s has unsupported GGUF type %u", get_key_name(t->key), t->type);

        /* Compute padded last-dimension stride for quantised multi-dim tensors.
         * K-quant types (Q2_K..Q6_K, etc.) have block_size=256; when the
         * innermost dimension is not a multiple of 256, GGUF pads it. */
        t->padded_dim = 0;
        if (t->ndim >= 2) {
            const GGUFTypeInfo *ti = tensor_type(t->type);
            if (ti && ti->block_elems > 1) {
                u64 last = t->dim[t->ndim - 1];
                u64 pad  = (last + ti->block_elems - 1) / ti->block_elems * ti->block_elems;
                if (pad != last) t->padded_dim = pad;
            }
        }
    }

    return tensor;
}

/* Determine the tokenizer flavour from "tokenizer.ggml.model". */
static TokenizerType tokenizer_type(Model *m) {
    Key model_name;

    if (!model_get_key(m, "tokenizer.ggml.model", &model_name)) slog(ERROR, "GGUF tokenizer model type is missing");
    if (key_streq(model_name, "llama") || key_streq(model_name, "sentencepiece")) return TOKENIZER_TYPE_SPM;
    else if (key_streq(model_name, "gpt2")) return TOKENIZER_TYPE_BPE;
    else if (key_streq(model_name, "bert")) return TOKENIZER_TYPE_WPM;
    else if (key_streq(model_name, "unigram")) return TOKENIZER_TYPE_UGM;
    else if (key_streq(model_name, "rwkv")) return TOKENIZER_TYPE_RWKV;
    else if (key_streq(model_name, "whisper")) return TOKENIZER_TYPE_WHISPER;

    slog(ERROR, "Unknown tokenizer model type");
    return TOKENIZER_TYPE_NONE;
}

/* Hash-table lookup of a C string in the token table. */
static bool vocab_try_lookup(Vocab *v, const char *text, i32 *id) {
    Key key = {.content = (char *)text, .len = strlen(text)};
    return tokenizer_table_get(&v->tokens, key, id);
}

/* Look up a token by C string; VOCAB_ID_NONE when absent. */
i32 vocab_lookup(Vocab *v, const char *text) {
    i32 id;
    if (vocab_try_lookup(v, text, &id)) return id;
    return (i32)VOCAB_ID_NONE;
}

/* Look up a token by explicit length — needed for byte tokens
 * (e.g. NUL byte) that strlen() cannot handle. */
bool vocab_lookup_len(Vocab *v, const char *text, int len, i32 *id) {
    Key key = {.content = (char *)text, .len = (u8)len};
    return tokenizer_table_get(&v->tokens, key, id);
}

/* Text echoed for the reasoning marker that the chat prompt pre-fills.
 * ChatML opens with " thinking" followed by a newline; marker-token
 * vocabs (Inkling) open with the marker token itself.  Copies at most
 * max_len-1 bytes into buf, NUL-terminates it and returns the length;
 * 0 when the vocabulary has no thinking markers. */
int vocab_think_start_text(Vocab *v, char *buf, int max_len) {
    if (!v || !buf || max_len <= 0 ||
        v->think_start_id == (i32)VOCAB_ID_NONE ||
        (u32)v->think_start_id >= v->n_vocab)
        return 0;

    Key *tk = &v->token[v->think_start_id];
    int len = 0;
    if (tk->content && tk->len > 0) {
        len = (int)tk->len;
        if (len > max_len - 1) len = max_len - 1;
        memcpy(buf, tk->content, (size_t)len);
    } else {
        static const char fallback[] = " thinking\n";
        len = (int)sizeof(fallback) - 1;
        if (len > max_len - 1) len = max_len - 1;
        memcpy(buf, fallback, (size_t)len);
    }
    if (len > 0 && buf[len - 1] != '\n' && len < max_len - 1)
        buf[len++] = '\n';
    buf[len] = '\0';
    return len;
}

/* Return merge rank for a pair of token IDs, or -1 if no merge exists. */
i32 vocab_merge_rank(Vocab *v, i32 id1, i32 id2) {
    if (id1 < 0 || id2 < 0 || (u32)id1 >= v->n_vocab || (u32)id2 >= v->n_vocab)
        return -1;
    Key *t1 = &v->token[id1];
    Key *t2 = &v->token[id2];
    int key_len = t1->len + 1 + t2->len;
    if (key_len > 255) return -1;

    char merge_key[256];
    memcpy(merge_key, t1->content, t1->len);
    merge_key[t1->len] = ' ';
    memcpy(merge_key + t1->len + 1, t2->content, t2->len);

    Key key = {.content = merge_key, .len = (u8)key_len};
    i32 rank;
    if (tokenizer_table_get(&v->merges, key, &rank)) return rank;
    return -1;
}

/* Return the merged token ID for a pair (id1+id2), or VOCAB_ID_NONE. */
i32 vocab_merge_result(Vocab *v, i32 id1, i32 id2) {
    if (id1 < 0 || id2 < 0 || (u32)id1 >= v->n_vocab || (u32)id2 >= v->n_vocab)
        return (i32)VOCAB_ID_NONE;
    Key *t1 = &v->token[id1];
    Key *t2 = &v->token[id2];
    int merged_len = t1->len + t2->len;
    if (merged_len > 255) return (i32)VOCAB_ID_NONE;

    char merged[256];
    memcpy(merged, t1->content, t1->len);
    memcpy(merged + t1->len, t2->content, t2->len);

    i32 id;
    if (vocab_lookup_len(v, merged, merged_len, &id)) return id;
    return (i32)VOCAB_ID_NONE;
}

/* Hex digit value, or -1 when c is not a hex digit. */
static int spm_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Decode a SentencePiece byte-fallback piece "<0xHH>" into its byte
 * value, or -1 when the piece is not a byte token. */
static int spm_byte_token_value(const Key *k) {
    if (k->len != 6) return -1;
    if (k->content[0] != '<' || k->content[1] != '0' ||
        k->content[2] != 'x' || k->content[5] != '>')
        return -1;
    int hi = spm_hex_digit(k->content[3]);
    int lo = spm_hex_digit(k->content[4]);
    if (hi < 0 || lo < 0) return -1;
    return hi * 16 + lo;
}

/* Load a SentencePiece vocab (tokenizer.ggml.model == "llama"): the
 * token table plus special-token IDs and the byte-fallback table.  SPM
 * has no BPE merge list, so v->merges stays empty.  Byte tokens are
 * stored as "<0xHH>" pieces and are mapped to byte_token_ids[] so the
 * byte-level encoders can round-trip arbitrary input. */
static Vocab *vocab_load_for_spm(Model *m) {
    Vocab *v = smalloc(sizeof(Vocab));
    v->tokenizer_type = TOKENIZER_TYPE_SPM;

    ArrayRef tokens;
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) ||
        tokens.type != GGUF_VALUE_STRING ||
        tokens.len > INT32_MAX
    ) slog(ERROR, "GGUF tokenizer token table is missing or invalid");

    v->n_vocab = (int)tokens.len;
    v->token = scalloc((size_t)v->n_vocab, sizeof(v->token[0]));

    tokenizer_table_init(&v->tokens, tokens.len);
    Cursor c = cursor_at(m->map, m->size, tokens.data_pos);
    for (u32 i = 0; i < v->n_vocab; i++) {
        if (!cursor_key(&c, &v->token[i])) slog(ERROR, c.error);
        tokenizer_table_put(&v->tokens, v->token[i], i);
    }

    /* tokenizer.ggml.scores: per-piece unigram log-probabilities used
     * by the SPM encoder to rank merges.  Kept as a flat [n_vocab]
     * array; NULL when the file lacks it. */
    v->scores = NULL;
    ArrayRef scores;
    if (model_get_array(m, "tokenizer.ggml.scores", &scores) &&
        scores.type == GGUF_VALUE_FLOAT32 &&
        scores.len == (u64)v->n_vocab) {
        v->scores = scalloc((size_t)v->n_vocab, sizeof(float));
        Cursor sc = cursor_at(m->map, m->size, scores.data_pos);
        for (u32 i = 0; i < v->n_vocab; i++) {
            if (!cursor_float(&sc, &v->scores[i])) break;
        }
    }

    /* Build byte-to-token-ID table.  When the token_type array is
     * available, only BYTE entries (type 6) are considered; otherwise
     * every "<0xHH>" piece is accepted. */
    for (int b = 0; b < 256; b++)
        v->byte_token_ids[b] = VOCAB_ID_NONE;
    ArrayRef types;
    bool have_types = model_get_array(m, "tokenizer.ggml.token_type", &types)
                      && types.type == GGUF_VALUE_INT32
                      && types.len == (u64)v->n_vocab;
    if (have_types) {
        Cursor tc = cursor_at(m->map, m->size, types.data_pos);
        for (u32 i = 0; i < v->n_vocab; i++) {
            i32 t;
            if (!cursor_i32(&tc, &t)) break;
            if (t != 6) continue;                  /* BYTE */
            int byte = spm_byte_token_value(&v->token[i]);
            if (byte >= 0) v->byte_token_ids[byte] = (i32)i;
        }
    } else {
        for (u32 i = 0; i < v->n_vocab; i++) {
            int byte = spm_byte_token_value(&v->token[i]);
            if (byte >= 0) v->byte_token_ids[byte] = (i32)i;
        }
    }

    v->bos_id = VOCAB_ID_NONE;
    v->eos_id = VOCAB_ID_NONE;

    if (!model_get_i32(m, "tokenizer.ggml.bos_token_id", &v->bos_id)) {
        static const char *bos_cands[] = {
            "<s>", "<bos>",
            "<|begin_of_text|>",
            "<｜begin▁of▁sentence｜>",
            "<|im_start|>",
        };
        for (int i = 0; i < (int)(sizeof(bos_cands) / sizeof(bos_cands[0])); i++) {
            if (vocab_try_lookup(v, bos_cands[i], &v->bos_id)) break;
        }
    }

    if (!model_get_i32(m, "tokenizer.ggml.eos_token_id", &v->eos_id)) {
        static const char *eos_cands[] = {
            "</s>", "<eos>",
            "<|end_of_text|>",
            "<｜end▁of▁sentence｜>",
            "<|im_end|>",
        };
        for (int i = 0; i < (int)(sizeof(eos_cands) / sizeof(eos_cands[0])); i++) {
            if (vocab_try_lookup(v, eos_cands[i], &v->eos_id)) break;
        }
    }

    if (v->bos_id == VOCAB_ID_NONE)
        slog(ERROR, "Cannot find BOS token in vocabulary");
    if (v->eos_id == VOCAB_ID_NONE)
        slog(ERROR, "Cannot find EOS token in vocabulary");

    v->user_id        = VOCAB_ID_NONE;
    v->assistant_id   = VOCAB_ID_NONE;
    v->think_start_id = VOCAB_ID_NONE;
    v->think_end_id   = VOCAB_ID_NONE;
    v->dsml_id        = VOCAB_ID_NONE;
    v->im_start_id    = VOCAB_ID_NONE;
    v->im_end_id      = VOCAB_ID_NONE;
    v->start_of_turn_id = VOCAB_ID_NONE;
    v->end_of_turn_id   = VOCAB_ID_NONE;

    (void)vocab_try_lookup(v, "<｜User｜>",      &v->user_id);
    (void)vocab_try_lookup(v, "<｜Assistant｜>", &v->assistant_id);
    (void)vocab_try_lookup(v, "<think>",         &v->think_start_id);
    (void)vocab_try_lookup(v, "</think>",        &v->think_end_id);
    (void)vocab_try_lookup(v, "｜DSML｜",        &v->dsml_id);
    (void)vocab_try_lookup(v, "<|im_start|>",    &v->im_start_id);
    (void)vocab_try_lookup(v, "<|im_end|>",      &v->im_end_id);
    (void)vocab_try_lookup(v, "<start_of_turn>", &v->start_of_turn_id);
    (void)vocab_try_lookup(v, "<end_of_turn>",   &v->end_of_turn_id);

    return v;
}

/* Load a GPT-2 style BPE vocab: token & merge tables, special token
 * IDs, and the byte->token mapping (bytes_to_unicode). */
static Vocab *vocab_load_for_bpe(Model *m) {
    Vocab *v;
    ArrayRef tokens, merges;
    
    v = smalloc(sizeof(Vocab));
    v->tokenizer_type = TOKENIZER_TYPE_BPE;
    v->scores = NULL;   /* BPE ranks merges by table order, not scores */
    if (!model_get_array(m, "tokenizer.ggml.tokens", &tokens) ||
        tokens.type != GGUF_VALUE_STRING ||
        tokens.len > INT32_MAX
    ) slog(ERROR, "GGUF tokenizer token table is missing or invalid");
    if (!model_get_array(m, "tokenizer.ggml.merges", &merges) ||
        merges.type != GGUF_VALUE_STRING 
    ) slog(ERROR, "GGUF tokenizer merge table is missing or invalid");

    v->n_vocab = (int)tokens.len;
    v->token = scalloc((size_t)v->n_vocab, sizeof(v->token[0]));

    tokenizer_table_init(&v->tokens, tokens.len);
    Cursor c = cursor_at(m->map, m->size, tokens.data_pos);
    for (u32 i = 0; i < v->n_vocab; i++) {
        if (!cursor_key(&c, &v->token[i])) slog(ERROR, c.error);
        tokenizer_table_put(&v->tokens, v->token[i], i);
    }

    tokenizer_table_init(&v->merges, merges.len);
    c = cursor_at(m->map, m->size, merges.data_pos);
    for (u32 i = 0; i < merges.len; i++) {
        Key merge;
        if (!cursor_key(&c, &merge)) slog(ERROR, c.error);
        tokenizer_table_put(&v->merges, merge, i);
    }

    v->bos_id = VOCAB_ID_NONE;
    v->eos_id = VOCAB_ID_NONE;

    if (!model_get_i32(m, "tokenizer.ggml.bos_token_id", &v->bos_id)) {
        static const char *bos_cands[] = {
            "<|begin_of_text|>",
            "<｜begin▁of▁sentence｜>",
            "<|im_start|>",
            "<bos>",
            "<s>",
        };
        for (int i = 0; i < (int)(sizeof(bos_cands) / sizeof(bos_cands[0])); i++) {
            if (vocab_try_lookup(v, bos_cands[i], &v->bos_id)) break;
        }
    }

    if (!model_get_i32(m, "tokenizer.ggml.eos_token_id", &v->eos_id)) {
        static const char *eos_cands[] = {
            "<|end_of_text|>",
            "<｜end▁of▁sentence｜>",
            "<|im_end|>",
            "<eos>",
            "</s>",
        };
        for (int i = 0; i < (int)(sizeof(eos_cands) / sizeof(eos_cands[0])); i++) {
            if (vocab_try_lookup(v, eos_cands[i], &v->eos_id)) break;
        }
    }

    if (v->bos_id == VOCAB_ID_NONE)
        slog(ERROR, "Cannot find BOS token in vocabulary");
    if (v->eos_id == VOCAB_ID_NONE)
        slog(ERROR, "Cannot find EOS token in vocabulary");

    v->user_id        = VOCAB_ID_NONE;
    v->assistant_id   = VOCAB_ID_NONE;
    v->think_start_id = VOCAB_ID_NONE;
    v->think_end_id   = VOCAB_ID_NONE;
    v->dsml_id        = VOCAB_ID_NONE;
    v->im_start_id    = VOCAB_ID_NONE;
    v->im_end_id      = VOCAB_ID_NONE;
    v->start_of_turn_id = VOCAB_ID_NONE;
    v->end_of_turn_id   = VOCAB_ID_NONE;

    (void)vocab_try_lookup(v, "<｜User｜>",      &v->user_id);
    (void)vocab_try_lookup(v, "<｜Assistant｜>", &v->assistant_id);
    (void)vocab_try_lookup(v, "<think>",         &v->think_start_id);
    (void)vocab_try_lookup(v, "</think>",        &v->think_end_id);
    (void)vocab_try_lookup(v, "｜DSML｜",        &v->dsml_id);
    (void)vocab_try_lookup(v, "<|im_start|>",    &v->im_start_id);
    (void)vocab_try_lookup(v, "<|im_end|>",      &v->im_end_id);
    (void)vocab_try_lookup(v, "<start_of_turn>", &v->start_of_turn_id);
    (void)vocab_try_lookup(v, "<end_of_turn>",   &v->end_of_turn_id);

    /* Build byte-to-token-ID table for GPT-2 bytes_to_unicode mapping.
     * Token pieces in the GGUF store the UTF-8 encoding of the MAPPED
     * codepoint: self-mapping bytes >= 0x80 map to U+0080..U+00FF
     * (2-byte UTF-8), control bytes map to U+0100+. */
    for (int b = 0; b < 256; b++) {
        v->byte_token_ids[b] = VOCAB_ID_NONE;
        bool is_self = (b >= 33 && b <= 126)
                    || (b >= 161 && b <= 172)
                    || (b >= 174 && b <= 255);
        int cp;
        if (is_self) {
            cp = b;
        } else {
            /* Count non-self-mapping bytes < b to get the Unicode offset. */
            int off = 0;
            for (int i = 0; i < b; i++) {
                bool si = (i >= 33 && i <= 126)
                       || (i >= 161 && i <= 172)
                       || (i >= 174 && i <= 255);
                if (!si) off++;
            }
            cp = 256 + off;
        }
        /* Encode mapped codepoint as UTF-8. */
        char utf8[4];
        int ulen;
        if (cp < 0x80)      { utf8[0] = (char)cp; ulen = 1; }
        else if (cp < 0x800){ utf8[0] = (char)(0xC0 | (cp >> 6));
                              utf8[1] = (char)(0x80 | (cp & 0x3F)); ulen = 2; }
        else                { utf8[0] = (char)(0xE0 | (cp >> 12));
                              utf8[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                              utf8[2] = (char)(0x80 | (cp & 0x3F)); ulen = 3; }
        i32 id;
        if (vocab_lookup_len(v, utf8, ulen, &id))
            v->byte_token_ids[b] = id;
    }

    return v;
}

/* Load vocab. */
static Vocab *vocab_load(Model *m) {
    TokenizerType type = tokenizer_type(m);
    switch (type) {
        case TOKENIZER_TYPE_SPM: return vocab_load_for_spm(m);
        case TOKENIZER_TYPE_BPE: return vocab_load_for_bpe(m);
        case TOKENIZER_TYPE_NONE: ERRRET(NULL, "Unknown tokenizer model type");
        default: ERRRET(NULL, "Not support tokenizer type");
    }
}

/* Free vocab. */
static void vocab_free(Vocab *v) {
    if (!v) return;
    sfree(v->token);
    sfree(v->scores);
    tokenizer_table_free(&v->tokens);
    tokenizer_table_free(&v->merges);
    memset(v, 0, sizeof(*v));
}

/* Non-layer tensor map entry: role, GGUF tensor name, and whether a
 * missing tensor is fatal at load time. */
typedef struct {
    TensorRole  role;
    const char *name;
    bool        required;
} TensorMapEntry;

#define ARR_LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* Architecture tensor maps (non-layer tensors only). */

static const TensorMapEntry llama_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,  "token_embd.weight",   true},
    {TENSOR_OUTPUT,      "output.weight",       false},
    {TENSOR_OUTPUT_NORM, "output_norm.weight",  true},
};

static const TensorMapEntry qwen2_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,  "token_embd.weight",   true},
    {TENSOR_OUTPUT,      "output.weight",       false},
    {TENSOR_OUTPUT_NORM, "output_norm.weight",  true},
};

static const TensorMapEntry qwen4exp_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,      "token_embd.weight",     true},
    {TENSOR_OUTPUT,          "output.weight",         false},
    {TENSOR_OUTPUT_HC_BASE,  "output_hc_down.weight", true},
    {TENSOR_OUTPUT_HC_FN,    "output_hc_norm.weight", true},
    {TENSOR_OUTPUT_HC_SCALE, "output_hc_up.weight",   true},
    {TENSOR_PER_LAYER_TOKEN_EMBD, "per_layer_token_embd.weight", false},
};

static const TensorMapEntry deepseek_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,       "token_embd.weight",         true},
    {TENSOR_OUTPUT,           "output.weight",             true},
    {TENSOR_OUTPUT_NORM,      "output_norm.weight",        true},
    {TENSOR_OUTPUT_HC_BASE,   "output_hc_base.weight",     true},
    {TENSOR_OUTPUT_HC_FN,     "output_hc_fn.weight",       true},
    {TENSOR_OUTPUT_HC_SCALE,  "output_hc_scale.weight",    true},
};

static const TensorMapEntry gemma3_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,  "token_embd.weight",   true},
    {TENSOR_OUTPUT,      "output.weight",       false},
    {TENSOR_OUTPUT_NORM, "output_norm.weight",  true},
};

static const TensorMapEntry falcon_h1_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,  "token_embd.weight",   true},
    {TENSOR_OUTPUT,      "output.weight",       false},
    {TENSOR_OUTPUT_NORM, "output_norm.weight",  true},
};

static const TensorMapEntry unknown_tensor_map[] = {
    {TENSOR_TOKEN_EMBD,  "token_embd.weight",   true},
    {TENSOR_OUTPUT,      "output.weight",       false},
    {TENSOR_OUTPUT_NORM, "output_norm.weight",  false},
};

/* Layer tensor suffix maps (blk.{N}.{suffix}.weight). */

/* Per-layer tensor map entry: role, suffix matched against
 * "blk.{N}.{suffix}.weight", and whether a missing tensor is fatal. */
typedef struct {
    TensorRole  role;
    const char *suffix;
    bool        required;
} LayerTensorMap;

static const LayerTensorMap llama_layer_map[] = {
    {TENSOR_ATTN_NORM,  "attn_norm",    true},
    {TENSOR_ATTN_Q,     "attn_q",       true},
    {TENSOR_ATTN_K,     "attn_k",       true},
    {TENSOR_ATTN_V,     "attn_v",       true},
    {TENSOR_ATTN_Q_BIAS,"attn_q.bias",   false},
    {TENSOR_ATTN_K_BIAS,"attn_k.bias",   false},
    {TENSOR_ATTN_V_BIAS,"attn_v.bias",   false},
    {TENSOR_ATTN_OUT,   "attn_output",  true},
    {TENSOR_POST_ATTN_NORM, "ffn_norm",  true},
    {TENSOR_FFN_GATE,   "ffn_gate",     true},
    {TENSOR_FFN_DOWN,   "ffn_down",     true},
    {TENSOR_FFN_UP,     "ffn_up",       true},
};

static const LayerTensorMap qwen2_layer_map[] = {
    {TENSOR_ATTN_NORM,        "attn_norm",             true},
    {TENSOR_ATTN_QKV,         "attn_qkv",              false},
    {TENSOR_ATTN_Q,           "attn_q",                false},
    {TENSOR_ATTN_K,           "attn_k",                false},
    {TENSOR_ATTN_V,           "attn_v",                false},
    {TENSOR_ATTN_Q_BIAS,      "attn_q.bias",           false},
    {TENSOR_ATTN_K_BIAS,      "attn_k.bias",           false},
    {TENSOR_ATTN_V_BIAS,      "attn_v.bias",           false},
    {TENSOR_ATTN_OUT,         "attn_output",           false},
    {TENSOR_SSM_OUT,          "ssm_out",               false},
    {TENSOR_ATTN_GATE,        "attn_gate",             false},
    {TENSOR_ATTN_Q_NORM,      "attn_q_norm",           false},
    {TENSOR_ATTN_K_NORM,      "attn_k_norm",           false},
    {TENSOR_SSM_CONV1D,       "ssm_conv1d",            false},
    {TENSOR_SSM_ALPHA,        "ssm_alpha",             false},
    {TENSOR_SSM_BETA,         "ssm_beta",              false},
    {TENSOR_SSM_A,            "ssm_a",                 false},
    {TENSOR_SSM_DT_BIAS,      "ssm_dt.bias",           false},
    {TENSOR_SSM_NORM,         "ssm_norm",              false},
    {TENSOR_POST_ATTN_NORM,   "post_attention_norm",   false},
    {TENSOR_POST_ATTN_NORM,   "ffn_norm",              false},
    {TENSOR_FFN_GATE,         "ffn_gate",              true},
    {TENSOR_FFN_DOWN,         "ffn_down",              true},
    {TENSOR_FFN_UP,           "ffn_up",                true},
};

static const LayerTensorMap deepseek_layer_map[] = {
    {TENSOR_ATTN_NORM,  "attn_norm",    true},
    {TENSOR_ATTN_Q,     "attn_q",       true},
    {TENSOR_ATTN_K,     "attn_k",       true},
    {TENSOR_ATTN_V,     "attn_v",       true},
    {TENSOR_ATTN_Q_BIAS,"attn_q.bias",  false},
    {TENSOR_ATTN_K_BIAS,"attn_k.bias",  false},
    {TENSOR_ATTN_V_BIAS,"attn_v.bias",  false},
    {TENSOR_ATTN_OUT,   "attn_output",  true},
    {TENSOR_FFN_GATE,   "ffn_gate",     true},
    {TENSOR_FFN_DOWN,   "ffn_down",     true},
    {TENSOR_FFN_UP,     "ffn_up",       true},
};

static const LayerTensorMap gemma3_layer_map[] = {
    {TENSOR_ATTN_NORM,      "attn_norm",          true},
    {TENSOR_ATTN_Q,         "attn_q",             true},
    {TENSOR_ATTN_K,         "attn_k",             true},
    {TENSOR_ATTN_V,         "attn_v",             true},
    {TENSOR_ATTN_Q_NORM,    "attn_q_norm",        false},
    {TENSOR_ATTN_K_NORM,    "attn_k_norm",        false},
    {TENSOR_ATTN_OUT,       "attn_output",        true},
    {TENSOR_POST_ATTN_NORM, "post_attention_norm", false},
    {TENSOR_FFN_NORM,       "ffn_norm",            false},
    {TENSOR_FFN_POST_NORM,  "post_ffw_norm",       false},
    {TENSOR_FFN_GATE,       "ffn_gate",           true},
    {TENSOR_FFN_DOWN,       "ffn_down",           true},
    {TENSOR_FFN_UP,         "ffn_up",             true},
};

static const LayerTensorMap falcon_h1_layer_map[] = {
    {TENSOR_ATTN_NORM,       "attn_norm",             true},
    {TENSOR_ATTN_Q,          "attn_q",                true},
    {TENSOR_ATTN_K,          "attn_k",                true},
    {TENSOR_ATTN_V,          "attn_v",                true},
    {TENSOR_ATTN_Q_BIAS,     "attn_q.bias",           false},
    {TENSOR_ATTN_K_BIAS,     "attn_k.bias",           false},
    {TENSOR_ATTN_V_BIAS,     "attn_v.bias",           false},
    {TENSOR_ATTN_OUT,        "attn_output",           true},
    {TENSOR_FFN_NORM,        "ffn_norm",              true},
    {TENSOR_FFN_GATE,        "ffn_gate",              true},
    {TENSOR_FFN_DOWN,        "ffn_down",              true},
    {TENSOR_FFN_UP,          "ffn_up",                true},
    {TENSOR_SSM_IN,          "ssm_in",                true},
    {TENSOR_SSM_CONV1D,      "ssm_conv1d",            true},
    {TENSOR_SSM_CONV1D_BIAS, "ssm_conv1d.bias",       false},
    {TENSOR_SSM_A,           "ssm_a",                 true},
    {TENSOR_SSM_D,           "ssm_d",                 true},
    {TENSOR_SSM_DT_BIAS,     "ssm_dt.bias",           true},
    {TENSOR_SSM_NORM,        "ssm_norm",              false},
    {TENSOR_SSM_OUT,         "ssm_out",               true},
};

static const LayerTensorMap qwen4exp_layer_map[] = {
    {TENSOR_ATTN_Q,                "attn_q",                false},
    {TENSOR_ATTN_K,                "attn_k",                false},
    {TENSOR_ATTN_V,                "attn_v",                false},
    {TENSOR_ATTN_OUT,              "attn_output",           false},
    {TENSOR_ATTN_Q_NORM,           "attn_q_norm",           false},
    {TENSOR_ATTN_K_NORM,           "attn_k_norm",           false},
    {TENSOR_ATTN_QKV_GATE,         "attn_qkv_gate",         false},
    {TENSOR_SSM_BETA_ALPHA,        "ssm_beta_alpha",        false},
    {TENSOR_SSM_CONV1D,            "ssm_conv1d",            false},
    {TENSOR_SSM_A,                 "ssm_a",                 false},
    {TENSOR_SSM_DT_BIAS,           "ssm_dt.bias",           false},
    {TENSOR_SSM_NORM,              "ssm_norm",              false},
    {TENSOR_SSM_OUT,               "ssm_out",               false},
    {TENSOR_HC_ATTN_NORM,          "hc_attn_norm",          false},
    {TENSOR_HC_ATTN_DOWN_INJECT,   "hc_attn_down_inject",   false},
    {TENSOR_HC_ATTN_UP,            "hc_attn_up",            false},
    {TENSOR_HC_FFN_NORM,           "hc_ffn_norm",           false},
    {TENSOR_HC_FFN_DOWN_INJECT,    "hc_ffn_down_inject",    false},
    {TENSOR_HC_FFN_UP,             "hc_ffn_up",             false},
    {TENSOR_FFN_GATE_INP,          "ffn_gate_inp",          false},
    {TENSOR_FFN_GATE_INP_SHEXP,    "ffn_gate_inp_shexp",    false},
    {TENSOR_FFN_GATE_EXPS,         "ffn_gate_exps",         false},
    {TENSOR_FFN_UP_EXPS,           "ffn_up_exps",           false},
    {TENSOR_FFN_DOWN_EXPS,         "ffn_down_exps",         false},
    {TENSOR_FFN_GATE_SHEXP,        "ffn_gate_shexp",        false},
    {TENSOR_FFN_UP_SHEXP,          "ffn_up_shexp",          false},
    {TENSOR_FFN_DOWN_SHEXP,        "ffn_down_shexp",        false},
    {TENSOR_INDEXER_Q_PROJ,        "indexer.q_proj",        false},
    {TENSOR_INDEXER_K_PROJ,        "indexer.k_proj",        false},
    {TENSOR_INDEXER_Q_NORM,        "indexer.q_norm",        false},
    {TENSOR_INDEXER_K_NORM,        "indexer.k_norm",        false},
    {TENSOR_PLE_KEY,               "ple_key",               false},
    {TENSOR_PLE_VALUE,             "ple_value",             false},
    {TENSOR_PLE_CONV1D,            "ple_conv1d",            false},
    {TENSOR_PLE_NORM_KEY,          "ple_norm_key",          false},
    {TENSOR_PLE_NORM_QUERY,        "ple_norm_query",        false},
    {TENSOR_PLE_NORM_CONV,         "ple_norm_conv",         false},
    {TENSOR_NEXTN_EH_PROJ,         "nextn.eh_proj",         false},
    {TENSOR_NEXTN_ENORM,           "nextn.enorm",           false},
    {TENSOR_NEXTN_HNORM,           "nextn.hnorm",           false},
    {TENSOR_NEXTN_HC_HEAD_DOWN,    "nextn.hc_head_down",    false},
    {TENSOR_NEXTN_HC_HEAD_NORM,    "nextn.hc_head_norm",    false},
    {TENSOR_NEXTN_HC_HEAD_UP,      "nextn.hc_head_up",      false},
};

static const LayerTensorMap unknown_layer_map[] = {
    {TENSOR_ATTN_NORM,  "attn_norm",    false},
    {TENSOR_ATTN_Q,     "attn_q",       false},
    {TENSOR_ATTN_K,     "attn_k",       false},
    {TENSOR_ATTN_V,     "attn_v",       false},
    {TENSOR_ATTN_QKV,   "attn_qkv",     false},
    {TENSOR_ATTN_OUT,   "attn_output",  false},
    {TENSOR_FFN_GATE,   "ffn_gate",     false},
    {TENSOR_FFN_DOWN,   "ffn_down",     false},
    {TENSOR_FFN_UP,     "ffn_up",       false},
};

/* Select the non-layer tensor map for an architecture. */
static const TensorMapEntry *arch_tensor_map(ModelArch arch, int *count) {
    static const struct {
        ModelArch arch;
        const TensorMapEntry *entries;
        int count;
    } maps[] = {
        {ARCH_LLAMA,    llama_tensor_map,    ARR_LEN(llama_tensor_map)},
        {ARCH_QWEN2,    qwen2_tensor_map,    ARR_LEN(qwen2_tensor_map)},
        {ARCH_QWEN3,    qwen2_tensor_map,    ARR_LEN(qwen2_tensor_map)},
        {ARCH_QWEN4EXP, qwen4exp_tensor_map, ARR_LEN(qwen4exp_tensor_map)},
        {ARCH_DEEPSEEK, deepseek_tensor_map, ARR_LEN(deepseek_tensor_map)},
        {ARCH_FALCON_H1, falcon_h1_tensor_map, ARR_LEN(falcon_h1_tensor_map)},
        {ARCH_GEMMA3,   gemma3_tensor_map,   ARR_LEN(gemma3_tensor_map)},
        {ARCH_UNKNOWN,  unknown_tensor_map,  ARR_LEN(unknown_tensor_map)},
    };
    for (int i = 0; i < ARR_LEN(maps); i++) {
        if (maps[i].arch == arch) {
            *count = maps[i].count;
            return maps[i].entries;
        }
    }
    /* Architectures without a dedicated map (e.g. falcon) fall back to
     * the generic one, which only requires token_embd. */
    *count = ARR_LEN(unknown_tensor_map);
    return unknown_tensor_map;
}

/* Select the per-layer tensor map for an architecture. */
static const LayerTensorMap *arch_layer_map(ModelArch arch, int *count) {
    static const struct {
        ModelArch arch;
        const LayerTensorMap *entries;
        int count;
    } maps[] = {
        {ARCH_LLAMA,    llama_layer_map,     ARR_LEN(llama_layer_map)},
        {ARCH_QWEN2,    qwen2_layer_map,     ARR_LEN(qwen2_layer_map)},
        {ARCH_QWEN3,    qwen2_layer_map,     ARR_LEN(qwen2_layer_map)},
        {ARCH_QWEN4EXP, qwen4exp_layer_map,  ARR_LEN(qwen4exp_layer_map)},
        {ARCH_DEEPSEEK, deepseek_layer_map,  ARR_LEN(deepseek_layer_map)},
        {ARCH_FALCON_H1, falcon_h1_layer_map, ARR_LEN(falcon_h1_layer_map)},
        {ARCH_GEMMA3,   gemma3_layer_map,    ARR_LEN(gemma3_layer_map)},
        {ARCH_UNKNOWN,  unknown_layer_map,   ARR_LEN(unknown_layer_map)},
    };
    for (int i = 0; i < ARR_LEN(maps); i++) {
        if (maps[i].arch == arch) {
            *count = maps[i].count;
            return maps[i].entries;
        }
    }
    *count = ARR_LEN(unknown_layer_map);
    return unknown_layer_map;
}

/* Parse a "blk.{N}.{suffix}[.weight]" tensor name.  Returns false when
 * the key is not a per-layer tensor.  On success sets *layer and the
 * length / start of the suffix, with any trailing ".weight" stripped
 * (most GGUF tensors carry it, but some like ssm_a / ssm_dt.bias do not). */
static bool layer_tensor_parse(const Key *k, u32 *layer,
                               const char **suffix, u32 *suffix_len) {
    if (k->len < 7 || memcmp(k->content, "blk.", 4) != 0) return false;

    u32 n = 0;
    u32 j;
    for (j = 4; j < k->len && k->content[j] >= '0' && k->content[j] <= '9'; j++)
        n = n * 10 + (u32)(k->content[j] - '0');
    if (j >= k->len || k->content[j] != '.') return false;

    const char *s = (const char *)k->content + j + 1;
    u32 len = k->len - j - 1;
    if (len > 7 && memcmp(s + len - 7, ".weight", 7) == 0) len -= 7;

    *layer = n;
    *suffix = s;
    *suffix_len = len;
    return true;
}

/* Build the per-layer weight table: match each "blk.{N}.{suffix}.weight"
 * tensor against the architecture's layer map and record its role. */
static LayerWeights *layers_weights_load(Model *m, ModelArch arch, u32 n_layer) {
    LayerWeights *layers = scalloc(n_layer, sizeof(LayerWeights));
    int map_count = 0;
    const LayerTensorMap *map = arch_layer_map(arch, &map_count);

    for (u64 i = 0; i < m->n_tensor; i++) {
        u32 n;
        const char *suffix;
        u32 suffix_len;
        if (!layer_tensor_parse(&m->tensor[i].key, &n, &suffix, &suffix_len))
            continue;
        if (n >= n_layer) continue;

        for (int e = 0; e < map_count; e++) {
            const char *s = map[e].suffix;
            u32 slen = (u32)strlen(s);
            if (slen == suffix_len && memcmp(suffix, s, slen) == 0) {
                layers[n].tensors[map[e].role] = &m->tensor[i];
                break;
            }
        }
    }

    return layers;
}

/* Load all weights: non-layer tensors (token_embd, output, norms)
 * plus the per-layer tensors.  Falls back to tied embeddings when
 * output.weight is absent. */
static Weights *weights_load(Model *m) {
    Weights *w = smalloc(sizeof(*w));
    int map_count = 0;
    const TensorMapEntry *map = arch_tensor_map(m->arch, &map_count);

    for (int i = 0; i < map_count; i++) {
        TensorInfo *t = model_find_tensor(m, (char *)map[i].name);
        if (!t && map[i].required) 
            slog(ERROR, "Required tensor is missing: %s", map[i].name);
        w->tensors[map[i].role] = t;
    }

    if (!w->tensors[TENSOR_OUTPUT] && w->tensors[TENSOR_TOKEN_EMBD]) {
        w->tensors[TENSOR_OUTPUT] = w->tensors[TENSOR_TOKEN_EMBD];
        slog(WARN, "No output.weight found, using tied embeddings (output = token_embd)");
    }

    w->n_layer = model_count_layers(m);
    w->layers  = layers_weights_load(m, m->arch, w->n_layer);
    return w;
}

/* Read an integer-typed metadata value into *out regardless of which
 * GGUF int type the file uses (u8/i8/u16/i16/u32/i32/u64/i64).  Some
 * writers store split.no / split.count as u16, others as u32, so a
 * single type-specific getter is not enough.  Returns false when the
 * key is absent or not integer-typed. */
static bool model_get_int(Model *m, const char *key, i64 *out) {
    KV *kv = model_find_kv(m, (char *)key);
    if (!kv) return false;
    Cursor c = cursor_at(m->map, m->size, kv->value_pos);
    i64 v;
    switch (kv->type) {
        case GGUF_VALUE_UINT8:  { u8  x; if (!cursor_read(&c, &x, 1)) return false; v = x; break; }
        case GGUF_VALUE_INT8:   { i8  x; if (!cursor_read(&c, &x, 1)) return false; v = x; break; }
        case GGUF_VALUE_UINT16: { u16 x; if (!cursor_read(&c, &x, 2)) return false; v = x; break; }
        case GGUF_VALUE_INT16:  { i16 x; if (!cursor_read(&c, &x, 2)) return false; v = x; break; }
        case GGUF_VALUE_UINT32: { u32 x; if (!cursor_read(&c, &x, 4)) return false; v = x; break; }
        case GGUF_VALUE_INT32:  { i32 x; if (!cursor_read(&c, &x, 4)) return false; v = x; break; }
        case GGUF_VALUE_UINT64: { u64 x; if (!cursor_read(&c, &x, 8)) return false; v = (i64)x; break; }
        case GGUF_VALUE_INT64:  { i64 x; if (!cursor_read(&c, &x, 8)) return false; v = x; break; }
        default: return false;
    }
    *out = v;
    return true;
}

/* Split-GGUF helpers.  A split model stores its shards as separate GGUF
 * files named "...-00001-of-0000N.gguf", each with its own header,
 * metadata, tensor descriptors and mmap'd payload.  We keep every shard
 * mapped and merge the tensor descriptors, resolving each tensor's data
 * pointer into the shard that owns it. */

#define MODEL_PATH_MAX 4096

typedef struct {
    char prefix[MODEL_PATH_MAX];
    char tail[16];
    int index_width;
    int total_width;
    u64 index;
    u64 total;
} SplitPath;

typedef struct {
    u32 version;
    KV *kv;
    u64 n_kv;
    TensorInfo *tensor;
    u64 n_tensor;
    u64 alignment;
} ParsedShard;

static bool split_path_parse(const char *path, SplitPath *sp) {
    size_t len = strlen(path);
    if (len == 0 || len >= MODEL_PATH_MAX) return false;

    size_t of = len;
    for (size_t i = len; i >= 4; i--) {
        if (memcmp(path + i - 4, "-of-", 4) == 0) { of = i - 4; break; }
    }
    if (of == len) return false;

    size_t d0 = of;
    while (d0 > 0 && path[d0 - 1] >= '0' && path[d0 - 1] <= '9') d0--;
    if (d0 == of || d0 == 0 || path[d0 - 1] != '-') return false;
    int index_width = (int)(of - d0);

    size_t t0 = of + 4;
    size_t t1 = t0;
    while (t1 < len && path[t1] >= '0' && path[t1] <= '9') t1++;
    if (t1 == t0) return false;
    int total_width = (int)(t1 - t0);

    if (len - t1 != 5 || memcmp(path + t1, ".gguf", 5) != 0) return false;
    if (index_width >= 32 || total_width >= 32 ||
        d0 >= sizeof(sp->prefix)) return false;

    char buf[32];
    memcpy(buf, path + d0, (size_t)index_width);
    buf[index_width] = '\0';
    char *end = NULL;
    unsigned long long index = strtoull(buf, &end, 10);
    if (!end || *end) return false;

    memcpy(buf, path + t0, (size_t)total_width);
    buf[total_width] = '\0';
    end = NULL;
    unsigned long long total = strtoull(buf, &end, 10);
    if (!end || *end || total == 0 || index == 0 || index > total) return false;

    memcpy(sp->prefix, path, d0);
    sp->prefix[d0] = '\0';
    memcpy(sp->tail, path + t1, len - t1 + 1);
    sp->index_width = index_width;
    sp->total_width = total_width;
    sp->index = (u64)index;
    sp->total = (u64)total;
    return true;
}

static void split_path_build(const SplitPath *sp, u64 index,
                             char *out, size_t outsz) {
    int n = snprintf(out, outsz, "%s%0*llu-of-%0*llu%s",
                     sp->prefix, sp->index_width, (unsigned long long)index,
                     sp->total_width, (unsigned long long)sp->total, sp->tail);
    if (n < 0 || (size_t)n >= outsz)
        slog(ERROR, "Split model shard path is too long");
}

static ModelShard shard_open(const char *path) {
    ModelShard s;
    memset(&s, 0, sizeof(s));
    s.fd = open(path, O_RDONLY);
    if (s.fd == -1) slog_errno("Cannot open model, which path: %s", path);

    struct stat st;
    if (fstat(s.fd, &st) == -1) slog_errno("Cannot stat model");
    if (st.st_size < 32) slog(ERROR, "Model file is too small to be GGUF.");
    s.size = (u64)st.st_size;
    s.map = mmap(NULL, s.size, PROT_READ, MAP_SHARED, s.fd, 0);
    if (s.map == MAP_FAILED) slog_errno("Cannot mmap model");
    return s;
}

/* Parse one GGUF shard, validate its tensor payload bounds and resolve
 * every tensor's data pointer into that shard's mmap. */
static void shard_parse(ModelShard *s, const char *path, ParsedShard *out) {
    Model tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.map = s->map;
    tmp.size = s->size;

    Cursor c = cursor_at(s->map, s->size, 0);
    u32 magic;
    if (!cursor_u32(&c, &magic)) slog(ERROR, c.error);
    if (magic != GGUF_MAGIC) slog(ERROR, "Model is not a GGUF file");
    if (!cursor_u32(&c, &tmp.version)) slog(ERROR, c.error);
    if (tmp.version != GGUF_VALID_VERSION) slog(ERROR, "Only GGUF v3 is supported.");
    if (!cursor_u64(&c, &tmp.n_tensor)) slog(ERROR, c.error);
    if (!cursor_u64(&c, &tmp.n_kv)) slog(ERROR, c.error);

    tmp.kv = kv_load(&tmp, &c);
    tmp.tensor = tensor_load(&tmp, &c);

    u64 data_base = c.post;
    if (data_base % tmp.alignment)
        data_base += tmp.alignment - (data_base % tmp.alignment);

    for (u64 i = 0; i < tmp.n_tensor; i++) {
        TensorInfo *t = &tmp.tensor[i];
        if (data_base > s->size || t->offset > s->size - data_base ||
            t->bytes > s->size - data_base - t->offset)
            slog(ERROR, "Incomplete model: tensor %s in %s exceeds shard size %" PRIu64 ".",
                 get_key_name(t->key), path, s->size);
        t->offset += data_base;
        t->data = s->map + t->offset;
    }

    out->version = tmp.version;
    out->kv = tmp.kv;
    out->n_kv = tmp.n_kv;
    out->tensor = tmp.tensor;
    out->n_tensor = tmp.n_tensor;
    out->alignment = tmp.alignment;
}

/* Verify that the loaded model is a complete, self-contained GGUF:
 *   1. split-shard metadata  — if the base claims split.count > 1, all
 *      shards must have been loaded;
 *   2. required tensors      — every tensor the architecture marks as
 *      required must be present, both top-level and per-layer;
 *   3. payload bounds        — every tensor's data must lie entirely
 *      inside its owning shard (catches truncated files).
 * Any violation is fatal: slog(ERROR) prints and exits the process. */
static void model_completeness_check(Model *m) {
    /* ---- 1. Split-model shard check ---- */
    i64 split_count = 0;
    if (model_get_int(m, "split.count", &split_count) && split_count > 1 &&
        m->n_shard != (u64)split_count)
        slog(ERROR, "Incomplete model: split.count=%d but %" PRIu64
             " shards are loaded.",
             (int)split_count, m->n_shard);

    /* ---- 2. Required tensors ---- */
    int map_count = 0;
    const TensorMapEntry *map = arch_tensor_map(m->arch, &map_count);
    for (int i = 0; i < map_count; i++) {
        if (map[i].required && !model_find_tensor(m, (char *)map[i].name))
            slog(ERROR, "Incomplete model: required tensor %s is missing.",
                 map[i].name);
    }

    int layer_count = 0;
    const LayerTensorMap *lmap = arch_layer_map(m->arch, &layer_count);
    u32 n_layer = model_count_layers(m);
    for (u32 l = 0; l < n_layer; l++) {
        for (int e = 0; e < layer_count; e++) {
            if (!lmap[e].required) continue;
            bool found = false;
            u32 slen = (u32)strlen(lmap[e].suffix);
            for (u64 i = 0; i < m->n_tensor && !found; i++) {
                u32 tn;
                const char *suffix;
                u32 suffix_len;
                if (!layer_tensor_parse(&m->tensor[i].key, &tn, &suffix, &suffix_len))
                    continue;
                if (tn == l && slen == suffix_len &&
                    memcmp(suffix, lmap[e].suffix, slen) == 0)
                    found = true;
            }
            if (!found) {
                char name[96];
                snprintf(name, sizeof(name), "blk.%u.%s.weight", l,
                         lmap[e].suffix);
                slog(ERROR, "Incomplete model: required tensor %s is missing.",
                     name);
            }
        }
    }

    /* ---- 3. Tensor payload bounds ---- */
    for (u64 i = 0; i < m->n_tensor; i++) {
        TensorInfo *t = &m->tensor[i];
        if (t->shard >= m->n_shard)
            slog(ERROR, "Incomplete model: tensor %s refers to missing shard %u.",
                 get_key_name(t->key), t->shard);
        ModelShard *s = &m->shards[t->shard];
        if (t->offset > s->size || t->bytes > s->size - t->offset)
            slog(ERROR, "Incomplete model: tensor %s (offset=%" PRIu64
                 ", bytes=%" PRIu64 ") exceeds shard %u size %" PRIu64 ".",
                 get_key_name(t->key), t->offset, t->bytes, t->shard, s->size);
    }
}

/* Load a GGUF v3 model: open + mmap the first (or only) shard, detect a
 * split model, mmap all sibling shards, merge their tensor descriptors
 * and detect the architecture. */
Model *model_load(const char *path) {
    Model *m = smalloc(sizeof(*m));
    m->fd = -1;

    ModelShard probe = shard_open(path);
    ParsedShard p;
    shard_parse(&probe, path, &p);

    Model pm;
    memset(&pm, 0, sizeof(pm));
    pm.map = probe.map;
    pm.size = probe.size;
    pm.kv = p.kv;
    pm.n_kv = p.n_kv;

    i64 split_no = -1, split_count = 0;
    model_get_int(&pm, "split.no", &split_no);
    bool has_split_count = model_get_int(&pm, "split.count", &split_count);

    if (!has_split_count || split_count <= 1) {
        m->shards = smalloc(sizeof(*m->shards));
        m->shards[0] = probe;
        m->n_shard = 1;
        m->fd = probe.fd;
        m->map = probe.map;
        m->size = probe.size;
        m->version = p.version;
        m->n_kv = p.n_kv;
        m->n_tensor = p.n_tensor;
        m->alignment = p.alignment;
        m->kv = p.kv;
        m->tensor = p.tensor;
        for (u64 i = 0; i < m->n_tensor; i++) m->tensor[i].shard = 0;

        m->arch = model_detect_arch(m);
        model_completeness_check(m);
        return m;
    }

    if (split_count > 4096)
        slog(ERROR, "Unsupported split.count=%d", (int)split_count);

    SplitPath sp;
    if (!split_path_parse(path, &sp) || sp.total != (u64)split_count)
        slog(ERROR, "Split model needs %d parts, but filename '%s' does not "
             "encode a matching -00001-of-%05d.gguf shard sequence.",
             (int)split_count, path, (int)split_count);

    /* Re-open every shard in order; shard 0 supplies all metadata. */
    munmap(probe.map, probe.size);
    close(probe.fd);
    sfree(p.kv);
    sfree(p.tensor);

    m->shards = smalloc((size_t)split_count * sizeof(*m->shards));
    m->n_shard = (u64)split_count;
    m->n_tensor = 0;
    m->tensor = NULL;

    for (u64 i = 0; i < m->n_shard; i++) {
        char shard_path[MODEL_PATH_MAX];
        split_path_build(&sp, i + 1, shard_path, sizeof(shard_path));

        ModelShard s = shard_open(shard_path);
        ParsedShard parsed;
        shard_parse(&s, shard_path, &parsed);

        Model sm;
        memset(&sm, 0, sizeof(sm));
        sm.map = s.map;
        sm.size = s.size;
        sm.kv = parsed.kv;
        sm.n_kv = parsed.n_kv;
        i64 no = -1, count = 0;
        if (!model_get_int(&sm, "split.no", &no) ||
            !model_get_int(&sm, "split.count", &count) ||
            count != split_count || no != (i64)i)
            slog(ERROR, "Incomplete model: shard %s reports split.no=%" PRId64
                 ", split.count=%" PRId64 ", expected %llu of %d.",
                 shard_path, no, count,
                 (unsigned long long)(i + 1), (int)split_count);

        if (i == 0) {
            m->fd = s.fd;
            m->map = s.map;
            m->size = s.size;
            m->version = parsed.version;
            m->n_kv = parsed.n_kv;
            m->alignment = parsed.alignment;
            m->kv = parsed.kv;
        } else {
            sfree(parsed.kv);
        }

        u64 old_count = m->n_tensor;
        m->tensor = srealloc(m->tensor,
                             (size_t)(old_count + parsed.n_tensor) * sizeof(*m->tensor));
        if (parsed.n_tensor)
            memcpy(&m->tensor[old_count], parsed.tensor,
                   (size_t)parsed.n_tensor * sizeof(*m->tensor));
        for (u64 t = old_count; t < old_count + parsed.n_tensor; t++)
            m->tensor[t].shard = (u32)i;
        m->n_tensor = old_count + parsed.n_tensor;
        sfree(parsed.tensor);
        m->shards[i] = s;
    }

    for (u64 i = 0; i < m->n_tensor; i++) {
        for (u64 j = i + 1; j < m->n_tensor; j++) {
            if (key_eq(m->tensor[i].key, m->tensor[j].key))
                slog(ERROR, "Incomplete model: duplicate tensor %s across shards.",
                     get_key_name(m->tensor[i].key));
        }
    }

    m->arch = model_detect_arch(m);
    model_completeness_check(m);
    return m;
}

/* Print a model summary: header, metadata KVs and tensor list. */
static void model_summary(Model *m) {
    /* ---- Header ---- */
    const char *arch_name = m->arch_name[0] ? m->arch_name : "unknown";
    fprintf(stdout, "Header:\n\tversion=%u  tensors=%" PRIu64 "  kvs=%" PRIu64
         "  alignment=%" PRIu64 "  arch=%s",
         m->version, m->n_tensor, m->n_kv, m->alignment, arch_name);

    /* ---- Metadata ---- */
    fprintf(stdout, "\nMetadata:\n");
    for (u64 i = 0; i < m->n_kv; i++) {
        KV *kv = &m->kv[i];
        fprintf(stdout, "\t-|%-45s", get_key_name(kv->key));
        Cursor c = cursor_at(m->map, m->size, kv->value_pos);
        switch (kv->type) {
            case GGUF_VALUE_UINT32: {
                u32 v = 0;
                cursor_u32(&c, &v);
                fprintf(stdout, "\t\t= %d\n", v);
                break;
            }
            case GGUF_VALUE_UINT64: {
                u64 v = 0;
                cursor_u64(&c, &v);
                fprintf(stdout, "\t\t= %"PRIu64 "\n", v);
                break;
            }
            case GGUF_VALUE_FLOAT32: {
                float v = 0;
                cursor_float(&c, &v);
                fprintf(stdout, "\t\t= %.2f\n", v);
                break;
            }
            case GGUF_VALUE_STRING: {
                Key v = {0};
                cursor_key(&c, &v);
                fprintf(stdout, "\t\t= %s\n", get_key_name(v));
                break;
            }
            case GGUF_VALUE_ARRAY: {
                u32 item_type;
                u64 len;
                cursor_u32(&c, &item_type);
                cursor_u64(&c, &len);
                fprintf(stdout, "\t\t= [%s * %"PRIu64"]\n", gguf_value_type_name(item_type), len);
                break;
            }
            default: {
                printf("\t\t--\n");
                break;
            }
        }
    }

    /* ---- Tensor summary ---- */
    u64 total_bytes = 0;
    for (u64 i = 0; i < m->n_tensor; i++) {
        TensorInfo *t = &m->tensor[i];
        total_bytes += t->bytes;
    }
    fprintf(stdout, "Tensors:\n\tcount=%" PRIu64 "  total_bytes=%" PRIu64 " (%.2f GB)\n",
         m->n_tensor, total_bytes, size_convert(total_bytes, GB));
    for (u64 i = 0; i < m->n_tensor; i++) {
        TensorInfo *t = &m->tensor[i];
        fprintf(stdout, "\t-|%-45s", get_key_name(t->key));
        fprintf(stdout, "\t\t= (%s)", gguf_types[t->type].name);
        fprintf(stdout, "[");
        for (u32 j = 0; j < t->ndim; j++) {
            fprintf(stdout, "%llu", (unsigned long long)t->dim[j]);
            if (j < t->ndim - 1) fprintf(stdout, ",");
        }
        fprintf(stdout, "]\n");
    }
}


/* Release every mapped shard and the model's descriptor arrays. */
void model_close(Model *m) {
    if (!m) return;
    if (m->shards) {
        for (u64 i = 0; i < m->n_shard; i++) {
            if (m->shards[i].map && m->shards[i].map != MAP_FAILED)
                munmap(m->shards[i].map, m->shards[i].size);
            if (m->shards[i].fd >= 0)
                close(m->shards[i].fd);
        }
        sfree(m->shards);
    }
    sfree(m->kv);
    sfree(m->tensor);
    sfree(m);
}

/* Open the engine: take the instance lock, then load the model,
 * vocab (unless inspect-only) and weights. */
Engine *engine_open(EngineOptons *opts) {
    Engine *en = smalloc(sizeof(*en));
    en->auto_gpu_layers = -1;
    acquire_instance_lock();
    en->model = model_load(opts->model_path);
    if (!opts->inspect) en->vocab = vocab_load(en->model);
    en->weights = weights_load(en->model);
    return en;
}

/* Print the summary of the loaded model. */
void engine_summary(Engine *en) {
    model_summary(en->model);
}

/* Emit one model-info line to stdout or the logger. */
static void model_info_line(bool use_slog, const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    if (use_slog) {
        if (buf[0]) slog(INFO, "%s", buf);
    } else {
        printf("%s\n", buf);
    }
}

/* Print a compact model summary, in the spirit of llama.cpp's CLI.
 * `use_slog` routes lines through the logger (server); otherwise they
 * go straight to stdout (chat, which suppresses INFO logs). */
void engine_print_info(Engine *en, Session *s, const char *path, bool use_slog) {
    Model      *m   = en->model;
    ArchConfig *cfg = &s->cfg;

    u64 n_params = 0;
    u64 weight_bytes = 0;
    for (u64 i = 0; i < m->n_tensor; i++) {
        n_params     += m->tensor[i].n_element;
        weight_bytes += m->tensor[i].bytes;
    }

#define INFO_LINE(...) model_info_line(use_slog, __VA_ARGS__)
    INFO_LINE("");
    INFO_LINE("model:       %s", path ? path : "-");
    INFO_LINE("arch:        %s", m->arch_name[0] ? m->arch_name : "unknown");
    INFO_LINE("vocab:       %u tokens", cfg->n_vocab);
    INFO_LINE("context:     %u tokens", s->ctx_size);
    INFO_LINE("embd:        %u", cfg->n_embd);
    INFO_LINE("layers:      %u", cfg->n_layer);
    INFO_LINE("heads:       %u (kv %u, dim %u)",
              cfg->n_head, cfg->n_kv_head, cfg->head_dim);
    INFO_LINE("params:      %.2f B", (double)n_params / 1e9);
    INFO_LINE("size:        %.2f GB (%" PRIu64 " bytes)",
              size_convert(weight_bytes, GB), weight_bytes);
    INFO_LINE("tensors:     %" PRIu64 " (alignment %" PRIu64 ")",
              m->n_tensor, m->alignment);
    if (en->vocab) {
        INFO_LINE("tokens:      bos=%d eos=%d",
                  en->vocab->bos_id, en->vocab->eos_id);
    }
    INFO_LINE("");
#undef INFO_LINE
}

/* Close the engine: shut down the GPU path, free vocab and model. */
void engine_close(Engine *en) {
    if (!en) return;
#ifdef GPU_BUILD
    gpu_shutdown(); /* free cached device weight buffers */
#endif
#ifdef METAL_BUILD
    metal_op_shutdown(); /* free graph-op caches (KV/state/weights) */
    metal_shutdown();    /* free cached device weight buffers */
#endif
    vocab_free(en->vocab);
    model_close(en->model);
}

/* Derive the architecture config (embedding size, head counts, RoPE,
 * MLA dims) from model metadata and weight tensor shapes. */
void arch_config_init(Engine *en, ArchConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    Weights *w = en->weights;
    Vocab   *v = en->vocab;

    /* Common defaults derived from weights / vocab. */
    cfg->n_layer = w->n_layer;
    cfg->n_vocab = v ? v->n_vocab : 0;

    /* Derive n_embd from token_embd tensor dims.
     * GGUF files may store the weight as [n_embd,n_vocab] or [n_vocab,n_embd].
     * Use n_vocab to disambiguate: the other dimension is n_embd. */
    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    if (te && te->ndim >= 2) {
        if (te->dim[0] == cfg->n_vocab) cfg->n_embd = (u32)te->dim[1];
        else if (cfg->n_vocab > 0 && te->dim[0] >= cfg->n_vocab &&
                 te->dim[1] < cfg->n_vocab) cfg->n_embd = (u32)te->dim[1];
        else cfg->n_embd = (u32)te->dim[0];
    } else if (te && te->ndim == 1)
        cfg->n_embd = (u32)te->dim[0];
    if (cfg->n_embd == 0 && cfg->n_vocab > 0)
        cfg->n_embd = cfg->n_vocab; /* ultimate fallback */

    /* Use the architecture name stored in the model (e.g. "qwen35")
     * as the metadata key prefix; fall back to the generic prefix
     * derived from the arch enum for older models. */
    const char *pfx = en->model->arch_name[0] ? en->model->arch_name
                                              : arch_key_prefix(en->model->arch);

    /* Helper: try reading an i32 metadata key for this arch.
     * Try the arch-name prefix first, then the generic prefix. */
    i32 v32;
    #define TRY_I32(suffix, field) do {                                 \
        char k[96];                                                     \
        int  n = snprintf(k, sizeof(k), "%s.%s", pfx, suffix);          \
        if (n > 0 && (size_t)n < sizeof(k))                             \
            if (model_get_i32(en->model, k, &v32))                      \
                cfg->field = (u32)v32;                                  \
        /* Also try the generic arch prefix if different from pfx */    \
        if (cfg->field == 0) {                                          \
            const char *gpfx = arch_key_prefix(en->model->arch);        \
            if (strcmp(gpfx, pfx) != 0) {                               \
                n = snprintf(k, sizeof(k), "%s.%s", gpfx, suffix);      \
                if (n > 0 && (size_t)n < sizeof(k))                     \
                    if (model_get_i32(en->model, k, &v32))              \
                        cfg->field = (u32)v32;                          \
            }                                                           \
        }                                                               \
    } while(0)

    /* Attention head count.  Inkling stores these as per-layer arrays. */
    TRY_I32("attention.head_count",     n_head);
    if (cfg->n_head == 0) {
        char k[96];
        int n = snprintf(k, sizeof(k), "%s.attention.head_count", pfx);
        if (n > 0 && (size_t)n < sizeof(k) && model_get_i32_at(en->model, k, 0, &v32))
            cfg->n_head = (u32)v32;
    }

    /* KV head count (GQA support). */
    TRY_I32("attention.head_count_kv",  n_kv_head);
    if (cfg->n_kv_head == 0) {
        char k[96];
        int n = snprintf(k, sizeof(k), "%s.attention.head_count_kv", pfx);
        if (n > 0 && (size_t)n < sizeof(k) && model_get_i32_at(en->model, k, 0, &v32))
            cfg->n_kv_head = (u32)v32;
    }
    if (cfg->n_kv_head == 0) cfg->n_kv_head = cfg->n_head; /* MHA fallback */

    /* Head dimension (Q). */
    TRY_I32("attention.head_dim",       head_dim);

    /* KV head dimension (may differ from Q head_dim in Qwen3.5 etc.). */
    TRY_I32("attention.key_length",      kv_head_dim);

    /* Fallback: prefer kv_head_dim if head_dim not explicitly given
     * (Qwen3.5 models store key_length but not head_dim in metadata). */
    if (cfg->head_dim == 0 && cfg->kv_head_dim > 0)
        cfg->head_dim = cfg->kv_head_dim;
    else if (cfg->head_dim == 0 && cfg->n_head > 0)
        cfg->head_dim = cfg->n_embd / cfg->n_head;

    if (cfg->kv_head_dim == 0) cfg->kv_head_dim = cfg->head_dim;

    /* Partial RoPE dimension (Qwen3.5 uses 64 of 256 head dims). */
    TRY_I32("rope.dimension_count",      rope_dim);
    /* Default to head_dim (full RoPE) when not specified. */
    if (cfg->rope_dim == 0) cfg->rope_dim = cfg->head_dim;

    /* ---- DeepSeek MLA ---- */
    TRY_I32("attention.kv_lora_rank",     kv_lora_rank);
    TRY_I32("attention.qk_nope_head_dim", qk_nope_head_dim);
    TRY_I32("attention.qk_rope_head_dim", qk_rope_head_dim);

    #undef TRY_I32

    slog(INFO, "ArchConfig: arch=%s n_embd=%u n_head=%u n_kv_head=%u head_dim=%u kv_head_dim=%u rope_dim=%u n_layer=%u n_vocab=%u",
         arch_key_prefix(en->model->arch), cfg->n_embd, cfg->n_head,
         cfg->n_kv_head, cfg->head_dim, cfg->kv_head_dim, cfg->rope_dim,
         cfg->n_layer, cfg->n_vocab);

    if (cfg->kv_lora_rank)
        slog(INFO, "ArchConfig MLA: kv_lora_rank=%u qk_nope_head_dim=%u qk_rope_head_dim=%u",
             cfg->kv_lora_rank, cfg->qk_nope_head_dim, cfg->qk_rope_head_dim);
}

/* Read the context length advertised by the GGUF metadata.  Most models
 * store it as "<arch>.context_length"; fall back to the generic
 * architecture prefix and finally to "general.context_length". */
static u32 model_context_length(Model *m) {
    const char *pfx  = m->arch_name[0] ? m->arch_name
                                      : arch_key_prefix(m->arch);
    const char *gpfx = arch_key_prefix(m->arch);
    const char *prefixes[3];
    int n = 0;
    prefixes[n++] = pfx;
    if (strcmp(gpfx, pfx) != 0) prefixes[n++] = gpfx;
    prefixes[n++] = "general";

    i64 value = 0;
    for (int i = 0; i < n; i++) {
        char key[96];
        int len = snprintf(key, sizeof(key), "%s.context_length", prefixes[i]);
        if (len <= 0 || (size_t)len >= sizeof(key)) continue;
        if (model_get_int(m, key, &value) && value > 0)
            return value > UINT32_MAX ? UINT32_MAX : (u32)value;
    }
    return 0;
}

/* Bytes of the distinct weight tensors belonging to one layer. */
static size_t layer_weight_bytes(LayerWeights *lw) {
    size_t bytes = 0;
    for (int t = 0; t < TENSOR_COUNT; t++) {
        TensorInfo *ti = lw->tensors[t];
        if (!ti) continue;
        bool dup = false;
        for (int u = 0; u < t; u++)
            if (lw->tensors[u] == ti) { dup = true; break; }
        if (!dup) bytes += (size_t)ti->bytes;
    }
    return bytes;
}

/* Architectures whose layer tensor map is intentionally empty (e.g.
 * Inkling-2 resolves tensors directly from names) still need a useful
 * per-layer weight estimate for the GPU auto-fit. */
static size_t estimated_layer_bytes(Engine *en) {
    Weights *w = en->weights;
    if (!en || !en->model || !w || w->n_layer == 0) return 0;
    size_t total = 0;
    for (u64 i = 0; i < en->model->n_tensor; i++) {
        Key *k = &en->model->tensor[i].key;
        if (k->len > 4 && memcmp(k->content, "blk.", 4) == 0)
            total += (size_t)en->model->tensor[i].bytes;
    }
    return total / w->n_layer;
}

/* Upper bound on the weights that will live in device memory for a
 * given offload depth.  A negative depth means the auto-fit may place
 * every layer on the device, so count the whole model. */
static size_t gpu_weight_bytes(Engine *en, ArchConfig *cfg, int n_gpu_layers) {
    Weights *w = en->weights;
    if (!w || n_gpu_layers == 0) return 0;

    u32 L = cfg->n_layer;
    if (n_gpu_layers < 0 || (u32)n_gpu_layers >= L) {
        size_t total = 0;
        for (u64 i = 0; i < en->model->n_tensor; i++)
            total += (size_t)en->model->tensor[i].bytes;
        return total;
    }

    size_t total = 0;
    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    if (te) total += (size_t)te->bytes;
    size_t fallback = estimated_layer_bytes(en);
    for (u32 l = 0; l < (u32)n_gpu_layers && l < L; l++) {
        size_t lw = (en->model->arch == ARCH_INKLING2)
                  ? fallback : layer_weight_bytes(&w->layers[l]);
        total += lw ? lw : fallback;
    }
    return total;
}

/* True when the layer carries an attention KV cache (hybrid SSM layers
 * use attn_qkv but have no K/V tensors and are skipped). */
static bool layer_has_kv_cache(LayerWeights *lw) {
    if (lw->tensors[TENSOR_ATTN_K]) return true;
    if (lw->tensors[TENSOR_ATTN_QKV] && !lw->tensors[TENSOR_SSM_CONV1D])
        return true;
    return false;
}

/* KV-cache growth per context token for one session, matching the
 * allocation performed by graph_build(). */
static size_t kv_cache_bytes_per_token(Engine *en, ArchConfig *cfg,
                                       int n_gpu_layers) {
    u32 L = cfg->n_layer;
    u32 limit = (n_gpu_layers < 0 || (u32)n_gpu_layers >= L)
              ? L : (u32)n_gpu_layers;

    if (en->model->arch == ARCH_DEEPSEEK) {
        u64 rank = cfg->kv_lora_rank ? cfg->kv_lora_rank : 1;
        u64 floats = (u64)cfg->head_dim + 4 * rank + 2;
        return (size_t)floats * sizeof(float) * limit;
    }

    size_t per_layer = (size_t)cfg->n_kv_head * cfg->kv_head_dim
                     * sizeof(float) * 2;
    u32 layers = 0;
    for (u32 l = 0; l < limit; l++)
        if (layer_has_kv_cache(&en->weights->layers[l])) layers++;
    return per_layer * layers;
}

/* Available device-memory budget after reserving room for the driver
 * context and keeping 10% headroom. */
static size_t gpu_memory_budget(size_t free_b) {
    size_t reserve = (size_t)384 << 20;
    size_t budget  = free_b > reserve ? free_b - reserve : 0;
    return budget / 10 * 9;
}

#if defined(GPU_BUILD)
/* Number of leading layers that fit when the session uses `ctx_size`
 * context tokens.  This is the single source of truth for both the
 * context-size auto-fit and session_auto_gpu_layers(), so the two can
 * never disagree.  n_parallel slots each own a KV cache and an arena;
 * weights are shared through the global device cache. */
static int gpu_layers_fit_at(Engine *en, ArchConfig *cfg, u32 ctx_size,
                             u32 n_ubatch, int n_parallel, size_t free_b) {
    if (n_parallel < 1) n_parallel = 1;
    Weights *w = en->weights;
    u32 L = cfg->n_layer;
    if (!w || !w->layers || L == 0 || free_b == 0) return 0;

    size_t budget = gpu_memory_budget(free_b);
    size_t used = 0;
    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    if (te) used += (size_t)te->bytes;

    size_t slots = (size_t)n_parallel;
    size_t kv = (size_t)ctx_size * cfg->n_kv_head * cfg->kv_head_dim
              * sizeof(float) * 2 * slots;
    u32 arena_rows = n_ubatch ? n_ubatch : ctx_size;
    double arena_full = (double)arena_rows * cfg->n_embd * sizeof(float)
                      * 36.0 * (double)slots;
    size_t arena_layer = (size_t)(arena_full / (double)L);

    size_t fallback = estimated_layer_bytes(en);
    int n = 0;
    for (u32 l = 0; l < L; l++) {
        size_t lw = (en->model->arch == ARCH_INKLING2)
                  ? fallback : layer_weight_bytes(&w->layers[l]);
        if (!lw) lw = fallback;
        bool attn = w->layers[l].tensors[TENSOR_ATTN_K] != NULL;
        size_t add = lw + (attn ? kv : 0) + arena_layer;
        if (used + add > budget) break;
        used += add;
        n++;
    }
    if (n == (int)L) {
        TensorInfo *tout = w->tensors[TENSOR_OUTPUT];
        size_t extra = tout ? (size_t)tout->bytes : 0;
        if (used + extra > budget) n--;
    }
    return n;
}
#endif /* GPU_BUILD */

u32 engine_auto_ctx_size(Engine *en, u32 n_ubatch, int n_gpu_layers,
                         int n_parallel) {
    if (!en) return DEFAULT_CTX_SIZE;
    if (n_parallel < 1) n_parallel = 1;

    u32 model_ctx = model_context_length(en->model);
    if (model_ctx == 0) model_ctx = DEFAULT_CTX_SIZE;

    /* CPU-only (or no usable device): the model's full context is the
     * only sensible default. */
    if (n_gpu_layers == 0) return model_ctx;
#if defined(GPU_BUILD)
    if (!gpu_available()) return model_ctx;
#elif defined(METAL_BUILD)
    if (!metal_available()) return model_ctx;
#else
    return model_ctx;
#endif

    size_t free_b = 0, total_b = 0;
#if defined(GPU_BUILD)
    gpu_mem_info(&free_b, &total_b);
#elif defined(METAL_BUILD)
    metal_mem_info(&free_b, &total_b);
#endif
    (void)total_b;
    if (free_b == 0) return model_ctx;

    ArchConfig cfg;
    arch_config_init(en, &cfg);
    if (cfg.n_embd == 0) return model_ctx;

#if defined(GPU_BUILD)
    /* Auto offload: pick the largest context for which every layer fits
     * on the device, so the resolved -ngl is always L/L.  Use the same
     * estimator as session_auto_gpu_layers() to make that guarantee
     * exact. */
    if (n_gpu_layers < 0) {
        int L = (int)cfg.n_layer;
        if (L <= 0) return model_ctx;

        u32 ctx;
        int fit = gpu_layers_fit_at(en, &cfg, model_ctx, n_ubatch,
                                    n_parallel, free_b);
        if (fit >= L) {
            ctx = model_ctx;
        } else if (gpu_layers_fit_at(en, &cfg, 1, n_ubatch,
                                     n_parallel, free_b) < L) {
            /* Even one token cannot fit all layers: the model itself is
             * too large for the device.  Keep a usable context and let
             * the normal partial-offload path handle it. */
            ctx = n_ubatch > DEFAULT_CTX_SIZE ? n_ubatch : DEFAULT_CTX_SIZE;
            if (ctx > model_ctx) ctx = model_ctx;
            if (ctx == 0) ctx = 1;
            slog(WARN, "Context auto: cannot fit all %d layers in %.1f MB "
                 "even at ctx=1; falling back to ctx=%u with partial offload",
                 L, (double)free_b / 1048576.0, ctx);
        } else {
            u32 lo = 1, hi = model_ctx;
            while (lo < hi) {
                u32 mid = lo + (hi - lo + 1) / 2;
                if (gpu_layers_fit_at(en, &cfg, mid, n_ubatch,
                                      n_parallel, free_b) >= L)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            ctx = lo;
            if (ctx > 256) ctx = ctx / 256 * 256;
            if (ctx == 0) ctx = 1;
        }

        slog(INFO, "Context auto: model=%u free=%.1f MB slots=%d -> "
             "ctx=%u, GPU layers=%d/%d",
             model_ctx, (double)free_b / 1048576.0, n_parallel, ctx,
             gpu_layers_fit_at(en, &cfg, ctx, n_ubatch, n_parallel, free_b),
             L);
        return ctx;
    }
#endif

    size_t kv_per_token = kv_cache_bytes_per_token(en, &cfg, n_gpu_layers);
    if (kv_per_token == 0) return model_ctx;

    size_t weights = gpu_weight_bytes(en, &cfg, n_gpu_layers);
    u32 arena_rows = n_ubatch ? n_ubatch : model_ctx;
    size_t arena = (size_t)((double)arena_rows * cfg.n_embd *
                            sizeof(float) * 36.0 * (double)n_parallel);

    size_t budget = gpu_memory_budget(free_b);

    size_t fixed = weights + arena;
    u64 fit = budget > fixed
            ? (u64)(budget - fixed) / ((u64)kv_per_token * (u64)n_parallel)
            : 0;

    u32 low = n_ubatch ? n_ubatch : 512;
    if (low > model_ctx) low = model_ctx;
    if (low == 0) low = 1;

    u32 ctx;
    if (fit >= model_ctx) {
        ctx = model_ctx;
    } else {
        ctx = fit > UINT32_MAX ? UINT32_MAX : (u32)fit;
        if (ctx > 256) ctx = ctx / 256 * 256;
        if (ctx < low) ctx = low;
        if (ctx > model_ctx) ctx = model_ctx;
    }

    slog(INFO, "Context auto: model=%u free=%.1f MB budget=%.1f MB "
         "weights=%.1f MB kv/token=%.1f KB slots=%d -> ctx=%u",
         model_ctx, (double)free_b / 1048576.0,
         (double)budget / 1048576.0, (double)weights / 1048576.0,
         (double)kv_per_token / 1024.0, n_parallel, ctx);
    return ctx;
}


#if defined(GPU_BUILD)
/* Approximate how many leading layers fit in the available device
 * memory: per-layer weights + (attention layers only) KV + a share of
 * the activation arena, leaving headroom for the CUDA context.
 *
 * `n_parallel` is the number of request slots that will each own their
 * own KV cache and activation arena.  Those two costs are therefore
 * multiplied by n_parallel when budgeting; weights are shared through
 * the global device weight cache and counted only once.
 *
 * The result is cached on the Engine: it must be computed before the
 * first session allocates device memory, otherwise later slots would
 * see a reduced free-memory figure and pick a different depth. */
static int session_auto_gpu_layers(Session *s, int n_parallel) {
    if (n_parallel < 1) n_parallel = 1;

    Engine *en = s->en;
    if (en->auto_gpu_layers >= 0 &&
        en->auto_gpu_layers_ctx      == s->ctx_size &&
        en->auto_gpu_layers_ubatch   == s->n_ubatch &&
        en->auto_gpu_layers_parallel == n_parallel)
        return en->auto_gpu_layers;

    size_t free_b = 0, total_b = 0;
    gpu_mem_info(&free_b, &total_b);
    (void)total_b;
    if (free_b == 0) return 0;

    u32 L = s->cfg.n_layer;
    int n = gpu_layers_fit_at(s->en, &s->cfg, s->ctx_size, s->n_ubatch,
                              n_parallel, free_b);
    slog(INFO, "GPU auto: free=%.1f MB budget=%.1f MB slots=%d -> " "n_gpu_layers=%d/%u",
         (double)free_b / 1048576.0,
         (double)gpu_memory_budget(free_b) / 1048576.0,
         n_parallel, n, L);

    en->auto_gpu_layers          = n;
    en->auto_gpu_layers_ctx      = s->ctx_size;
    en->auto_gpu_layers_ubatch   = s->n_ubatch;
    en->auto_gpu_layers_parallel = n_parallel;

    return n;
}
#endif /* GPU_BUILD */

static void session_resolve_gpu_layers(Session *s, int requested,
                                       int n_parallel) {
    (void)n_parallel;
#if defined(GPU_BUILD)
    if (!gpu_available()) {
        if (requested > 0)
            slog(WARN, "GPU requested but no usable CUDA device; using CPU");
        s->n_gpu_layers = 0;
        return;
    }
    int L   = (int)s->cfg.n_layer;
    int fit = session_auto_gpu_layers(s, n_parallel);
    if (requested < 0) {
        s->n_gpu_layers = fit;
    } else {
        int want = requested > L ? L : requested;
        if (want > fit)
            slog(WARN, "-ngl %d exceeds the estimated budget (%d) at ctx=%u; "
                 "planning may fail", want, fit, s->ctx_size);
        s->n_gpu_layers = want;
    }
#elif defined(METAL_BUILD)
    if (!metal_available()) { s->n_gpu_layers = 0; return; }
    int L = (int)s->cfg.n_layer;
    if (requested < 0) {
        s->n_gpu_layers = L;
    } else if (requested > 0 && requested < L) {
        slog(WARN, "Metal partial offload is not supported; using full GPU");
        s->n_gpu_layers = L;
    } else {
        s->n_gpu_layers = requested > 0 ? L : 0;
    }
#else
    (void)requested;
    s->n_gpu_layers = 0;
#endif
}

/* Create a session: sampling parameters, thread pool, architecture
 * config, and the ops table for the detected architecture.
 * n_gpu_layers: <0 auto-fit, 0 CPU-only, >0 number of leading layers
 * to place on the GPU.
 * n_parallel: number of concurrent sessions that will share the model;
 * the auto-fit budget reserves n_parallel copies of per-session state. */
Session *session_create(Engine *en, u32 ctx_size, u32 n_ubatch,
                        int nthreads, int n_gpu_layers, int n_parallel) {
    if (!en || ctx_size == 0) return NULL;

    Session *s = smalloc(sizeof(*s));
    s->en                = en;
    s->ctx_size          = ctx_size;
    if (n_ubatch == 0 || n_ubatch > ctx_size) n_ubatch = ctx_size;
    s->n_ubatch          = n_ubatch;
    s->n_gpu_layers      = n_gpu_layers;
    s->sample.temperature       = DEFAULT_TEMPERATURE;
    s->sample.top_p             = DEFAULT_TOP_P;
    s->sample.top_k             = DEFAULT_TOP_K;
    s->sample.min_p             = DEFAULT_MIN_P;
    s->sample.repeat_penalty    = DEFAULT_REPEAT_PENALTY;
    s->sample.repeat_last_n     = DEFAULT_REPEAT_LAST_N;
    s->sample.frequency_penalty = 0.0f;
    s->sample.presence_penalty  = 0.0f;
    s->max_tokens        = 0;
    s->no_think          = false;
    s->pthreads          = pthreads_create(nthreads);

    /* Fill architecture config from model metadata. */
    arch_config_init(en, &s->cfg);

    /* Resolve -ngl before ops.init(): recurrent state buffers are
     * allocated on the backend their layer will execute on. */
    session_resolve_gpu_layers(s, n_gpu_layers, n_parallel);

    /* Bind the right ops table. */
    switch (en->model->arch) {
        case ARCH_LLAMA:     s->ops = llama_ops;     break;
        case ARCH_QWEN2:     s->ops = qwen25_ops;    break;
        case ARCH_QWEN3:     s->ops = qwen35_ops;    break;
        case ARCH_QWEN4EXP:  s->ops = qwen4exp_ops;  break;
        case ARCH_DEEPSEEK:  s->ops = deepseek_ops;  break;
        case ARCH_FALCON:    s->ops = falcon_ops;    break;
        case ARCH_FALCON_H1: s->ops = falcon_h1_ops; break;
        case ARCH_GEMMA3:    s->ops = gemma3_ops;    break;
        case ARCH_INKLING2:  s->ops = inkling2_ops;  break;
        default:
            slog(WARN, "Unknown architecture, falling back to llama.");
            s->ops = llama_ops;
            break;
    }

    /* Architecture-specific initialisation (allocates cache,
     * token buffer, logits). */
    if (!s->ops.init(s)) {
        slog(WARN, "Session init failed — cleaning up.");
        sfree(s);
        return NULL;
    }

    slog(INFO, "Session created: ctx_size=%u n_ubatch=%u n_layer=%u n_embd=%u "
         "n_head=%u head_dim=%u",
         s->ctx_size, s->n_ubatch, s->cfg.n_layer, s->cfg.n_embd,
         s->cfg.n_head, s->cfg.head_dim);

    return s;
}

/* Destroy a session: free the thread pool and arch-specific state. */
void session_free(Session *s) {
    if (!s) return;
    pthreads_destroy(s->pthreads);
    if (s->ops.free) s->ops.free(s);
    sfree(s);
}

