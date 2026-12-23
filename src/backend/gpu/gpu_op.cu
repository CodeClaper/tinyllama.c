/*
 * gpu_op.cu — CUDA graph operators (device twins of graph.c's op_table).
 *
 * The graph executor runs with the arena, the KV cache (both built into
 * the graph plan), the Gated DeltaNet state buffers and the token ids
 * all resident in VRAM, so activations flow device-to-device and no
 * per-op H2D/D2H takes place.  Weights are the only host-originated
 * data: they are served from gpu.cu's persistent device cache through
 * the gpu_*_dev() primitives in gpu.h (uploaded once on first use).
 *
 * Every op function mirrors its CPU twin in graph.c op-for-op — same
 * indexing, same math order, same params[] layout — with the loops
 * re-expressed as kernels.  CUDA errors are fatal via CHECK();
 * structural problems return false so the executor can abort.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <string.h>

#include "../../def.h"
#include "gpu.h"
#include "gpu_op.h"

extern "C" {
#include "../../model/model.h"
#include "../../core.h"
#include "../../mm.h"
#include "../../slog.h"
#include "../cpu/cpu_op.h"
}

/* ================================================================
 * Launch plumbing + context accessors
 * ================================================================ */

#define GPU_OP_THREADS   256
#define GPU_OP_MAX_BLOCKS 65535u

static inline unsigned op_block_count(u64 n) {
    u64 want = (n + GPU_OP_THREADS - 1) / GPU_OP_THREADS;
    return (unsigned)(want < GPU_OP_MAX_BLOCKS ? want : GPU_OP_MAX_BLOCKS);
}

/* Mirror op_src()/op_param() in graph.c. */
static inline float *op_src(const OpCtx *c, int k) {
    return (float *)c->node->src[k]->data;
}
static inline u32 op_param(const OpCtx *c, int k) {
    return c->node->params[k];
}

/* Output width of a node, mirroring graph.c node_out_dim() for the
 * generic atomic ops. */
static u32 node_width(const GraphNode *n, const ArchConfig *cfg) {
    if (!n) return 0;
    switch (n->op) {
        case OP_INPUT:            return 0;
        case OP_PLE_IDS:          return n->params[0];
        case OP_MATMUL_T:         return n->weights[0]->ndim == 1
                                         ? 1 : (u32)n->weights[0]->dim[1];
        case OP_MATMUL:
        case OP_MATMULARRY:       return n->weights[0]->ndim == 1
                                         ? 1 : (u32)n->weights[0]->dim[0];
        case OP_EMBED:            return cfg->n_embd;
        case OP_RMS_NORM:         return n->weights[0]
                                         ? (u32)n->weights[0]->n_element : 0;
        case OP_RMS_NORM_HEADS:   return n->params[0] * n->params[3];
        case OP_SIGMOID_GATE:     return n->params[0] * n->params[1];
        case OP_SSM_DELTA:        return n->params[1] * n->params[3];
        case OP_MAMBA2_CONV:
            return n->params[2] + 2 * n->params[3] * n->params[4];
        case OP_MAMBA2_SCAN:      return n->params[5];
        case OP_ATTN:
        case OP_QSA_ATTN:
        case OP_REL_ATTN:         return cfg->n_head * cfg->head_dim;
        case OP_MOE:
        case OP_MOE_SWIGLU:
        case OP_MIX:
        case OP_CTRL:             return cfg->n_embd;
        case OP_CONCAT:           return n->params[0] + n->params[1];
        case OP_SHORT_CONV:       return n->params[2];
        case OP_RMS_NORM_GROUPS:  return n->params[0] * n->params[1];
        case OP_GROUP_REDUCE:     return n->params[3] ? n->params[1]
                                                     : n->params[0];
        case OP_BROADCAST_MUL:    return n->params[0] * n->params[1];
        case OP_TOPK:             return 2 * n->params[0];
        case OP_GATHER_ROWS:      return n->params[0] * n->params[1];
        case OP_BMM:              return n->params[0] * n->params[2];
        case OP_WEIGHTED_SUM:     return n->params[1];
        case OP_NARROW:           return n->params[1];
        default:
            return n->src[0] ? node_width(n->src[0], cfg) : 0;
    }
}

__device__ static inline float op_neg_inf(void) {
    return __int_as_float((int)0xff800000u);
}

/* Whole-block sum / max reduction.  blockDim must be a multiple of 32;
 * callers keep every thread uniform through the call.  Threads outside
 * the active range contribute the identity element. */
__device__ static inline float block_sum(float v, float *red, u32 tid, u32 nthreads) {
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    u32 nw = (nthreads + 31) >> 5;
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float s = red[0];
        for (u32 w = 1; w < nw; w++) s += red[w];
        red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__device__ static inline float block_max(float v, float *red, u32 tid, u32 nthreads) {
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    u32 nw = (nthreads + 31) >> 5;
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (u32 w = 1; w < nw; w++) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    return red[0];
}

/* ================================================================
 * Dequantized-weight cache (small 1-D tensors)
 * ================================================================
 * Norms, biases and SSM parameters are read on every call; each
 * tensor is dequantized once into a device f32 buffer and kept for
 * the process lifetime.  Identity + snapshot guards mirror the raw
 * byte cache in gpu.cu. */

#define GPU_OP_WCACHE_MAX 1024
static TensorInfo *g_wc_ti[GPU_OP_WCACHE_MAX];
static float      *g_wc_dev[GPU_OP_WCACHE_MAX];
static u64         g_wc_elems[GPU_OP_WCACHE_MAX];
static u32         g_wc_type[GPU_OP_WCACHE_MAX];
static u64         g_wc_off[GPU_OP_WCACHE_MAX];
static int         g_wc_n = 0;

static float *wc_upload(TensorInfo *ti) {
    const u8 *raw = gpu_weight_dev(ti);
    if (!raw) return NULL;
    float *d = NULL;
    CHECK(cudaMalloc(&d, (size_t)ti->n_element * sizeof(float)));
    if (gpu_dequant_dev(ti->type, raw, 0, ti->n_element, d) != 0) {
        cudaFree(d);
        return NULL;
    }
    return d;
}

static const float *gpu_op_weight_f32(TensorInfo *ti) {
    if (!ti || !ti->data || ti->n_element == 0) return NULL;
    for (int i = 0; i < g_wc_n; i++) {
        if (g_wc_ti[i] != ti) continue;
        if (g_wc_elems[i] == ti->n_element && g_wc_type[i] == ti->type &&
            g_wc_off[i] == ti->offset)
            return g_wc_dev[i];   /* same identity, same content */
        /* Same pointers, different content: replace the dead copy. */
        float *d = wc_upload(ti);
        if (!d) return NULL;
        cudaFree(g_wc_dev[i]);
        g_wc_dev[i]   = d;
        g_wc_elems[i] = ti->n_element;
        g_wc_type[i]  = ti->type;
        g_wc_off[i]   = ti->offset;
        return d;
    }
    if (g_wc_n >= GPU_OP_WCACHE_MAX) return NULL;
    float *d = wc_upload(ti);
    if (!d) return NULL;
    g_wc_ti[g_wc_n]   = ti;
    g_wc_dev[g_wc_n]  = d;
    g_wc_elems[g_wc_n] = ti->n_element;
    g_wc_type[g_wc_n]  = ti->type;
    g_wc_off[g_wc_n]   = ti->offset;
    g_wc_n++;
    return d;
}

void gpu_op_shutdown(void) {
    for (int i = 0; i < g_wc_n; i++)
        if (g_wc_dev[i]) { cudaFree(g_wc_dev[i]); g_wc_dev[i] = NULL; }
    g_wc_n = 0;
}

/* ================================================================
 * Kernels
 * ================================================================ */

/* ---- OP_EMBED -------------------------------------------------
 * out[p*od + j] = dequant(te, tok[p]*od + j)  (row-major table), or
 * out[p*od + j] = dequant(te, j*n_vocab + tok[p])  (column-major).
 * The token ids are read on-device; the gather itself runs in
 * gpu.cu's dequant_gather_kernel via gpu_dequant_gather_dev(). */

/* ---- OP_RMS_NORM ----------------------------------------------
 * One block per row: out = x / rms(x) * w.  Mirrors rms_norm() with
 * a pre-dequantized weight (gpu_op_weight_f32). */
__global__ void k_rms_norm(const float *__restrict__ src, float *__restrict__ dst,
                           const float *__restrict__ w, u32 wn, u32 od,
                           u32 base, float eps) {
    __shared__ float red[32];
    const u32 p = blockIdx.x;
    const float *x = src + ((u64)base + p) * od;
    float *d       = dst + (u64)p * od;
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < od; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red, threadIdx.x, blockDim.x);
    float scale = 1.0f / sqrtf(ss / (float)od + eps);
    for (u32 i = threadIdx.x; i < od; i += blockDim.x) {
        float wi = (i < wn) ? w[i] : 0.0f;
        d[i] = x[i] * scale * wi;
    }
}

/* ---- OP_RMS_NORM_HEADS ----------------------------------------
 * One block per (row, head): per-head rms(x)*w read at in_stride and
 * written at out_stride.  Mirrors op_rms_norm_heads(). */
__global__ void k_rms_norm_heads(const float *__restrict__ src, float *__restrict__ dst,
                                 const float *__restrict__ nw,
                                 u32 nh, u32 hd, u32 is, u32 os,
                                 u32 od, u32 base, float eps) {
    __shared__ float red[32];
    const u32 h = blockIdx.x, p = blockIdx.y;
    const float *sp = src + (((u64)base + p) * nh + h) * is;
    float *dp       = dst + (u64)p * od + (u64)h * os;
    float ss = 0.0f;
    for (u32 d = threadIdx.x; d < hd; d += blockDim.x) ss += sp[d] * sp[d];
    ss = block_sum(ss, red, threadIdx.x, blockDim.x);
    float scale = 1.0f / sqrtf(ss / (float)hd + eps);
    for (u32 d = threadIdx.x; d < hd; d += blockDim.x)
        dp[d] = sp[d] * scale * nw[d];
}

/* ---- OP_BIAS ---------------------------------------------------
 * dst[p*od + j] = src[(base+p)*od + j] + bw[j] for j < nb, plain copy
 * beyond (mirrors the memcpy + bias_add pair). */
__global__ void k_bias(const float *__restrict__ src, float *__restrict__ dst,
                       const float *__restrict__ bw, u32 nb, u32 od,
                       u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float b = (j < nb) ? bw[j] : 0.0f;
        dst[idx] = src[((u64)base + p) * od + j] + b;
    }
}

/* ---- OP_ADD / OP_MUL ------------------------------------------ */
__global__ void k_binary(const float *__restrict__ a, const float *__restrict__ b,
                         float *__restrict__ dst, int add, u32 od,
                         u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        u64 off = ((u64)base + p) * od + j;
        dst[idx] = add ? (a[off] + b[off]) : (a[off] * b[off]);
    }
}

/* ---- OP_SILU --------------------------------------------------- */
__global__ void k_silu(const float *__restrict__ src, float *__restrict__ dst,
                       u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float v = src[((u64)base + p) * od + j];
        dst[idx] = v / (1.0f + expf(-v));
    }
}

/* ---- OP_GELU --------------------------------------------------- */
__global__ void k_gelu(const float *__restrict__ src, float *__restrict__ dst,
                       u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float v = src[((u64)base + p) * od + j];
        float u = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
        dst[idx] = 0.5f * v * (1.0f + tanhf(u));
    }
}

/* ---- OP_SCALE -------------------------------------------------- */
__global__ void k_scale(const float *__restrict__ src, float *__restrict__ dst,
                        u32 od, u32 base, u64 total, float scale) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        dst[idx] = src[((u64)base + p) * od + j] * scale;
    }
}

/* ---- OP_SOFTCAP ------------------------------------------------
 * Gemma final-logit soft cap: out = tanh(x / cap) * cap. */
__global__ void k_softcap(const float *__restrict__ src, float *__restrict__ dst,
                          u32 od, u32 base, u64 total, float cap) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float v = src[((u64)base + p) * od + j];
        dst[idx] = tanhf(v / cap) * cap;
    }
}

/* ---- OP_SOFTMAX ------------------------------------------------
 * One block per row, block-strided over the row width. */
__global__ void k_softmax(const float *__restrict__ src, float *__restrict__ dst,
                          u32 od, u32 base) {
    __shared__ float red[32];
    const u32 p = blockIdx.x;
    const float *x = src + ((u64)base + p) * od;
    float *d       = dst + (u64)p * od;
    float mx = op_neg_inf();
    for (u32 i = threadIdx.x; i < od; i += blockDim.x) mx = fmaxf(mx, x[i]);
    mx = block_max(mx, red, threadIdx.x, blockDim.x);
    float sum = 0.0f;
    for (u32 i = threadIdx.x; i < od; i += blockDim.x) {
        float e = expf(x[i] - mx);
        d[i] = e;
        sum += e;
    }
    sum = block_sum(sum, red, threadIdx.x, blockDim.x);
    for (u32 i = threadIdx.x; i < od; i += blockDim.x) d[i] /= sum;
}

/* ---- OP_ROPE_NEOX ----------------------------------------------
 * Thread per (row, head, i < head_dim/2): rotate the (i, i+half) pair
 * when i < rope_dim/2, plain copy otherwise.  Mirrors rope_partial()
 * degenerating to rope_neox for rope_dim == head_dim. */
__global__ void k_rope_neox(const float *__restrict__ src, float *__restrict__ dst,
                            float theta_base, u32 nh, u32 hdim, u32 rdim,
                            u32 od, u32 base, u32 pos, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    const u32 half = hdim / 2, npair = rdim / 2;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / (nh * half));
        u32 rem = (u32)(idx % (nh * half));
        u32 h = rem / half, i = rem % half;
        u32 abspos = pos + base + p;
        const float *sp = src + ((u64)base + p) * od + (u64)h * hdim;
        float *dp       = dst + (u64)p * od + (u64)h * hdim;
        float a = sp[i], b = sp[i + half];
        if (i < npair) {
            float theta = 1.0f / powf(theta_base, (float)(2 * i) / (float)rdim);
            float c = cosf((float)abspos * theta);
            float s = sinf((float)abspos * theta);
            dp[i]       = a * c - b * s;
            dp[i + half] = a * s + b * c;
        } else {
            dp[i]       = a;
            dp[i + half] = b;
        }
    }
}

/* ---- OP_ROPE_NORM ----------------------------------------------
 * Consecutive-pair RoPE (GGML_ROPE_TYPE_NORM): thread per (row, head,
 * i < rope_dim/2) rotating the (2i, 2i+1) pair.  Used by Llama. */
__global__ void k_rope_norm(const float *__restrict__ src, float *__restrict__ dst,
                            float theta_base, u32 nh, u32 hdim, u32 rdim,
                            u32 od, u32 base, u32 pos, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    const u32 half = hdim / 2, npair = rdim / 2;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / (nh * half));
        u32 rem = (u32)(idx % (nh * half));
        u32 h = rem / half, i = rem % half;
        u32 abspos = pos + base + p;
        const float *sp = src + ((u64)base + p) * od + (u64)h * hdim;
        float *dp       = dst + (u64)p * od + (u64)h * hdim;
        if (i < npair) {
            float t = 1.0f / powf(theta_base, (float)(2 * i) / (float)rdim);
            float c = cosf((float)abspos * t);
            float s = sinf((float)abspos * t);
            float a = sp[2 * i], b = sp[2 * i + 1];
            dp[2 * i]     = a * c - b * s;
            dp[2 * i + 1] = a * s + b * c;
        } else {
            dp[2 * i]     = sp[2 * i];
            dp[2 * i + 1] = sp[2 * i + 1];
        }
    }
}

/* ---- OP_SIGMOID_GATE -------------------------------------------
 * out = a * sigmoid(gate), gate from the second half of each
 * 2*head_dim block of the fused source. */
__global__ void k_sigmoid_gate(const float *__restrict__ a, const float *__restrict__ gt,
                               float *__restrict__ dst, u32 hd, u32 od,
                               u32 gate_stride, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        u32 h = j / hd, d = j % hd;
        float av = a[((u64)base + p) * od + j];
        float gv = gt[((u64)base + p) * gate_stride + (u64)h * 2 * hd + hd + d];
        dst[idx] = av / (1.0f + expf(-gv));
    }
}

/* ---- OP_SSM_CONV -----------------------------------------------
 * Depthwise causal conv1d advancing the per-layer ring buffer one row
 * at a time.  Sequential over rows by construction, so the whole
 * batch runs in ONE block: rows are processed in order, channels in
 * parallel.  The state stores RAW pre-conv inputs (source rows), so
 * the conv reads the source directly instead of a saved copy. */
__global__ void k_ssm_conv(const float *__restrict__ src, float *__restrict__ dst,
                           const float *__restrict__ cw, float *__restrict__ state,
                           u32 od, u32 ck, u32 r, u32 base) {
    for (u32 p = 0; p < r; p++) {
        const float *sp = src + ((u64)base + p) * od;
        float *dp       = dst + (u64)p * od;
        for (u32 c = threadIdx.x; c < od; c += blockDim.x) {
            float sum = 0.0f;
            for (u32 k = 0; k < ck; k++) {
                float x = (k == ck - 1) ? sp[c] : state[(u64)k * od + c];
                sum += x * cw[(u64)c * ck + k];
            }
            dp[c] = sum;
        }
        __syncthreads();
        /* Shift the ring one slice at a time (in-place forward copy
         * would race across threads without the per-step barrier). */
        for (u32 s = 0; s + 1 < ck - 1; s++) {
            for (u32 c = threadIdx.x; c < od; c += blockDim.x)
                state[(u64)s * od + c] = state[(u64)(s + 1) * od + c];
            __syncthreads();
        }
        if (ck > 1) {
            u32 tail = (ck - 2) * od;
            for (u32 c = threadIdx.x; c < od; c += blockDim.x)
                state[(u64)tail + c] = sp[c];
        }
        __syncthreads();
    }
}

/* Batched causal conv1d.  One thread per (row, channel): every output
 * reads its ck-1 history samples either from the chunk source (when
 * the window has entered the current chunk) or from the pre-chunk
 * state ring.  This replaces the single-block row loop used for
 * decode. */
__global__ void k_ssm_conv_batch(const float *__restrict__ src,
                                 float *__restrict__ dst,
                                 const float *__restrict__ cw,
                                 const float *__restrict__ state,
                                 u32 od, u32 ck, u32 r, u32 base) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)r * od;
    if (idx >= total) return;
    u32 p = (u32)(idx / od);
    u32 c = (u32)(idx - (u64)p * od);

    float sum = 0.0f;
    for (u32 k = 0; k < ck; k++) {
        float x;
        if (p + k >= ck - 1) {
            u32 sp = p - (ck - 1) + k;
            x = src[((u64)base + sp) * od + c];
        } else {
            x = state[(u64)(p + k) * od + c];
        }
        sum += x * cw[(u64)c * ck + k];
    }
    dst[(u64)p * od + c] = sum;
}

/* Advance the conv ring after a batch: keep the last ck-1 raw input
 * rows, combining the old ring and the new chunk when r < ck-1. */
__global__ void k_ssm_conv_state(const float *__restrict__ src,
                                 float *__restrict__ state,
                                 u32 od, u32 ck, u32 r, u32 base) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= od) return;
    for (u32 s = 0; s + 1 < ck; s++) {
        if (r + s >= ck - 1) {
            u32 sp = r - (ck - 1) + s;
            state[(u64)s * od + c] = src[((u64)base + sp) * od + c];
        } else {
            state[(u64)s * od + c] = state[(u64)(r + s) * od + c];
        }
    }
}

/* Dilated depthwise causal conv1d: state holds (ck-1)*dil raw rows,
 * oldest first.  Tap k reads lag (ck-1-k)*dil. */
__global__ void k_ssm_conv_ple(const float *__restrict__ src,
                                   float *__restrict__ dst,
                                   const float *__restrict__ cw,
                                   float *__restrict__ state,
                                   u32 od, u32 ck, u32 dil, u32 r, u32 base) {
    const u32 hist = (ck - 1) * dil;
    for (u32 p = 0; p < r; p++) {
        const float *sp = src + ((u64)base + p) * od;
        float *dp       = dst + (u64)p * od;
        for (u32 c = threadIdx.x; c < od; c += blockDim.x) {
            float sum = 0.0f;
            for (u32 k = 0; k < ck; k++) {
                float x = (k == ck - 1) ? sp[c]
                                        : state[(u64)k * dil * od + c];
                sum += x * cw[(u64)c * ck + k];
            }
            dp[c] = sum;
        }
        __syncthreads();
        for (u32 s = 0; s + 1 < hist; s++) {
            for (u32 c = threadIdx.x; c < od; c += blockDim.x)
                state[(u64)s * od + c] = state[(u64)(s + 1) * od + c];
            __syncthreads();
        }
        if (hist > 0) {
            u32 tail = (hist - 1) * od;
            for (u32 c = threadIdx.x; c < od; c += blockDim.x)
                state[(u64)tail + c] = sp[c];
        }
        __syncthreads();
    }
}

__global__ void k_ssm_conv_ple_batch(const float *__restrict__ src,
                                         float *__restrict__ dst,
                                         const float *__restrict__ cw,
                                         const float *__restrict__ state,
                                         u32 od, u32 ck, u32 dil, u32 r, u32 base) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)r * od;
    if (idx >= total) return;
    u32 p = (u32)(idx / od);
    u32 c = (u32)(idx - (u64)p * od);
    const u32 hist = (ck - 1) * dil;

    float sum = 0.0f;
    for (u32 k = 0; k < ck; k++) {
        i64 ci = (i64)p + (i64)k * dil;
        float x;
        if (ci >= (i64)hist) {
            u32 sp = (u32)(ci - (i64)hist);
            x = src[((u64)base + sp) * od + c];
        } else {
            x = state[(u64)ci * od + c];
        }
        sum += x * cw[(u64)c * ck + k];
    }
    dst[(u64)p * od + c] = sum;
}

__global__ void k_ssm_conv_ple_state(const float *__restrict__ src,
                                         float *__restrict__ state,
                                         u32 od, u32 ck, u32 dil, u32 r, u32 base) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= od) return;
    const u32 hist = (ck - 1) * dil;
    for (u32 s = 0; s < hist; s++) {
        if (r + s >= hist) {
            u32 sp = r + s - hist;
            state[(u64)s * od + c] = src[((u64)base + sp) * od + c];
        } else {
            state[(u64)s * od + c] = state[(u64)(r + s) * od + c];
        }
    }
}

/* ---- OP_SSM_DELTA ----------------------------------------------
 * One block per value head, launched once per batch row (the state
 * advances sequentially).  Each block:
 *   1. computes its own decay/update gates from the row's alpha/beta,
 *   2. decays its [hd x hd] state slice,
 *   3. l2-normalizes its Q/K head slice in shared memory (GVA: value
 *      head grp reads key head grp % n_k; q carries the 1/sqrt(hd)
 *      scale, matching op_ssm_delta()),
 *   4. runs the delta recurrence column-parallel: thread j owns
 *      column j (mem[j] = S^T K, S += K delta^T, out = S^T Q),
 *   5. applies the per-head RMS norm and writes its output slice.
 * The fused source row is only read, never mutated. */
__global__ void k_ssm_delta(const float *__restrict__ fused_row,
                            const float *__restrict__ alpha_row,
                            const float *__restrict__ beta_row,
                            const float *__restrict__ a_log,
                            const float *__restrict__ dt_bias,
                            const float *__restrict__ nw,
                            float *__restrict__ state, float *__restrict__ dst_row,
                            u32 n_v, u32 n_k, u32 hd, u32 key_dim, float eps) {
    extern __shared__ float sm[];   /* q[hd] | k[hd] | v[hd] | red[32] */
    float *q = sm, *k = sm + hd, *v = sm + 2 * hd, *red = sm + 3 * hd;
    const u32 grp = blockIdx.x;
    const int tid = threadIdx.x;
    const u32 kh  = grp % n_k;
    const u64 d2  = (u64)hd * hd;
    float *Sg     = state + (u64)grp * d2;

    /* ssm.a already stores -exp(A_log): g = exp(a * softplus(alpha+dt)). */
    float g = expf(a_log[grp] * ((alpha_row[grp] + dt_bias[grp] > 20.0f)
                                     ? (alpha_row[grp] + dt_bias[grp])
                                     : log1pf(expf(alpha_row[grp] + dt_bias[grp]))));
    float b = 1.0f / (1.0f + expf(-beta_row[grp]));

    for (u64 i = tid; i < d2; i += blockDim.x) Sg[i] *= g;
    __syncthreads();

    const float *Qg = fused_row + (u64)kh * hd;
    const float *Kg = fused_row + key_dim + (u64)kh * hd;
    const float *Vg = fused_row + 2 * (u64)key_dim + (u64)grp * hd;

    float vq = 0.0f, vk = 0.0f, vv = 0.0f;
    if (tid < (int)hd) {
        vq = Qg[tid]; vk = Kg[tid]; vv = Vg[tid];
        q[tid] = vq; k[tid] = vk; v[tid] = vv;
    }
    __syncthreads();
    float ss = block_sum(vq * vq, red, tid, blockDim.x);
    vq *= 1.0f / sqrtf(ss + eps);
    ss = block_sum(vk * vk, red, tid, blockDim.x);
    vk *= 1.0f / sqrtf(ss + eps);
    vq *= 1.0f / sqrtf((float)hd);
    if (tid < (int)hd) { q[tid] = vq; k[tid] = vk; }
    __syncthreads();

    float out = 0.0f;
    if (tid < (int)hd) {
        float mem = 0.0f;
        for (u32 i = 0; i < hd; i++)
            mem += Sg[(u64)i * hd + tid] * k[i];
        float delta = (vv - mem) * b;
        for (u32 i = 0; i < hd; i++) {
            float *col = Sg + (u64)i * hd + tid;
            *col += k[i] * delta;
            out += *col * q[i];
        }
    }
    if (nw) {
        ss = block_sum((tid < (int)hd) ? out * out : 0.0f, red, tid, blockDim.x);
        if (tid < (int)hd)
            dst_row[(u64)grp * hd + tid] =
                out * (1.0f / sqrtf(ss / (float)hd + eps)) * nw[tid];
    } else if (tid < (int)hd) {
        dst_row[(u64)grp * hd + tid] = out;
    }
}

/* Prefill variant of OP_SSM_DELTA: one launch per layer instead of one
 * per token.  Each block owns one value head and keeps its [hd x hd]
 * state in shared memory while looping over the chunk, so the state
 * never round-trips through global memory per token.  Thread j owns
 * column j, exactly like k_ssm_delta. */
__global__ void k_ssm_delta_batch(const float *__restrict__ fused,
                                  const float *__restrict__ alpha,
                                  const float *__restrict__ beta,
                                  const float *__restrict__ a_log,
                                  const float *__restrict__ dt_bias,
                                  const float *__restrict__ nw,
                                  float *__restrict__ state,
                                  float *__restrict__ dst,
                                  u32 n_v, u32 n_k, u32 hd, u32 r,
                                  u32 base, float eps) {
    extern __shared__ float sm[];
    float *S   = sm;
    float *q   = S + (u64)hd * hd;
    float *k   = q + hd;
    float *red = k + hd;

    const u32 grp = blockIdx.x;
    const int tid = threadIdx.x;
    const u32 kh  = grp % n_k;
    const u64 d2  = (u64)hd * hd;
    const u32 key_dim = n_k * hd;
    const u64 val_dim = (u64)n_v * hd;
    const u64 fstride = 2 * (u64)key_dim + val_dim;
    float *Sg = state + (u64)grp * d2;

    for (u64 i = tid; i < d2; i += blockDim.x) S[i] = Sg[i];
    __syncthreads();

    for (u32 p = 0; p < r; p++) {
        const float *fr = fused + ((u64)base + p) * fstride;
        const float *Qg = fr + (u64)kh * hd;
        const float *Kg = fr + key_dim + (u64)kh * hd;
        const float *Vg = fr + 2 * (u64)key_dim + (u64)grp * hd;
        const float av = alpha[((u64)base + p) * n_v + grp];
        const float bv = beta[((u64)base + p) * n_v + grp];

        float g = expf(a_log[grp] * ((av + dt_bias[grp] > 20.0f)
                                         ? (av + dt_bias[grp])
                                         : log1pf(expf(av + dt_bias[grp]))));
        float b = 1.0f / (1.0f + expf(-bv));

        float vq = Qg[tid];
        float vk = Kg[tid];
        float vv = Vg[tid];

        float ss = block_sum(vq * vq, red, tid, blockDim.x);
        vq *= 1.0f / sqrtf(ss + eps);
        ss = block_sum(vk * vk, red, tid, blockDim.x);
        vk *= 1.0f / sqrtf(ss + eps);
        vq *= 1.0f / sqrtf((float)hd);
        q[tid] = vq;
        k[tid] = vk;
        __syncthreads();

        float *col = S + tid;
        float mem = 0.0f;
        for (u32 i = 0; i < hd; i++, col += hd) {
            float sv = *col * g;
            *col = sv;
            mem += sv * k[i];
        }
        float delta = (vv - mem) * b;

        col = S + tid;
        float out = 0.0f;
        for (u32 i = 0; i < hd; i++, col += hd) {
            float sv = *col + k[i] * delta;
            *col = sv;
            out += sv * q[i];
        }

        if (nw) {
            float os = block_sum(out * out, red, tid, blockDim.x);
            dst[(u64)p * val_dim + (u64)grp * hd + tid] =
                out * (1.0f / sqrtf(os / (float)hd + eps)) * nw[tid];
        } else {
            dst[(u64)p * val_dim + (u64)grp * hd + tid] = out;
        }
        __syncthreads();
    }

    __syncthreads();
    for (u64 i = tid; i < d2; i += blockDim.x) Sg[i] = S[i];
}

/* ---- OP_ATTN ---------------------------------------------------
 * Phase 1 — k_kv_write: copy the batch's K/V rows ([row][kv_dim])
 * into the head-major session cache ([head][pos][dim]).
 * Phase 2 — k_attn: one block per (head, query row); streaming
 * (tiled) softmax so the score tile lives in shared memory regardless
 * of context size: per tile of keys, dot products in parallel, block
 * max/sum reduction, accumulator rescale, weighted V accumulation. */
__global__ void k_kv_write(float *__restrict__ ck, float *__restrict__ cv,
                           const float *__restrict__ kd, const float *__restrict__ vd,
                           u32 n_kv, u32 khd, u32 kv_dim, u64 hs, u32 pos, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 i   = (u32)(idx / ((u64)n_kv * khd));
        u32 rem = (u32)(idx % ((u64)n_kv * khd));
        u32 h = rem / khd, d = rem % khd;
        ck[(u64)h * hs + (u64)(pos + i) * khd + d] = kd[(u64)i * kv_dim + (u64)h * khd + d];
        cv[(u64)h * hs + (u64)(pos + i) * khd + d] = vd[(u64)i * kv_dim + (u64)h * khd + d];
    }
}

__global__ void k_attn(const float *__restrict__ qd, const float *__restrict__ ck,
                       const float *__restrict__ cv, float *__restrict__ dst,
                       u32 gqa, u32 hd, u32 khd, u32 q_dim, u64 hs,
                       u32 pos, float scale, u32 win,
                       const float *__restrict__ mask, u32 mask_sw) {
    extern __shared__ float sm[];   /* acc[khd] | red[32] | p[T] | m | l */
    float *acc = sm, *red = sm + khd, *p = red + 32;
    float *msm = p + blockDim.x, *lsm = msm + 1;
    const u32 h = blockIdx.x, qi = blockIdx.y;
    const int tid = threadIdx.x;
    const float *qh = qd + (u64)qi * q_dim + (u64)h * hd;
    const u32 n_keys = pos + qi + 1;
    /* Sliding window: visible keys are the last `win` (win == 0 = full). */
    const u32 start = (win && n_keys > win) ? n_keys - win : 0;
    const u32 n_vis = n_keys - start;
    const float *Kb = ck + (u64)(h / gqa) * hs + (u64)start * khd;
    const float *Vb = cv + (u64)(h / gqa) * hs + (u64)start * khd;
    const float *mr = mask ? mask + (u64)qi * mask_sw : NULL;

    for (u32 d = tid; d < khd; d += blockDim.x) acc[d] = 0.0f;
    if (tid == 0) { *msm = op_neg_inf(); *lsm = 0.0f; }
    __syncthreads();

    for (u32 t0 = 0; t0 < n_vis; t0 += blockDim.x) {
        u32 tile = min(blockDim.x, n_vis - t0);
        float s = op_neg_inf();
        if ((u32)tid < tile) {
            const float *kt = Kb + (u64)(t0 + tid) * khd;
            float dot = 0.0f;
            for (u32 d = 0; d < khd; d++) dot += qh[d] * kt[d];
            s = dot * scale;
            if (mr) {
                u32 mi = (mask_sw >= n_keys) ? (start + t0 + (u32)tid)
                                             : (t0 + (u32)tid);
                s += mr[mi];
            }
        }
        float tmax = block_max(s, red, tid, blockDim.x);
        float new_m = fmaxf(*msm, tmax);
        p[tid] = ((u32)tid < tile) ? expf(s - new_m) : 0.0f;
        float factor = expf(*msm - new_m);
        float tsum = block_sum(p[tid], red, tid, blockDim.x);
        if (tid == 0) { *lsm = *lsm * factor + tsum; *msm = new_m; }
        for (u32 d = tid; d < khd; d += blockDim.x) {
            float a = acc[d] * factor;
            for (u32 t2 = 0; t2 < tile; t2++)
                a += p[t2] * Vb[(u64)(t0 + t2) * khd + d];
            acc[d] = a;
        }
        __syncthreads();
    }
    float l = *lsm;
    for (u32 d = tid; d < khd; d += blockDim.x)
        dst[(u64)qi * q_dim + (u64)h * hd + d] = acc[d] / l;
}

/* ---- Generic atomic primitives --------------------------------- */

__global__ void k_rms_norm_groups(const float *__restrict__ src,
                                  float *__restrict__ dst,
                                  const float *__restrict__ w,
                                  u32 gs, u32 od, u32 base, float eps) {
    __shared__ float red[32];
    const u32 g = blockIdx.x, p = blockIdx.y;
    const float *sp = src + ((u64)base + p) * od + (u64)g * gs;
    float *dp       = dst + (u64)p * od + (u64)g * gs;
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < gs; i += blockDim.x) ss += sp[i] * sp[i];
    ss = block_sum(ss, red, threadIdx.x, blockDim.x);
    float scale = 1.0f / sqrtf(ss / (float)gs + eps);
    for (u32 i = threadIdx.x; i < gs; i += blockDim.x)
        dp[i] = sp[i] * scale * (w ? w[(u64)g * gs + i] : 1.0f);
}

__global__ void k_group_reduce(const float *__restrict__ src,
                               float *__restrict__ dst,
                               u32 ng, u32 gs, u32 mode, u32 axis,
                               u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        const float *sp = src + ((u64)base + p) * (u64)ng * gs;
        float sum = 0.0f;
        if (axis == 0) {
            for (u32 i = 0; i < gs; i++)
                sum += sp[(u64)j * gs + i];
            dst[idx] = mode ? sum / (float)gs : sum;
        } else {
            for (u32 g = 0; g < ng; g++)
                sum += sp[(u64)g * gs + j];
            dst[idx] = mode ? sum / (float)ng : sum;
        }
    }
}

__global__ void k_sigmoid(const float *__restrict__ src,
                          float *__restrict__ dst,
                          u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float v = src[((u64)base + p) * od + j];
        dst[idx] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ void k_signed_sqrt(const float *__restrict__ src,
                              float *__restrict__ dst,
                              u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), j = (u32)(idx % od);
        float v = src[((u64)base + p) * od + j];
        dst[idx] = (v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f)) * sqrtf(fabsf(v));
    }
}

__global__ void k_broadcast_mul(const float *__restrict__ gates,
                                const float *__restrict__ values,
                                float *__restrict__ dst,
                                u32 ng, u32 nv, u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p   = (u32)(idx / od), rem = (u32)(idx % od);
        u32 g   = rem / nv, d = rem % nv;
        dst[idx] = gates[((u64)base + p) * ng + g] *
                   values[((u64)base + p) * nv + d];
    }
}

__global__ void k_bmm(const float *__restrict__ a, const float *__restrict__ b,
                      float *__restrict__ dst,
                      u32 m, u32 k, u32 n, u32 ta, u32 tb,
                      u32 od, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p   = (u32)(idx / od), rem = (u32)(idx % od);
        u32 i   = rem / n, j = rem % n;
        const float *ap = a + ((u64)base + p) * m * k;
        const float *bp = b + ((u64)base + p) * k * n;
        float sum = 0.0f;
        for (u32 t = 0; t < k; t++) {
            float av = ta ? ap[(u64)t * m + i] : ap[(u64)i * k + t];
            float bv = tb ? bp[(u64)j * k + t] : bp[(u64)t * n + j];
            sum += av * bv;
        }
        dst[idx] = sum;
    }
}

__global__ void k_weighted_sum(const float *__restrict__ slots,
                               const float *__restrict__ weights,
                               float *__restrict__ dst,
                               u32 ns, u32 od, u32 w_stride, u32 base,
                               u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / od), d = (u32)(idx % od);
        const float *sp = slots + ((u64)base + p) * ns * od;
        const float *wp = weights + ((u64)base + p) * w_stride;
        float sum = 0.0f;
        for (u32 s = 0; s < ns; s++)
            sum += sp[(u64)s * od + d] * wp[s];
        dst[idx] = sum;
    }
}

__global__ void k_narrow(const float *__restrict__ src,
                         float *__restrict__ dst,
                         u32 sw, u32 off, u32 len, u32 base, u64 total) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < total; idx += gstride) {
        u32 p = (u32)(idx / len), j = (u32)(idx % len);
        dst[idx] = src[((u64)base + p) * sw + off + j];
    }
}

/* Top-k over one row: output packs [k float values][k u32 indices]. */
__global__ void k_topk(const float *__restrict__ src, float *__restrict__ dst,
                       u32 sw, u32 k, u32 base) {
    if (threadIdx.x != 0) return;
    extern __shared__ float sm[];
    float *vals = sm;
    u32   *ids  = (u32 *)(sm + k);
    const u32 p = blockIdx.x;
    const float *sp = src + ((u64)base + p) * sw;
    float *dp = dst + (u64)p * (2 * k);

    for (u32 j = 0; j < k; j++) { vals[j] = op_neg_inf(); ids[j] = 0; }
    for (u32 i = 0; i < sw; i++) {
        float v = sp[i];
        if (v <= vals[k - 1]) continue;
        u32 pos = k - 1;
        while (pos > 0 && v > vals[pos - 1]) {
            vals[pos] = vals[pos - 1];
            ids[pos]  = ids[pos - 1];
            pos--;
        }
        vals[pos] = v;
        ids[pos]  = i;
    }
    for (u32 j = 0; j < k; j++) {
        dp[j] = vals[j];
        ((u32 *)(dp + k))[j] = ids[j];
    }
}

/* ================================================================
 * Op entry points (mirror the op_* functions in graph.c)
 * ================================================================ */

static bool gpu_op_embed(OpCtx *c) {
    TensorInfo *te = c->node->weights[0];
    bool te_trans  = (te->dim[1] == (i64)c->od);
    const u32 *tok = (const u32 *)c->node->src[0]->data;
    const u8 *raw  = gpu_weight_dev(te);
    if (!raw || !tok) return false;
    /* Row-major table: token t at [t*od, t*od+od); column-major:
     * token t at [t, t + (n_vocab-1)*n_vocab]. */
    u64 base_mul = te_trans ? (u64)c->od : 1;
    u64 stride   = te_trans ? 1 : (u64)c->cfg->n_vocab;
    return gpu_dequant_gather_dev(te->type, raw, tok, c->n, c->od,
                                  base_mul, stride, c->dst) == 0;
}

static bool gpu_op_rms_norm(OpCtx *c) {
    TensorInfo *tw = c->node->weights[0];
    const float *w = gpu_op_weight_f32(tw);
    if (!w) return false;
    u32 wn = (u32)tw->n_element;
    k_rms_norm<<<c->r, GPU_OP_THREADS>>>(op_src(c, 0), c->dst, w, wn, c->od, c->base, DEFAULT_EPS);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_rms_norm_heads(OpCtx *c) {
    u32 nh = op_param(c, 0), hd = op_param(c, 1);
    u32 is = op_param(c, 2), os = op_param(c, 3);
    const float *nw = gpu_op_weight_f32(c->node->weights[0]);
    if (!nw) return false;
    dim3 grid(nh, c->r);
    k_rms_norm_heads<<<grid, GPU_OP_THREADS>>>(op_src(c, 0), c->dst, nw,
                                               nh, hd, is, os, c->od,
                                               c->base, DEFAULT_EPS);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_matmul(OpCtx *c) {
    TensorInfo *w = c->node->weights[0];
    bool tr       = (c->node->op == OP_MATMUL_T);
    if (w->ndim == 1) {
        u64 cols = (u64)w->dim[0];
        const float *x = op_src(c, 0) + (u64)c->base * cols;
        return gpu_matmul_dev(w, x, c->dst, c->r, 1, cols, false) == 0;
    }
    u64 rows      = tr ? w->dim[1] : w->dim[0];
    u64 cols      = tr ? w->dim[0] : w->dim[1];
    const float *x = op_src(c, 0) + (u64)c->base * cols;
    return gpu_matmul_dev(w, x, c->dst, c->r, rows, cols, tr) == 0;
}

static bool gpu_op_bias(OpCtx *c) {
    TensorInfo *tb = c->node->weights[0];
    const float *bw = gpu_op_weight_f32(tb);
    if (!bw) return false;
    u32 nb = tb->n_element < (u64)c->od ? (u32)tb->n_element : c->od;
    k_bias<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, bw, nb, c->od, c->base, (u64)c->r * c->od);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_binary(OpCtx *c) {
    bool add = (c->node->op == OP_ADD);
    k_binary<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), op_src(c, 1), c->dst, add ? 1 : 0,
        c->od, c->base, (u64)c->r * c->od);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_silu(OpCtx *c) {
    k_silu<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, (u64)c->r * c->od);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_gelu(OpCtx *c) {
    k_gelu<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, (u64)c->r * c->od);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_scale(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    k_scale<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, (u64)c->r * c->od, scale);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_softcap(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float cap;
    memcpy(&cap, &bits, sizeof(cap));
    k_softcap<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, (u64)c->r * c->od, cap);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_softmax(OpCtx *c) {
    k_softmax<<<c->r, GPU_OP_THREADS>>>(op_src(c, 0), c->dst, c->od, c->base);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_rms_norm_groups(OpCtx *c) {
    u32 ng = op_param(c, 0), gs = op_param(c, 1);
    u64 n = (u64)ng * gs;
    if (n == 0 || c->od != (u32)n) return false;
    TensorInfo *tw = c->node->weights[0];
    const float *w = NULL;
    if (tw) {
        if (tw->n_element < n) return false;
        w = gpu_op_weight_f32(tw);
        if (!w) return false;
    }
    dim3 grid(ng, c->r);
    k_rms_norm_groups<<<grid, GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, w, gs, c->od, c->base, DEFAULT_EPS);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_group_reduce(OpCtx *c) {
    u32 ng = op_param(c, 0), gs = op_param(c, 1);
    u32 mode = op_param(c, 2), axis = op_param(c, 3);
    u64 n = (u64)ng * gs;
    if (n == 0 || (mode != 0 && mode != 1) || (axis != 0 && axis != 1))
        return false;
    if ((axis == 0 && c->od != ng) || (axis == 1 && c->od != gs))
        return false;
    u64 total = (u64)c->r * c->od;
    k_group_reduce<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, ng, gs, mode, axis, c->od, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_sigmoid(OpCtx *c) {
    u64 total = (u64)c->r * c->od;
    k_sigmoid<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_signed_sqrt(OpCtx *c) {
    u64 total = (u64)c->r * c->od;
    k_signed_sqrt<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, c->od, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_broadcast_mul(OpCtx *c) {
    u32 ng = op_param(c, 0), nv = op_param(c, 1);
    if (ng == 0 || nv == 0 || c->od != ng * nv) return false;
    u64 total = (u64)c->r * c->od;
    k_broadcast_mul<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), op_src(c, 1), c->dst, ng, nv, c->od, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_bmm(OpCtx *c) {
    u32 m = op_param(c, 0), k = op_param(c, 1), n = op_param(c, 2);
    u32 ta = op_param(c, 3), tb = op_param(c, 4);
    if (m == 0 || k == 0 || n == 0 || c->od != m * n) return false;
    u64 total = (u64)c->r * c->od;
    k_bmm<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), op_src(c, 1), c->dst, m, k, n, ta, tb,
        c->od, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_weighted_sum(OpCtx *c) {
    u32 ns = op_param(c, 0), od = op_param(c, 1);
    if (ns == 0 || od == 0 || c->od != od) return false;
    u32 w_stride = node_width(c->node->src[1], c->cfg);
    if (w_stride < ns) return false;
    u64 total = (u64)c->r * c->od;
    k_weighted_sum<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), op_src(c, 1), c->dst, ns, od, w_stride,
        c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_narrow(OpCtx *c) {
    u32 off = op_param(c, 0), len = op_param(c, 1);
    if (len == 0 || c->od != len) return false;
    u32 sw = node_width(c->node->src[0], c->cfg);
    if (sw == 0 || (u64)off + len > sw) return false;
    u64 total = (u64)c->r * len;
    k_narrow<<<op_block_count(total), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, sw, off, len, c->base, total);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_topk(OpCtx *c) {
    u32 k = op_param(c, 0);
    if (k == 0 || c->od != 2 * k) return false;
    u32 sw = node_width(c->node->src[0], c->cfg);
    if (sw == 0 || k > sw) return false;
    size_t shmem = (size_t)k * (sizeof(float) + sizeof(u32));
    if (shmem > 48 * 1024) return false;
    k_topk<<<c->r, 1, shmem>>>(op_src(c, 0), c->dst, sw, k, c->base);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_gather_rows(OpCtx *c) {
    u32 ids_per_row = op_param(c, 0), row_dim = op_param(c, 1);
    if (ids_per_row == 0 || row_dim == 0 ||
        c->od != ids_per_row * row_dim)
        return false;
    u32 ids_stride = node_width(c->node->src[0], c->cfg);
    if (ids_stride < ids_per_row) ids_stride = ids_per_row;
    TensorInfo *table = c->node->weights[0];
    if (!table || table->ndim < 2) return false;

    /* Large gather tables (Qwen4-Exp PLE n-gram embeddings, tens of GB)
     * must stay in host mmap space; gather rows on the host and copy only
     * the resulting rows to the device. */
    if (table->bytes > ((u64)512 << 20)) {
        bool row_major = (table->dim[1] == (i64)row_dim);
        bool col_major = !row_major && (table->dim[0] == (i64)row_dim);
        if (!row_major && !col_major) return false;
        u64 n_rows = row_major ? (u64)table->dim[0] : (u64)table->dim[1];
        u64 row_stride = (u64)table->dim[1];
        u32 nbuf = c->r * ids_stride;
        u32 *ids_h = (u32 *)smalloc((u64)nbuf * sizeof(u32));
        float *out_h = (float *)smalloc((u64)c->r * c->od * sizeof(float));
        bool ok = false;
        const u32 *ids_dev = (const u32 *)op_src(c, 0) +
                             (u64)c->base * ids_stride;
        if (!ids_h || !out_h) goto host_done;
        if (cudaMemcpy(ids_h, ids_dev,
                       (size_t)nbuf * sizeof(u32), cudaMemcpyDeviceToHost)
            != cudaSuccess) {
            (void)cudaGetLastError();
            goto host_done;
        }
        for (u32 p = 0; p < c->r; p++) {
            const u32 *ip = ids_h + (u64)p * ids_stride;
            float *dp = out_h + (u64)p * c->od;
            for (u32 h = 0; h < ids_per_row; h++) {
                u64 id = ip[h];
                if (id >= n_rows) goto host_done;
                float *hp = dp + (u64)h * row_dim;
                if (row_major) {
                    tensor_get_f32_batch(table, id * row_stride, row_dim, hp);
                } else {
                    for (u64 d = 0; d < row_dim; d++)
                        hp[d] = tensor_get_f32(table, id + d * row_stride);
                }
            }
        }
        if (cudaMemcpy(c->dst, out_h, (size_t)c->r * c->od * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            goto host_done;
        }
        ok = true;
    host_done:
        sfree(ids_h);
        sfree(out_h);
        return ok;
    }

    u8 *raw = gpu_weight_dev(table);
    if (!raw) return false;

    u64 base_mul, stride;
    if (table->dim[1] == (i64)row_dim) {
        base_mul = row_dim;
        stride   = 1;
    } else if (table->dim[0] == (i64)row_dim) {
        base_mul = 1;
        stride   = (u64)table->dim[1];
    } else {
        return false;
    }

    const u32 *ids = (const u32 *)op_src(c, 0);
    if (ids_stride == ids_per_row) {
        u64 total_ids = (u64)c->r * ids_per_row;
        if (total_ids > UINT32_MAX) return false;
        if (gpu_dequant_gather_dev(table->type, raw,
                ids + (u64)c->base * ids_per_row, (u32)total_ids,
                row_dim, base_mul, stride, c->dst) != 0)
            return false;
    } else {
        for (u32 p = 0; p < c->r; p++) {
            if (gpu_dequant_gather_dev(table->type, raw,
                    ids + ((u64)c->base + p) * ids_stride, ids_per_row,
                    row_dim, base_mul, stride,
                    c->dst + (u64)p * ids_per_row * row_dim) != 0)
                return false;
        }
    }
    return true;
}

static bool gpu_op_rope_neox(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float theta;
    memcpy(&theta, &bits, sizeof(theta));
    u32 heads = op_param(c, 1);
    u32 hdim  = op_param(c, 2);
    u32 rdim  = op_param(c, 3);
    if (c->od != heads * hdim) return false;
    k_rope_neox<<<op_block_count((u64)c->r * heads * (hdim / 2)), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, theta, heads, hdim, rdim, c->od, c->base, c->pos,
        (u64)c->r * heads * (hdim / 2));
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_rope_norm(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float theta;
    memcpy(&theta, &bits, sizeof(theta));
    u32 heads = op_param(c, 1);
    u32 hdim  = op_param(c, 2);
    u32 rdim  = op_param(c, 3);
    if (c->od != heads * hdim) return false;
    k_rope_norm<<<op_block_count((u64)c->r * heads * (hdim / 2)), GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, theta, heads, hdim, rdim, c->od, c->base, c->pos,
        (u64)c->r * heads * (hdim / 2));
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_sigmoid_gate(OpCtx *c) {
    u32 nh = op_param(c, 0), hd = op_param(c, 1);
    if (c->od != nh * hd) return false;
    k_sigmoid_gate<<<op_block_count((u64)c->r * c->od), GPU_OP_THREADS>>>(
        op_src(c, 0), op_src(c, 1), c->dst, hd, c->od,
        (u64)nh * 2 * hd, c->base, (u64)c->r * c->od);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_ssm_conv(OpCtx *c) {
    u32 st = op_param(c, 0), ck = op_param(c, 1);
    if (st >= c->g->n_state) return false;
    float *state = (float *)c->g->state[st];
    const float *cw = gpu_op_weight_f32(c->node->weights[0]);
    if (!state || !cw) return false;
    if (c->r > 1) {
        u64 total = (u64)c->r * c->od;
        u32 blocks = (u32)((total + GPU_OP_THREADS - 1) / GPU_OP_THREADS);
        k_ssm_conv_batch<<<blocks, GPU_OP_THREADS>>>(
            op_src(c, 0), c->dst, cw, state, c->od, ck, c->r, c->base);
        CHECK(cudaGetLastError());
        u32 sblocks = (c->od + GPU_OP_THREADS - 1) / GPU_OP_THREADS;
        k_ssm_conv_state<<<sblocks, GPU_OP_THREADS>>>(
            op_src(c, 0), state, c->od, ck, c->r, c->base);
        CHECK(cudaGetLastError());
        return true;
    }
    k_ssm_conv<<<1, GPU_OP_THREADS>>>(op_src(c, 0), c->dst, cw, state,
                                      c->od, ck, c->r, c->base);
    CHECK(cudaGetLastError());
    return true;
}

static bool gpu_op_ssm_conv_ple(OpCtx *c) {
    u32 st = op_param(c, 0), ck = op_param(c, 1), dil = op_param(c, 2);
    if (st >= c->g->n_state || ck == 0 || dil == 0) return false;
    float *state = (float *)c->g->state[st];
    const float *cw = gpu_op_weight_f32(c->node->weights[0]);
    if (!state || !cw) return false;
    if (c->r > 1) {
        u64 total = (u64)c->r * c->od;
        u32 blocks = (u32)((total + GPU_OP_THREADS - 1) / GPU_OP_THREADS);
        k_ssm_conv_ple_batch<<<blocks, GPU_OP_THREADS>>>(
            op_src(c, 0), c->dst, cw, state, c->od, ck, dil, c->r, c->base);
        CHECK(cudaGetLastError());
        u32 sblocks = (c->od + GPU_OP_THREADS - 1) / GPU_OP_THREADS;
        k_ssm_conv_ple_state<<<sblocks, GPU_OP_THREADS>>>(
            op_src(c, 0), state, c->od, ck, dil, c->r, c->base);
        CHECK(cudaGetLastError());
        return true;
    }
    k_ssm_conv_ple<<<1, GPU_OP_THREADS>>>(
        op_src(c, 0), c->dst, cw, state, c->od, ck, dil, c->r, c->base);
    CHECK(cudaGetLastError());
    return true;
}

static size_t g_ssm_batch_shmem = 0;

static bool gpu_op_ssm_delta(OpCtx *c) {
    u32 st = op_param(c, 0), n_v = op_param(c, 1);
    u32 n_k = op_param(c, 2), hd = op_param(c, 3);
    if (st >= c->g->n_state) return false;
    u32 key_dim = n_k * hd;
    u64 val_dim = (u64)n_v * hd;
    if (c->od != (u32)val_dim) return false;
    float *state = (float *)c->g->state[st];
    const float *a_log = gpu_op_weight_f32(c->node->weights[0]);
    const float *dt_bi = gpu_op_weight_f32(c->node->weights[1]);
    const float *nw = c->node->weights[2] ? gpu_op_weight_f32(c->node->weights[2])
                                          : NULL;
    if (!state || !a_log || !dt_bi || (c->node->weights[2] && !nw)) return false;

    u32 bd = (hd + 31) & ~31u;
    if (bd > 1024 || hd == 0) return false;
    size_t shmem = (3 * (size_t)hd + 32) * sizeof(float);
    u64 fstride = 2 * (u64)key_dim + val_dim;
    const float *fused = op_src(c, 0);
    const float *alpha = op_src(c, 1);
    const float *beta  = op_src(c, 2);

    if (c->r > 1 && bd == hd && (hd % 32) == 0 && hd <= 128) {
        size_t bsh = ((size_t)hd * hd + 2 * (size_t)hd + 32) * sizeof(float);
        if (bsh > g_ssm_batch_shmem) {
            if (cudaFuncSetAttribute(k_ssm_delta_batch,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)bsh) == cudaSuccess)
                g_ssm_batch_shmem = bsh;
            else
                (void)cudaGetLastError();
        }
        if (bsh <= g_ssm_batch_shmem) {
            k_ssm_delta_batch<<<n_v, hd, bsh>>>(
                fused, alpha, beta, a_log, dt_bi, nw, state, c->dst,
                n_v, n_k, hd, c->r, c->base, DEFAULT_EPS);
            CHECK(cudaGetLastError());
            return true;
        }
    }

    for (u32 p = 0; p < c->r; p++) {
        k_ssm_delta<<<n_v, bd, shmem>>>(
            fused + ((u64)c->base + p) * fstride,
            alpha + ((u64)c->base + p) * n_v,
            beta  + ((u64)c->base + p) * n_v,
            a_log, dt_bi, nw, state,
            c->dst + (u64)p * c->od,
            n_v, n_k, hd, key_dim, DEFAULT_EPS);
        CHECK(cudaGetLastError());
    }
    return true;
}

static bool gpu_op_attn(OpCtx *c) {
    KvCache *kc = c->g->plan->cache;
    if (!kc || !kc->std) {
        slog(WARN, (char *)"gpu_op_attn: OP_ATTN requires the std KV cache");
        return false;
    }
    u32 layer = op_param(c, 0);
    u32 win   = op_param(c, 1);   /* sliding window; 0 = full causal */
    AttnKvCache *akc = &kc->std[layer];
    if (!akc->k || !akc->v) return false;

    float *qd  = op_src(c, 0);
    float *kd  = op_src(c, 1);
    float *vd  = op_src(c, 2);
    const float *mask = c->node->src[3] ? op_src(c, 3) : NULL;
    u32 mask_sw = mask ? node_width(c->node->src[3], c->cfg) : 0;
    if (mask) {
        u64 max_keys = (u64)c->pos + c->n;
        u32 max_vis = (win && max_keys > win) ? win : (u32)max_keys;
        if (mask_sw < max_vis) return false;
    }
    u32 n_head = c->cfg->n_head;
    u32 n_kv   = c->cfg->n_kv_head;
    u32 khd    = c->cfg->kv_head_dim;
    u32 gqa    = n_head / n_kv;
    u64 hs     = (u64)akc->cap * khd;

    /* K/V write-through, then causal attention over the cache rows
     * 0..pos+qi (history included).  Mirrors op_attn(). */
    u64 total = (u64)c->n * n_kv * khd;
    k_kv_write<<<op_block_count(total), GPU_OP_THREADS>>>(
        akc->k, akc->v, kd, vd,
        n_kv, khd, c->kv_dim, hs, c->pos, total);
    CHECK(cudaGetLastError());
    akc->n = c->pos + c->n;

    dim3 grid(n_head, c->n);
    size_t shmem = ((size_t)khd + 32 + GPU_OP_THREADS + 2) * sizeof(float);
    k_attn<<<grid, GPU_OP_THREADS, shmem>>>(
        qd, akc->k, akc->v, c->dst,
        gqa, c->cfg->head_dim, khd, c->q_dim, hs, c->pos, c->scale, win,
        mask, mask_sw);
    CHECK(cudaGetLastError());
    (void)c->scr;
    return true;
}

/* Dynamic Inkling-style ops are data-dependent and keep their control
 * flow on the host.  For CUDA, stage their inputs/outputs through host
 * memory; the heavy static matmuls in the same graph still run on the
 * device. */
static bool gpu_host_fallback(OpCtx *c, bool (*fn)(OpCtx *)) {
    if (!c || !c->node || !fn) return false;
    GraphNode local = *c->node;
    GraphNode srccopy[GRAPH_NODE_MAX_SRC];
    GraphNode srccopy2[GRAPH_NODE_MAX_SRC];
    void *hs[2 * GRAPH_NODE_MAX_SRC] = { NULL };
    float *hd = NULL;
    size_t osz = (size_t)c->r * c->od * sizeof(float);
    OpCtx hc;
    bool ok = false;

    for (int k = 0; k < GRAPH_NODE_MAX_SRC; k++) {
        GraphNode *s = c->node->src[k];
        if (!s) { local.src[k] = NULL; continue; }
        size_t bytes = s->data_cap;
        if (bytes == 0) goto fail;
        hs[k] = malloc(bytes);
        if (!hs[k]) goto fail;
        CHECK(cudaMemcpy(hs[k], s->data, bytes, cudaMemcpyDeviceToHost));
        srccopy[k] = *s;
        srccopy[k].data = hs[k];
        local.src[k] = &srccopy[k];
    }
    for (int k = 0; k < GRAPH_NODE_MAX_SRC; k++) {
        GraphNode *s = c->node->src2[k];
        if (!s) { local.src2[k] = NULL; continue; }
        size_t bytes = s->data_cap;
        if (bytes == 0) goto fail;
        hs[GRAPH_NODE_MAX_SRC + k] = malloc(bytes);
        if (!hs[GRAPH_NODE_MAX_SRC + k]) goto fail;
        CHECK(cudaMemcpy(hs[GRAPH_NODE_MAX_SRC + k], s->data, bytes,
                         cudaMemcpyDeviceToHost));
        srccopy2[k] = *s;
        srccopy2[k].data = hs[GRAPH_NODE_MAX_SRC + k];
        local.src2[k] = &srccopy2[k];
    }

    if (osz == 0) goto fail;
    hd = (float *)malloc(osz);
    if (!hd) goto fail;

    hc = *c;
    hc.node = &local;
    hc.dst  = hd;
    ok = fn(&hc);
    if (ok)
        CHECK(cudaMemcpy(c->dst, hd, osz, cudaMemcpyHostToDevice));
    free(hd);
    for (int k = 0; k < 2 * GRAPH_NODE_MAX_SRC; k++) free(hs[k]);
    return ok;

fail:
    free(hd);
    for (int k = 0; k < 2 * GRAPH_NODE_MAX_SRC; k++) free(hs[k]);
    return false;
}

/* ================================================================
 * Dispatch — the GPU twin of graph.c's op_table
 * ================================================================ */

static bool gpu_op_qsa_attn(OpCtx *c) {
    if (!c || !c->g || !c->g->plan || !c->g->plan->cache ||
        !c->g->plan->cache->std || !c->cfg || c->g->state == NULL)
        return false;

    Graph *g = c->g;
    u32 k_st = op_param(c, 5), p_st = op_param(c, 6);
    u32 layer = op_param(c, 0);
    if (k_st >= g->n_state || p_st >= g->n_state) return false;

    size_t out_sz = (size_t)c->r * c->od * sizeof(float);
    void *hs[2 * GRAPH_NODE_MAX_SRC] = { NULL };
    float *hd = NULL;
    void **st_arr = NULL;
    void *ks_h = NULL, *ps_h = NULL, *kh_h = NULL, *vh_h = NULL;
    AttnKvCache *std_copy = NULL;
    GraphNode local = *c->node;
    GraphNode srccopy[GRAPH_NODE_MAX_SRC];
    GraphNode srccopy2[GRAPH_NODE_MAX_SRC];
    GraphPlan lp;
    KvCache lkc;
    AttnKvCache *oakc = NULL;
    u32 khd;
    size_t kv_sz = 0;
    size_t k_st_sz = 0, p_st_sz = 0;
    Graph lg;
    OpCtx hc;
    bool ok = false;

    for (int k = 0; k < GRAPH_NODE_MAX_SRC; k++) {
        GraphNode *s = c->node->src[k];
        if (!s) { local.src[k] = NULL; continue; }
        size_t bytes = s->data_cap;
        if (!bytes) goto done;
        hs[k] = malloc(bytes);
        if (!hs[k]) goto done;
        if (cudaMemcpy(hs[k], s->data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            goto done;
        }
        srccopy[k] = *s;
        srccopy[k].data = hs[k];
        local.src[k] = &srccopy[k];
    }
    for (int k = 0; k < GRAPH_NODE_MAX_SRC; k++) {
        GraphNode *s = c->node->src2[k];
        if (!s) { local.src2[k] = NULL; continue; }
        size_t bytes = s->data_cap;
        if (!bytes) goto done;
        hs[GRAPH_NODE_MAX_SRC + k] = malloc(bytes);
        if (!hs[GRAPH_NODE_MAX_SRC + k]) goto done;
        if (cudaMemcpy(hs[GRAPH_NODE_MAX_SRC + k], s->data, bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            goto done;
        }
        srccopy2[k] = *s;
        srccopy2[k].data = hs[GRAPH_NODE_MAX_SRC + k];
        local.src2[k] = &srccopy2[k];
    }

    k_st_sz = g->state_size[k_st];
    p_st_sz = g->state_size[p_st];
    ks_h = malloc(k_st_sz ? k_st_sz : 1);
    ps_h = malloc(p_st_sz ? p_st_sz : 1);
    st_arr = (void **)malloc((size_t)g->n_state * sizeof(void *));
    if (!ks_h || !ps_h || !st_arr) goto done;
    if (g->state_backend[k_st] == BACKEND_CUDA) {
        if (cudaMemcpy(ks_h, g->state[k_st], k_st_sz, cudaMemcpyDeviceToHost)
            != cudaSuccess) { (void)cudaGetLastError(); goto done; }
    } else {
        memcpy(ks_h, g->state[k_st], k_st_sz);
    }
    if (g->state_backend[p_st] == BACKEND_CUDA) {
        if (cudaMemcpy(ps_h, g->state[p_st], p_st_sz, cudaMemcpyDeviceToHost)
            != cudaSuccess) { (void)cudaGetLastError(); goto done; }
    } else {
        memcpy(ps_h, g->state[p_st], p_st_sz);
    }
    memcpy(st_arr, g->state, (size_t)g->n_state * sizeof(void *));
    st_arr[k_st] = ks_h;
    st_arr[p_st] = ps_h;

    lp = *g->plan;
    lkc = *lp.cache;
    oakc = &lp.cache->std[layer];
    khd = c->cfg->kv_head_dim ? c->cfg->kv_head_dim : c->cfg->head_dim;
    kv_sz = (size_t)oakc->cap * c->cfg->n_kv_head * khd * sizeof(float);
    kh_h = malloc(kv_sz ? kv_sz : 1);
    vh_h = malloc(kv_sz ? kv_sz : 1);
    std_copy = (AttnKvCache *)malloc((size_t)lkc.n_layer * sizeof(AttnKvCache));
    if (!kh_h || !vh_h || !std_copy) goto done;
    if (kv_sz) {
        if (cudaMemcpy(kh_h, oakc->k, kv_sz, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(vh_h, oakc->v, kv_sz, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            goto done;
        }
    }
    memcpy(std_copy, lkc.std, (size_t)lkc.n_layer * sizeof(AttnKvCache));
    std_copy[layer].k = (float *)kh_h;
    std_copy[layer].v = (float *)vh_h;
    lkc.std = std_copy;
    lp.cache = &lkc;

    lg = *g;
    lg.plan = &lp;
    lg.state = st_arr;

    hd = (float *)malloc(out_sz ? out_sz : 1);
    if (!hd) goto done;

    hc = *c;
    hc.g = &lg;
    hc.node = &local;
    hc.dst = hd;
    ok = cpu_op_qsa_attn(&hc);
    if (!ok) goto done;

    if (g->state_backend[k_st] == BACKEND_CUDA) {
        if (cudaMemcpy(g->state[k_st], ks_h, k_st_sz, cudaMemcpyHostToDevice)
            != cudaSuccess) { (void)cudaGetLastError(); ok = false; goto done; }
    } else {
        memcpy(g->state[k_st], ks_h, k_st_sz);
    }
    if (g->state_backend[p_st] == BACKEND_CUDA) {
        if (cudaMemcpy(g->state[p_st], ps_h, p_st_sz, cudaMemcpyHostToDevice)
            != cudaSuccess) { (void)cudaGetLastError(); ok = false; goto done; }
    } else {
        memcpy(g->state[p_st], ps_h, p_st_sz);
    }
    if (kv_sz) {
        if (cudaMemcpy(oakc->k, kh_h, kv_sz, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(oakc->v, vh_h, kv_sz, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
            goto done;
        }
    }
    oakc->n = std_copy[layer].n;
    if (cudaMemcpy(c->dst, hd, out_sz, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
    }

done:
    if (hd) free(hd);
    for (int k = 0; k < 2 * GRAPH_NODE_MAX_SRC; k++) free(hs[k]);
    free(ks_h);
    free(ps_h);
    free(kh_h);
    free(vh_h);
    free(st_arr);
    free(std_copy);
    return ok;
}

bool gpu_graph_op(OpCtx *c) {
    if (!c || !c->g || !c->s || !c->cfg || !c->node || !c->dst || c->od == 0)
        return false;
    switch (c->node->op) {
        case OP_EMBED:          return gpu_op_embed(c);
        case OP_RMS_NORM:       return gpu_op_rms_norm(c);
        case OP_RMS_NORM_HEADS: return gpu_op_rms_norm_heads(c);
        case OP_MATMUL:
        case OP_MATMULARRY:
        case OP_MATMUL_T:       return gpu_op_matmul(c);
        case OP_BIAS:           return gpu_op_bias(c);
        case OP_ADD:
        case OP_MUL:            return gpu_op_binary(c);
        case OP_SILU:           return gpu_op_silu(c);
        case OP_GELU:           return gpu_op_gelu(c);
        case OP_SCALE:          return gpu_op_scale(c);
        case OP_SOFTCAP:        return gpu_op_softcap(c);
        case OP_SOFTMAX:        return gpu_op_softmax(c);
        case OP_SIGMOID:        return gpu_op_sigmoid(c);
        case OP_SIGNED_SQRT:    return gpu_op_signed_sqrt(c);
        case OP_RMS_NORM_GROUPS:return gpu_op_rms_norm_groups(c);
        case OP_GROUP_REDUCE:   return gpu_op_group_reduce(c);
        case OP_BROADCAST_MUL:  return gpu_op_broadcast_mul(c);
        case OP_TOPK:           return gpu_op_topk(c);
        case OP_GATHER_ROWS:    return gpu_op_gather_rows(c);
        case OP_BMM:            return gpu_op_bmm(c);
        case OP_WEIGHTED_SUM:   return gpu_op_weighted_sum(c);
        case OP_NARROW:         return gpu_op_narrow(c);
        case OP_ROPE_NEOX:      return gpu_op_rope_neox(c);
        case OP_ROPE_NORM:      return gpu_op_rope_norm(c);
        case OP_SIGMOID_GATE:   return gpu_op_sigmoid_gate(c);
        case OP_SSM_CONV:       return gpu_op_ssm_conv(c);
        case OP_SSM_CONV_PLE: return gpu_op_ssm_conv_ple(c);
        case OP_SSM_DELTA:      return gpu_op_ssm_delta(c);
        case OP_ATTN:           return gpu_op_attn(c);
        case OP_QSA_ATTN:       return gpu_op_qsa_attn(c);
        case OP_L2_NORM:        return gpu_host_fallback(c, ink_op_l2_norm);
        case OP_RMS_NORM_VEC_NW:return gpu_host_fallback(c, ink_op_rms_norm_vec_nw);
        case OP_CONCAT:         return gpu_host_fallback(c, ink_op_concat);
        case OP_SHORT_CONV:     return gpu_host_fallback(c, ink_op_short_conv);
        case OP_REL_ATTN:       return gpu_host_fallback(c, ink_op_rel_attn);
        case OP_MIX:            return gpu_host_fallback(c, ink_op_mix);
        case OP_CTRL:           return gpu_host_fallback(c, ink_op_ctrl);
        case OP_MOE:            return gpu_host_fallback(c, ink_op_moe);
        case OP_MOE_SWIGLU:     return gpu_host_fallback(c, cpu_op_moe_swiglu);
        case OP_SIGMOID_MUL:    return gpu_host_fallback(c, ink_op_sigmoid_mul);
        /* OP_INPUT has nothing to compute; OP_H2D / OP_D2H stay with
         * the executor. */
        default:                return false;
    }
}
