/*
 * cpu_op.c — CPU graph operators (the op_table formerly in graph.c).
 *
 * Every op function mirrors its CUDA twin in backend/gpu/gpu_op.cu
 * op-for-op — same indexing, same math order, same params[] layout.
 * The executor calls cpu_graph_op() once per node with host-resident
 * pointers; returning false aborts the execution, and an operator must
 * free whatever scratch it allocated before returning.
 */

#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "../../def.h"
#include "../../core.h"
#include "../../kvcache.h"
#include "../../mm.h"
#include "../../model/model.h"
#include "../../slog.h"
#include "cpu.h"
#include "cpu_op.h"

/* Row-major source tensor of edge `k`. */
static float *op_src(const OpCtx *c, int k) {
    return (float *)c->node->src[k]->data;
}

/* Op-specific parameter `k` of the node being executed. */
static u32 op_param(const OpCtx *c, int k) {
    return c->node->params[k];
}

/* Output width of a node, mirroring graph.c node_out_dim() for the
 * cases needed by the generic atomic ops. */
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

/* ---- CPU compute kernels (moved from core.c) -------------------
 * Used only by the op_* functions below, so they live in this
 * translation unit.  The CUDA/Metal twins are device kernels in
 * backend/gpu/gpu_op.cu and backend/metal/metal_op.m. */

/* Stack buffer threshold for bias dequant (see bias_add). */
#define BIAS_BUF_STACK 4096

/* ---- Math primitives ------------------------------------------- */

/* RMS Normalisation: o = x / rms(x) * w  (in-place ok when o == x). */
static void rms_norm(float *o, const float *x, TensorInfo *tw, int n, float eps) {
    u64 tn = tw->dim[0]; /* 1-D weight tensor */
    if ((u64)n > tn) {
        slog(WARN, "rms_norm: n=%d > tensor dim=%llu, clamping", n, (unsigned long long)tn);
        n = (int)tn;
    }
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);

    /* Batch-dequantise the 1-D weight into a contiguous buffer so
     * the hot element-wise multiply loop only touches f32 data. */
    #define RMS_STACK 4096
    float  rms_stack[RMS_STACK];
    float *w_buf = (u64)n <= RMS_STACK ? rms_stack : smalloc((u64)n * sizeof(float));
    tensor_get_f32_batch(tw, 0, (u64)n, w_buf);
    for (int i = 0; i < n; i++)
        o[i] = x[i] * scale * w_buf[i];
    if (w_buf != rms_stack) sfree(w_buf);
    #undef RMS_STACK
}

/* Batch-dequantise a 1-D bias tensor and add it element-wise to dst[0..n-1].
 * Uses a stack buffer when n <= BIAS_BUF_STACK; falls back to heap for
 * oversized tensors (unlikely for bias).  This trades memory for speed:
 * tensor_get_f32_batch uses SIMD block dequant, and the addition loop
 * is trivially auto-vectorisable with contiguous f32 data. */
static void bias_add(float *dst, TensorInfo *tb, u32 n) {
    float  stack_buf[BIAS_BUF_STACK];
    float *buf = n <= BIAS_BUF_STACK ? stack_buf : smalloc((u64)n * sizeof(float));
    tensor_get_f32_batch(tb, 0, n, buf);
    for (u32 i = 0; i < n; i++)
        dst[i] += buf[i];
    if (buf != stack_buf) sfree(buf);
}

/* ---- Parallel mat-vec row workers ----------------------------------
 * Each invocation of the worker computes one output element y[i].
 * The context is shared read-only across threads (it is fully
 * initialised before pthreads_parallel_for is entered), and each
 * worker writes a disjoint index of y, so there is no data race. */
typedef struct {
    float       *y;       /* output row slice                      */
    TensorInfo  *tw;      /* weight tensor                         */
    const float *x;       /* input vector                          */
    u64          cols;    /* row length / dot-product length       */
    const i8    *x_i8;    /* i8-quantised x (i8 dot path only)     */
    float        x_scale; /* scale for x_i8 (i8 dot path only)     */
} MatVecCtx;

/* Standard fused dequant + dot product row worker. */
static void matvec_worker(void *arg, int tid, int i) {
    (void)tid;
    MatVecCtx *c = (MatVecCtx *)arg;
    c->y[i] = gguf_dot_batch(c->tw, (u64)i * c->cols, c->cols, c->x);
}

/* i8 dot-product row worker (ARMv8.2+ dotprod / x86 AVX2/VNNI). */
#if CPU_HAVE_I8_DOT
static void matvec_i8_worker(void *arg, int tid, int i) {
    (void)tid;
    MatVecCtx *c = (MatVecCtx *)arg;
    c->y[i] = gguf_dot_i8_batch(c->tw, (u64)i * c->cols, c->cols,
                                c->x_i8, c->x_scale);
}
#endif

/* Matrix-vector multiply: y = W @ x  (W is [rows × cols], stored row-major).
 * cols is derived from the tensor's last dimension; rows must match dim[0].
 *
 * When trans=true, the weight is treated as transposed: y = W^T @ x.
 * In that case dim[0] is the input dimension and dim[ndim-1] is the output.
 *
 * When pool is non-NULL and has more than one thread, the row loop of the
 * standard (non-transposed) path is dispatched across the worker pool;
 * each row's fused dequant + dot product runs on a separate core.  The
 * transposed path stays serial (its strided gather needs per-row scratch). */
static bool mat_vec_mul(float *y, TensorInfo *tw, const float *x, u64 rows, u64 cols, bool trans, pthreads_t *pool) {
    if (!tw || tw->ndim < 2) {
        slog(WARN, "mat_vec_mul: tensor missing or ndim < 2");
        return false;
    }
    u64 tc = tw->dim[tw->ndim - 1]; /* fastest-varying = column count */
    u64 tr = tw->dim[0];            /* slowest-varying = row count     */

    /* Orientation validation, checked once for both paths. */
    if (trans ? (tr != cols || tc != rows)
              : (tr != rows || tc != cols)) {
        slog(WARN, trans ? "mat_vec_mul trans: dim mismatch cfg=[%lu,%lu] tensor^T=[%lu,%lu]"
                         : "mat_vec_mul: dim mismatch cfg=[%lu,%lu] tensor=[%lu,%lu]",
             (unsigned long)rows, (unsigned long)cols,
             (unsigned long)(trans ? tc : tr), (unsigned long)(trans ? tr : tc));
        return false;
    }

    if (trans) {
        /* Transposed: W stored as [cols × rows], compute y = W^T @ x.
         * Strided access — need a gather buffer. */
        #define MATVEC_STACK 4096
        float  stack_buf[MATVEC_STACK];
        float *w_row = cols <= MATVEC_STACK ? stack_buf : smalloc(cols * sizeof(float));
        if (!w_row) return false;

        for (u64 r = 0; r < rows; r++) {
            for (u64 c = 0; c < cols; c++)
                w_row[c] = tensor_get_f32(tw, c * tc + r);
            float sum = 0.0f;
            for (u64 c = 0; c < cols; c++)
                sum += w_row[c] * x[c];
            y[r] = sum;
        }
        if (w_row != stack_buf) sfree(w_row);
        #undef MATVEC_STACK
    } else {
        /* Standard: W stored as [rows × cols], compute y = W @ x.
         * Contiguous rows — fused dequant + dot. */

        /* Quantise x to i8 once, then reuse it across all rows. */
#if CPU_HAVE_I8_DOT
        if (cpu_i8_dot_supported(tw->type)) {
            i8 *x_i8 = smalloc(cols * sizeof(i8));
            if (!x_i8) return false;
            float x_scale = quantize_f32_to_i8(x, x_i8, cols);
            if (pool && pool->nthreads > 1 && rows > 1) {
                MatVecCtx ctx = { y, tw, x, cols, x_i8, x_scale };
                pthreads_parallel_for(pool, 0, (int)rows, matvec_i8_worker, &ctx);
            } else {
                for (u64 r = 0; r < rows; r++)
                    y[r] = gguf_dot_i8_batch(tw, r * cols, cols,
                                             x_i8, x_scale);
            }
            sfree(x_i8);
        } else
#endif
        {
            if (pool && pool->nthreads > 1 && rows > 1) {
                MatVecCtx ctx = { y, tw, x, cols, NULL, 0.0f };
                pthreads_parallel_for(pool, 0, (int)rows, matvec_worker, &ctx);
            } else {
                for (u64 r = 0; r < rows; r++)
                    y[r] = gguf_dot_batch(tw, r * cols, cols, x);
            }
        }
    }
    return true;
}

/* ---- Parallel mat-mat chunk workers -----------------------------------
 * The product Y[b][r] = W[r] · X[b]  is the matrix multiply Y = X @ W^T.
 * X is transposed once into X^T [cols × batch]; each work item then owns
 * a chunk of output rows r0..r1, dequantises those weight rows into a
 * contiguous buffer and runs the SIMD mul_mat_mat() micro-kernel against
 * X^T.  Per-thread scratch keeps the buffers race-free. */
#define MATMAT_CHUNK 16
typedef struct {
    float       *Y;         /* output matrix [batch × rows]           */
    TensorInfo  *tw;        /* weight tensor                          */
    const float *X_T;       /* transposed input [cols × batch]        */
    u64          batch;
    u64          rows;
    u64          cols;
    u64          tc;        /* tensor column-stride (transposed only) */
    bool         trans;
    float       *row_buf;   /* nthreads × chunk × cols  dequant scratch */
    float       *tmp_buf;   /* nthreads × chunk × batch result scratch  */
} MatMatCtx;

/* Compute output rows [r0, r1) into Y through a single mul_mat_mat call. */
static void matmat_chunk(float *Y, TensorInfo *tw, const float *X_T,
                         u64 batch, u64 rows, u64 cols, u64 tc, bool trans,
                         u64 r0, u64 r1, float *w_row, float *tmp) {
    u64 nchunk = r1 - r0;
    if (trans) {
        for (u64 r = 0; r < nchunk; r++)
            for (u64 ci = 0; ci < cols; ci++)
                w_row[r * cols + ci] = tensor_get_f32(tw, ci * tc + (r0 + r));
    } else {
        for (u64 r = 0; r < nchunk; r++)
            tensor_get_f32_batch(tw, (r0 + r) * cols, cols, w_row + r * cols);
    }

    mul_mat_mat(tmp, w_row, X_T, nchunk, cols, batch);

    for (u64 r = 0; r < nchunk; r++)
        for (u64 b = 0; b < batch; b++)
            Y[b * rows + (r0 + r)] = tmp[r * batch + b];
}

static void matmat_worker(void *arg, int tid, int idx) {
    MatMatCtx *c = (MatMatCtx *)arg;
    u64 r0 = (u64)idx * MATMAT_CHUNK;
    u64 r1 = r0 + MATMAT_CHUNK;
    if (r1 > c->rows) r1 = c->rows;
    matmat_chunk(c->Y, c->tw, c->X_T, c->batch, c->rows, c->cols, c->tc,
                 c->trans, r0, r1,
                 c->row_buf + (u64)tid * MATMAT_CHUNK * c->cols,
                 c->tmp_buf + (u64)tid * MATMAT_CHUNK * c->batch);
}

/* Batch matrix-matrix multiply:  Y[b] = W @ X[b]  for b ∈ [0, batch).
 *
 * Reformulated as Y = X @ W^T: X is transposed once up front and the
 * row loop is chunked so every chunk runs the SIMD mul_mat_mat kernel
 * (4-row micro-block on NEON, 4×8 on AVX2/FMA) with X^T streamed once
 * per chunk, replacing the per-row scalar dot-products.
 *
 * When pool is non-NULL and has more than one thread, the chunks are
 * dispatched across the worker pool; each thread gets its own scratch
 * slices to avoid data races. */
static bool mat_mat_mul(float *Y, TensorInfo *tw, const float *X,
                 u64 batch, u64 rows, u64 cols, bool trans, pthreads_t *pool) {
    if (!tw || tw->ndim < 2) {
        slog(WARN, "mat_mat_mul: tensor missing or ndim < 2");
        return false;
    }
    u64 tc = tw->dim[tw->ndim - 1]; /* fastest-varying = column count */
    u64 tr = tw->dim[0];            /* slowest-varying = row count     */

    if (trans) {
        if (tr != cols || tc != rows) {
            slog(WARN, "mat_mat_mul trans: dim mismatch cfg=[%lu,%lu] tensor^T=[%lu,%lu]",
                 (unsigned long)rows, (unsigned long)cols,
                 (unsigned long)tc, (unsigned long)tr);
            return false;
        }
    } else {
        if (tr != rows || tc != cols) {
            slog(WARN, "mat_mat_mul: dim mismatch cfg=[%lu,%lu] tensor=[%lu,%lu]",
                 (unsigned long)rows, (unsigned long)cols,
                 (unsigned long)tr, (unsigned long)tc);
            return false;
        }
    }

    if (rows == 0 || batch == 0 || cols == 0) return true;

    u64 n_chunks = (rows + MATMAT_CHUNK - 1) / MATMAT_CHUNK;

    /* Transpose the input once: [batch × cols] → [cols × batch]. */
    float *X_T = smalloc((size_t)cols * batch * sizeof(float));
    if (!X_T) {
        slog(WARN, "mat_mat_mul: smalloc failed for X^T [%lu × %lu]",
             (unsigned long)cols, (unsigned long)batch);
        return false;
    }
    for (u64 c = 0; c < cols; c++)
        for (u64 b = 0; b < batch; b++)
            X_T[c * batch + b] = X[b * cols + c];

    /* Parallel path: dispatch chunks across the thread pool. */
    if (pool && pool->nthreads > 1 && n_chunks > 1) {
        int nt = pool->nthreads;
        float *row_buf = smalloc((u64)nt * MATMAT_CHUNK * cols * sizeof(float));
        float *tmp_buf = smalloc((u64)nt * MATMAT_CHUNK * batch * sizeof(float));
        if (!row_buf || !tmp_buf) {
            slog(WARN, "mat_mat_mul: smalloc failed for parallel chunk buffers");
            sfree(X_T); sfree(row_buf); sfree(tmp_buf);
            return false;
        }
        MatMatCtx ctx = { Y, tw, X_T, batch, rows, cols, tc, trans, row_buf, tmp_buf };
        pthreads_parallel_for(pool, 0, (int)n_chunks, matmat_worker, &ctx);
        sfree(row_buf); sfree(tmp_buf);
        sfree(X_T);
        return true;
    }

    /* Serial path: single reusable chunk buffers. */
    float *row_buf = smalloc((size_t)MATMAT_CHUNK * cols * sizeof(float));
    float *tmp_buf = smalloc((size_t)MATMAT_CHUNK * batch * sizeof(float));
    if (!row_buf || !tmp_buf) {
        slog(WARN, "mat_mat_mul: smalloc failed for chunk buffers");
        sfree(X_T); sfree(row_buf); sfree(tmp_buf);
        return false;
    }
    for (u64 ch = 0; ch < n_chunks; ch++) {
        u64 r0 = ch * MATMAT_CHUNK;
        u64 r1 = r0 + MATMAT_CHUNK;
        if (r1 > rows) r1 = rows;
        matmat_chunk(Y, tw, X_T, batch, rows, cols, tc, trans, r0, r1,
                     row_buf, tmp_buf);
    }
    sfree(row_buf); sfree(tmp_buf);
    sfree(X_T);
    return true;
}


/* SiLU activation in-place (stable for large inputs under fast-math). */
static void silu(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = (v >= 0.0f) ? v / (1.0f + expf(-v))
                           : (v * expf(v)) / (1.0f + expf(v));
    }
}

/* Softmax in-place on a slice of length n. */
static void softmax(float *x, u32 n) {
    float mx = x[0];
    for (u32 i = 1; i < n; i++)
        if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (u32 i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    for (u32 i = 0; i < n; i++)
        x[i] /= sum;
}

/* Softplus: y = log(1 + exp(x)), numerically stable.
 * For x > 20, log(1 + e^x) ≈ x, so return x directly to avoid
 * expf overflow (which would otherwise produce +inf). */
static float softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* Sigmoid: stable for large magnitudes under fast-math/vectorisation. */
static float sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

/* ---- SSM (Gated DeltaNet) kernels ----
 * Shared by the eager arch implementations and the graph executor. */

/* In-place RMS normalization of one slice.
 * Equivalent to rms_norm(o, x, weight, eps) with o == x, but takes an
 * already-dequantised weight so callers can hoist the dequant out of
 * their per-row loops. */
static void rms_norm_inplace(float *x, const float *weight, u32 n, float eps) {
    float ss = 0.0f;
    for (u32 j = 0; j < n; j++)
        ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (u32 j = 0; j < n; j++)
        x[j] = x[j] * ss * weight[j];
}

/* L2-normalize each row of a [n_rows, dim] matrix in place.
 * Used for Q and K in the Gated DeltaNet recurrence. */
static void l2_norm_rows(float *x, u32 n_rows, u32 dim, float eps) {
    for (u32 r = 0; r < n_rows; r++) {
        float *row = x + (u64)r * dim;
        float ss = 0.0f;
        for (u32 i = 0; i < dim; i++)
            ss += row[i] * row[i];
        float inv = 1.0f / sqrtf(ss + eps);
        for (u32 i = 0; i < dim; i++)
            row[i] *= inv;
    }
}

/* Depthwise causal Conv1d step for single-token inference.
 * Processes fused QKV output (channels) through a depthwise conv
 * with kernel_size taps, maintaining a ring buffer of previous inputs.
 * weight – [channels * kernel_size] dequantised weight (GGUF layout,
 *          PyTorch Conv1d convention), weight[c * kernel_size + k] for
 *          channel c, tap k.
 *          Tap k multiplies the input from k taps ago: tap 0 is the
 *          OLDEST input (x[t-(K-1)]), tap K-1 is the current input,
 *          matching ggml_ssm_conv and the reference implementation.
 * state  – [(kernel_size-1) * channels] ring buffer (oldest first).
 * On return, state is shifted and the new input is stored. */
static void causal_conv1d_step(float *output, const float *input,
                        const float *weight, float *state,
                        u32 channels, u32 kernel_size) {
    /* Callers run this in-place (output == input), which clobbers the
     * raw inputs before the state update below.  The state must hold
     * the RAW pre-conv inputs — storing the conv outputs there instead
     * corrupts every subsequent token's window and silently diverges
     * the whole recurrence.  Save a copy only when aliased. */
    float *saved = NULL;
    if (input == output) {
        saved = smalloc((u64)channels * sizeof(float));
        memcpy(saved, input, (u64)channels * sizeof(float));
    }
    const float *raw = saved ? saved : input;

    /* State is stored [oldest, ..., newest] = [x[t-(K-1)], ..., x[t-1]]
     * at positions [0, ..., K-2].  Weight tap k (GGUF convention)
     * multiplies the input at lag (K-1-k): state position k for
     * k < K-1, and the current input for k == K-1. */
    for (u32 c = 0; c < channels; c++) {
        float sum = 0.0f;
        for (u32 k = 0; k < kernel_size; k++) {
            float x = (k == kernel_size - 1) ? raw[c]
                                             : state[k * channels + c];
            sum += x * weight[c * kernel_size + k];
        }
        output[c] = sum;
    }
    /* Shift state: drop oldest (index 0), shift remaining left,
     * store current input at the end. */
    if (kernel_size > 1) {
        u32 shift_len = (kernel_size - 2) * channels;
        if (shift_len > 0)
            memmove(state, state + channels, shift_len * sizeof(float));
        memcpy(state + shift_len, raw, channels * sizeof(float));
    }
    sfree(saved);
}

/* Single-step Gated DeltaNet recurrence.
 * Q, K, V     – [n_k_heads * head_dim] for Q/K, [n_v_heads * head_dim] for V
 * state       – [n_v_heads * head_dim * head_dim] recurrent state (in-place)
 * g           – [n_v_heads] decay gate, pre-computed as exp(g_raw)
 * beta        – [n_v_heads] update gate, pre-computed as sigmoid(beta_raw)
 * kv_mem      – [n_v_heads * head_dim] scratch buffer
 * output      – [n_v_heads * head_dim] result
 *
 * Grouped-value attention (GVA): when n_v_heads > n_k_heads the Q/K heads
 * are reused, value head h reading Q/K head `h % n_k_heads`.  That is the
 * mapping ggml_repeat_4d produces in the reference implementation
 * (llama.cpp src/models/qwen35.cpp), which tiles the whole Q/K head block.
 * n_v_heads is always a multiple of n_k_heads. */
static void gated_delta_step(const float *Q, const float *K, const float *V,
                      float *state, const float *g, const float *beta,
                      float *kv_mem, float *output,
                      u32 n_v_heads, u32 n_k_heads, u32 head_dim) {
    u64 d2 = (u64)head_dim * head_dim;
    for (u32 grp = 0; grp < n_v_heads; grp++) {
        u32 kh = n_k_heads ? grp % n_k_heads : 0;   /* GVA head reuse */
        const float *Qg = Q + (u64)kh * head_dim;
        const float *Kg = K + (u64)kh * head_dim;
        const float *Vg = V + (u64)grp * head_dim;
        float *Sg       = state + (u64)grp * d2;
        float *mem      = kv_mem + (u64)grp * head_dim;

        float decay = g[grp];
        float upd   = beta[grp];

        /* 1. Decay: S *= decay */
        for (u64 i = 0; i < d2; i++)
            Sg[i] *= decay;

        /* 2. kv_mem = S^T @ K  →  mem[j] = sum_i Sg[i][j] * Kg[i] */
        memset(mem, 0, head_dim * sizeof(float));
        for (u32 i = 0; i < head_dim; i++) {
            float ki = Kg[i];
            float *row = Sg + (u64)i * head_dim; /* Sg[i][:] */
            for (u32 j = 0; j < head_dim; j++)
                mem[j] += row[j] * ki;
        }

        /* 3. Compute delta vector: delta[j] = (Vg[j] - mem[j]) * beta */
        float delta_j[head_dim];
        for (u32 j = 0; j < head_dim; j++)
            delta_j[j] = (Vg[j] - mem[j]) * upd;

        /* 4. S += K @ delta^T (outer product)
         * 5. output = S^T @ Q (readout) */
        float out_j[head_dim];
        memset(out_j, 0, head_dim * sizeof(float));
        for (u32 i = 0; i < head_dim; i++) {
            float qi = Qg[i];
            float ki = Kg[i];
            float *row = Sg + (u64)i * head_dim;
            for (u32 j = 0; j < head_dim; j++) {
                row[j] += ki * delta_j[j];   /* 4. S[i][j] += K[i] * delta[j] */
                out_j[j] += row[j] * qi;      /* 5. readout */
            }
        }
        memcpy(output + (u64)grp * head_dim, out_j, head_dim * sizeof(float));
    }
}

static bool op_embed(OpCtx *c) {
    TensorInfo *te = c->node->weights[0];
    bool te_trans  = (te->dim[1] == (i64)c->od);
    u32 *tok = (u32 *)c->node->src[0]->data;

    /* Always the full batch: the embedding of every input row is needed. */
    for (u32 p = 0; p < c->n; p++) {
        float *dp = c->dst + (u64)p * c->od;
        if (te_trans) {
            tensor_get_f32_batch(te, (u64)tok[p] * c->od, c->od, dp);
        } else {
            for (u32 j = 0; j < c->od; j++)
                dp[j] = tensor_get_f32(te, (u64)j * c->cfg->n_vocab + tok[p]);
        }
    }
    return true;
}

static bool op_rms_norm(OpCtx *c) {
    TensorInfo *tw = c->node->weights[0];
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++)
        rms_norm(c->dst + (u64)p * c->od, src + ((u64)c->base + p) * c->od,
                 tw, (int)c->od, DEFAULT_EPS);
    return true;
}

static bool op_rms_norm_groups(OpCtx *c) {
    u32 ng = op_param(c, 0), gs = op_param(c, 1);
    u64 n = (u64)ng * gs;
    if (n == 0 || c->od != (u32)n) return false;

    TensorInfo *tw = c->node->weights[0];
    float *w = NULL;
    if (tw) {
        if (tw->n_element < n) return false;
        w = smalloc((size_t)n * sizeof(float));
        if (!w) return false;
        tensor_get_f32_batch(tw, 0, n, w);
    }
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        const float *sp = src + ((u64)c->base + p) * n;
        float *dp = c->dst + (u64)p * n;
        for (u32 g = 0; g < ng; g++) {
            const float *sg = sp + (u64)g * gs;
            float *dg = dp + (u64)g * gs;
            float ss = 0.0f;
            for (u32 i = 0; i < gs; i++) ss += sg[i] * sg[i];
            float scale = 1.0f / sqrtf(ss / (float)gs + DEFAULT_EPS);
            const float *wg = w ? w + (u64)g * gs : NULL;
            for (u32 i = 0; i < gs; i++)
                dg[i] = sg[i] * scale * (wg ? wg[i] : 1.0f);
        }
    }
    sfree(w);
    return true;
}

static bool op_group_reduce(OpCtx *c) {
    u32 ng = op_param(c, 0), gs = op_param(c, 1);
    u32 mode = op_param(c, 2), axis = op_param(c, 3);
    u64 n = (u64)ng * gs;
    if (n == 0 || (mode != 0 && mode != 1) || (axis != 0 && axis != 1))
        return false;
    if ((axis == 0 && c->od != ng) || (axis == 1 && c->od != gs))
        return false;

    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        const float *sp = src + ((u64)c->base + p) * n;
        float *dp = c->dst + (u64)p * c->od;
        if (axis == 0) {
            for (u32 g = 0; g < ng; g++) {
                float sum = 0.0f;
                for (u32 i = 0; i < gs; i++) sum += sp[(u64)g * gs + i];
                dp[g] = mode ? sum / (float)gs : sum;
            }
        } else {
            for (u32 i = 0; i < gs; i++) {
                float sum = 0.0f;
                for (u32 g = 0; g < ng; g++) sum += sp[(u64)g * gs + i];
                dp[i] = mode ? sum / (float)ng : sum;
            }
        }
    }
    return true;
}

static bool op_matmul(OpCtx *c) {
    TensorInfo *w = c->node->weights[0];
    bool tr       = (c->node->op == OP_MATMUL_T);
    if (w->ndim == 1) {
        u32 in = (u32)w->dim[0];
        if (c->od != 1) return false;
        const float *x = op_src(c, 0) + (u64)c->base * in;
        for (u32 p = 0; p < c->r; p++)
            c->dst[p] = gguf_dot_batch(w, 0, in, x + (u64)p * in);
        return true;
    }
    u32 in        = (u32)(tr ? w->dim[0] : w->dim[1]);
    float *x      = op_src(c, 0) + (u64)c->base * in;

    if (c->r == 1)
        return mat_vec_mul(c->dst, w, x, c->od, in, tr, c->s->pthreads);
    return mat_mat_mul(c->dst, w, x, c->r, c->od, in, tr, c->s->pthreads);
}

static bool op_bias(OpCtx *c) {
    TensorInfo *tb = c->node->weights[0];
    float *src = op_src(c, 0);
    u32 nb = tb->n_element < (u64)c->od ? (u32)tb->n_element : c->od;
    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        memcpy(dp, src + ((u64)c->base + p) * c->od, (size_t)c->od * sizeof(float));
        bias_add(dp, tb, nb);
    }
    return true;
}

static bool op_binary(OpCtx *c) {
    bool add = (c->node->op == OP_ADD);
    float *a = op_src(c, 0);
    float *b = op_src(c, 1);
    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        float *ap = a + ((u64)c->base + p) * c->od;
        float *bp = b + ((u64)c->base + p) * c->od;
        if (add)
            for (u32 j = 0; j < c->od; j++) dp[j] = ap[j] + bp[j];
        else
            for (u32 j = 0; j < c->od; j++) dp[j] = ap[j] * bp[j];
    }
    return true;
}

/* Element-wise unary: copy the row, then apply f in place. */
static bool op_unary(OpCtx *c, void (*f)(float *, int)) {
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        memcpy(dp, src + ((u64)c->base + p) * c->od, (size_t)c->od * sizeof(float));
        f(dp, (int)c->od);
    }
    return true;
}

/* softmax() takes a u32 count; adapt it to the unary signature. */
static void softmax_n(float *x, int n) { softmax(x, (u32)n); }

static void sigmoid_n(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = sigmoid(x[i]);
}

static void signed_sqrt_n(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = (v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f)) * sqrtf(fabsf(v));
    }
}

/* tanh-approximation GELU (== ggml_gelu / HF gelu_pytorch_tanh). */
static void gelu_n(float *x, int n) {
    const float GELU_COEF_A     = 0.044715f;
    const float SQRT_2_OVER_PI  = 0.7978845608028654f;
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(SQRT_2_OVER_PI * v * (1.0f + GELU_COEF_A * v * v)));
    }
}

static bool op_silu(OpCtx *c)    { return op_unary(c, silu); }
static bool op_gelu(OpCtx *c)    { return op_unary(c, gelu_n); }
static bool op_softmax(OpCtx *c) { return op_unary(c, softmax_n); }
static bool op_sigmoid(OpCtx *c) { return op_unary(c, sigmoid_n); }
static bool op_signed_sqrt(OpCtx *c) { return op_unary(c, signed_sqrt_n); }

static bool op_broadcast_mul(OpCtx *c) {
    u32 ng = op_param(c, 0), nv = op_param(c, 1);
    if (ng == 0 || nv == 0 || c->od != ng * nv) return false;
    float *gates  = op_src(c, 0);
    float *values = op_src(c, 1);
    for (u32 p = 0; p < c->r; p++) {
        const float *gr = gates  + ((u64)c->base + p) * ng;
        const float *vr = values + ((u64)c->base + p) * nv;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 g = 0; g < ng; g++)
            for (u32 d = 0; d < nv; d++)
                dp[(u64)g * nv + d] = gr[g] * vr[d];
    }
    return true;
}

/* Top-k over a row: output packs [k float values][k u32 indices]. */
static bool op_topk(OpCtx *c) {
    u32 k = op_param(c, 0);
    if (k == 0 || c->od != 2 * k) return false;
    u32 sw = node_width(c->node->src[0], c->cfg);
    if (sw == 0 || k > sw) return false;
    float *src = op_src(c, 0);
    float *vals = smalloc((u64)k * sizeof(float));
    u32   *ids  = smalloc((u64)k * sizeof(u32));
    if (!vals || !ids) { sfree(vals); sfree(ids); return false; }

    for (u32 p = 0; p < c->r; p++) {
        const float *sp = src + ((u64)c->base + p) * sw;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 j = 0; j < k; j++) {
            vals[j] = -INFINITY;
            ids[j]  = 0;
        }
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
    sfree(vals);
    sfree(ids);
    return true;
}

static bool op_gather_rows(OpCtx *c) {
    u32 ids_per_row = op_param(c, 0), row_dim = op_param(c, 1);
    if (ids_per_row == 0 || row_dim == 0 ||
        c->od != ids_per_row * row_dim)
        return false;
    u32 ids_stride = node_width(c->node->src[0], c->cfg);
    if (ids_stride < ids_per_row) ids_stride = ids_per_row;
    TensorInfo *table = c->node->weights[0];
    if (!table || table->ndim < 2 || table->dim[1] < (i64)row_dim)
        return false;
    u64 n_rows = (u64)table->dim[0];
    u64 row_stride = (u64)table->dim[1];

    const u32 *ids = (const u32 *)op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        const u32 *ip = ids + ((u64)c->base + p) * ids_stride;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 h = 0; h < ids_per_row; h++) {
            u64 id = ip[h];
            if (id >= n_rows) return false;
            tensor_get_f32_batch(table, id * row_stride, row_dim,
                                 dp + (u64)h * row_dim);
        }
    }
    return true;
}

static bool op_bmm(OpCtx *c) {
    u32 m = op_param(c, 0), k = op_param(c, 1), n = op_param(c, 2);
    bool ta = op_param(c, 3) != 0, tb = op_param(c, 4) != 0;
    if (m == 0 || k == 0 || n == 0 || c->od != m * n) return false;
    u32 a_width = m * k, b_width = k * n;
    float *a = op_src(c, 0);
    float *b = op_src(c, 1);
    for (u32 p = 0; p < c->r; p++) {
        const float *ap = a + ((u64)c->base + p) * a_width;
        const float *bp = b + ((u64)c->base + p) * b_width;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 i = 0; i < m; i++) {
            for (u32 j = 0; j < n; j++) {
                float sum = 0.0f;
                for (u32 t = 0; t < k; t++) {
                    float av = ta ? ap[(u64)t * m + i]
                                  : ap[(u64)i * k + t];
                    float bv = tb ? bp[(u64)j * k + t]
                                  : bp[(u64)t * n + j];
                    sum += av * bv;
                }
                dp[(u64)i * n + j] = sum;
            }
        }
    }
    return true;
}

static bool op_weighted_sum(OpCtx *c) {
    u32 ns = op_param(c, 0), od = op_param(c, 1);
    if (ns == 0 || od == 0 || c->od != od) return false;
    u32 w_stride = node_width(c->node->src[1], c->cfg);
    if (w_stride < ns) return false;
    float *slots = op_src(c, 0);
    float *weights = op_src(c, 1);
    for (u32 p = 0; p < c->r; p++) {
        const float *sp = slots + ((u64)c->base + p) * ns * od;
        const float *wp = weights + ((u64)c->base + p) * w_stride;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 d = 0; d < od; d++) {
            float sum = 0.0f;
            for (u32 s = 0; s < ns; s++)
                sum += sp[(u64)s * od + d] * wp[s];
            dp[d] = sum;
        }
    }
    return true;
}

static bool op_narrow(OpCtx *c) {
    u32 off = op_param(c, 0), len = op_param(c, 1);
    if (len == 0 || c->od != len) return false;
    u32 sw = node_width(c->node->src[0], c->cfg);
    if (sw == 0 || (u64)off + len > sw) return false;
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        memcpy(c->dst + (u64)p * len,
               src + ((u64)c->base + p) * sw + off,
               (size_t)len * sizeof(float));
    }
    return true;
}

static bool op_scale(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        const float *sp = src + ((u64)c->base + p) * c->od;
        for (u32 j = 0; j < c->od; j++)
            dp[j] = sp[j] * scale;
    }
    return true;
}

/* Gemma final-logit soft cap: out = tanh(x / cap) * cap. */
static bool op_softcap(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float cap;
    memcpy(&cap, &bits, sizeof(cap));
    float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        const float *sp = src + ((u64)c->base + p) * c->od;
        for (u32 j = 0; j < c->od; j++)
            dp[j] = tanhf(sp[j] / cap) * cap;
    }
    return true;
}


/* Partial RoPE: rotates only the first rope_dim dimensions of each head.
 * head_dim is the full head dimension (stride between heads),
 * rope_dim is how many dims to rotate (64 of 256 for Qwen3.5).
 * Pairs are (i, i + rope_dim/2) within the first rope_dim dims, matching
 * ggml's NEOX/MROPE rotation; the remaining dims are copied unchanged. */
static void rope_partial(float *buf, u32 n_heads, u32 head_dim, u32 rope_dim, u32 pos, float theta_base) {
    u32 half    = rope_dim / 2;       /* pair stride within rotated span */
    u32 n_pairs = rope_dim / 2;       /* how many pairs to rotate    */
    for (u32 h = 0; h < n_heads; h++) {
        float *bh = buf + (u64)h * head_dim;
        for (u32 i = 0; i < n_pairs; i++) {
            float theta  = 1.0f / powf(theta_base, (float)(2 * i) / (float)rope_dim);
            float c      = cosf((float)pos * theta);
            float s      = sinf((float)pos * theta);
            float a      = bh[i], b = bh[i + half];
            bh[i]        = a * c - b * s;
            bh[i + half] = a * s + b * c;
        }
    }
}

static bool op_rope_neox(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float theta;
    memcpy(&theta, &bits, sizeof(theta));
    u32 heads = op_param(c, 1);
    u32 hdim  = op_param(c, 2);
    u32 rdim  = op_param(c, 3);
    float *src = op_src(c, 0);

    for (u32 p = 0; p < c->r; p++) {
        u32 abspos = c->pos + c->base + p;   /* absolute position */
        float *dp  = c->dst + (u64)p * c->od;
        memcpy(dp, src + (u64)(c->base + p) * c->od, (size_t)c->od * sizeof(float));
        /* rope_partial degenerates to rope_neox for rdim == hdim. */
        rope_partial(dp, heads, hdim, rdim, abspos, theta);
    }
    return true;
}

/* Consecutive-pair RoPE (GGML_ROPE_TYPE_NORM), used by Llama-family
 * models.  Rotates (x[i], x[i+1]) pairs; dims past rope_dim are copied. */
static bool op_rope_norm(OpCtx *c) {
    u32 bits = op_param(c, 0);
    float theta;
    memcpy(&theta, &bits, sizeof(theta));
    u32 heads = op_param(c, 1);
    u32 hdim  = op_param(c, 2);
    u32 rdim  = op_param(c, 3);
    float *src = op_src(c, 0);

    for (u32 p = 0; p < c->r; p++) {
        u32 abspos = c->pos + c->base + p;
        float *dp  = c->dst + (u64)p * c->od;
        memcpy(dp, src + (u64)(c->base + p) * c->od, (size_t)c->od * sizeof(float));
        for (u32 h = 0; h < heads; h++) {
            float *bh = dp + (u64)h * hdim;
            for (u32 i = 0; i < rdim; i += 2) {
                float t = 1.0f / powf(theta, (float)i / (float)rdim);
                float cs = cosf((float)abspos * t);
                float sn = sinf((float)abspos * t);
                float a = bh[i], b = bh[i + 1];
                bh[i]     = a * cs - b * sn;
                bh[i + 1] = a * sn + b * cs;
            }
        }
    }
    return true;
}

static bool op_rms_norm_heads(OpCtx *c) {
    /* Per-head RMS norm over [n_heads] slices of head_dim, read at
     * in_stride and written at out_stride.  Q-norm over a fused
     * [q, gate] projection uses in_stride == 2*head_dim, which also
     * drops the (unnormed) gate half. */
    u32 nh = op_param(c, 0), hd = op_param(c, 1);
    u32 is = op_param(c, 2), os = op_param(c, 3);
    float *src = op_src(c, 0);
    float *nw  = smalloc((u64)hd * sizeof(float));
    if (!nw) return false;
    tensor_get_f32_batch(c->node->weights[0], 0, hd, nw);

    for (u32 p = 0; p < c->r; p++) {
        const float *sp = src + ((u64)c->base + p) * (u64)nh * is;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 h = 0; h < nh; h++) {
            float *o = dp + (u64)h * os;
            memcpy(o, sp + (u64)h * is, (size_t)hd * sizeof(float));
            rms_norm_inplace(o, nw, hd, DEFAULT_EPS);
        }
    }
    sfree(nw);
    return true;
}

static bool op_sigmoid_gate(OpCtx *c) {
    /* out = a * sigmoid(gate), gate taken from the second half of each
     * 2*head_dim block of the fused source. */
    u32 nh = op_param(c, 0), hd = op_param(c, 1);
    float *a  = op_src(c, 0);
    float *gt = op_src(c, 1);

    for (u32 p = 0; p < c->r; p++) {
        const float *ap = a  + ((u64)c->base + p) * c->od;
        const float *gp = gt + ((u64)c->base + p) * (u64)nh * 2 * hd;
        float *dp = c->dst + (u64)p * c->od;
        for (u32 h = 0; h < nh; h++)
            for (u32 d = 0; d < hd; d++)
                dp[(u64)h * hd + d] =
                    ap[(u64)h * hd + d] * sigmoid(gp[(u64)h * 2 * hd + hd + d]);
    }
    return true;
}

static bool op_ssm_conv(OpCtx *c) {
    /* Depthwise causal conv1d over the fused QKV projection, advancing
     * the per-layer ring buffer one row at a time. */
    u32 st = op_param(c, 0), ck = op_param(c, 1);
    if (st >= c->g->n_state) return false;
    float *state = (float *)c->g->state[st];
    float *src   = op_src(c, 0);
    float *cw    = smalloc((u64)ck * c->od * sizeof(float));
    if (!cw) return false;
    tensor_get_f32_batch(c->node->weights[0], 0, (u64)ck * c->od, cw);

    for (u32 p = 0; p < c->r; p++) {
        float *dp = c->dst + (u64)p * c->od;
        memcpy(dp, src + ((u64)c->base + p) * c->od, (size_t)c->od * sizeof(float));
        causal_conv1d_step(dp, dp, cw, state, c->od, ck);
    }
    sfree(cw);
    return true;
}

static bool op_ssm_conv_ple(OpCtx *c) {
    /* Dilated depthwise causal conv1d (PLE n-gram conv): tap k reads
     * raw input at lag (kernel - 1 - k) * dilation.  The state holds
     * the last (kernel - 1) * dilation raw input rows, oldest first. */
    u32 st = op_param(c, 0), ck = op_param(c, 1), dil = op_param(c, 2);
    if (st >= c->g->n_state || ck == 0 || dil == 0) return false;
    float *state = (float *)c->g->state[st];
    float *src   = op_src(c, 0);
    u32 channels = c->od;
    u32 hist     = (ck - 1) * dil;
    float *cw    = smalloc((u64)ck * channels * sizeof(float));
    if (!cw) return false;
    tensor_get_f32_batch(c->node->weights[0], 0, (u64)ck * channels, cw);

    for (u32 p = 0; p < c->r; p++) {
        const float *sp = src + ((u64)c->base + p) * channels;
        float *dp = c->dst + (u64)p * channels;
        for (u32 ch = 0; ch < channels; ch++) {
            float sum = 0.0f;
            for (u32 k = 0; k < ck; k++) {
                float x = (k == ck - 1)
                        ? sp[ch]
                        : state[(u64)k * dil * channels + ch];
                sum += x * cw[(u64)ch * ck + k];
            }
            dp[ch] = sum;
        }
        if (hist > 0) {
            if (hist > 1)
                memmove(state, state + channels,
                        (u64)(hist - 1) * channels * sizeof(float));
            memcpy(state + (u64)(hist - 1) * channels, sp,
                   (u64)channels * sizeof(float));
        }
    }
    sfree(cw);
    return true;
}

/* Softmax top-k SwiGLU MoE with separate gate/up/down expert tensors.
 * Routed output already excludes the shared expert (built as ordinary
 * graph matmuls by the architecture). */
bool cpu_op_moe_swiglu(OpCtx *c) {
    if (!c || !c->node || !c->dst) return false;

    u32 n_exp  = op_param(c, 0);
    u32 n_used = op_param(c, 1);
    u32 n_ff   = op_param(c, 2);
    u32 ne     = c->cfg->n_embd;
    TensorInfo *t_gi = c->node->weights[0];
    TensorInfo *t_ge = c->node->weights[1];
    TensorInfo *t_ue = c->node->weights[2];
    TensorInfo *t_dn = c->node->weights[3];

    if (!t_gi || !t_ge || !t_ue || !t_dn || ne == 0 || c->od != ne ||
        n_exp == 0 || n_used == 0 || n_used > n_exp || n_ff == 0)
        return false;

    u64 gate_elems = (u64)n_exp * n_ff * ne;
    u64 down_elems = (u64)n_exp * ne * n_ff;
    if ((u64)t_gi->n_element < (u64)n_exp * ne ||
        (u64)t_ge->n_element < gate_elems ||
        (u64)t_ue->n_element < gate_elems ||
        (u64)t_dn->n_element < down_elems) {
        slog(WARN, "moe_swiglu: expert tensor shape mismatch");
        return false;
    }

    float *probs  = smalloc((u64)n_exp * sizeof(float));
    u32   *chosen = smalloc((u64)n_used * sizeof(u32));
    float *weights = smalloc((u64)n_used * sizeof(float));
    float *hidden = smalloc((u64)n_ff * sizeof(float));
    if (!probs || !chosen || !weights || !hidden) {
        sfree(probs); sfree(chosen); sfree(weights); sfree(hidden);
        return false;
    }

    const float *src = op_src(c, 0);
    for (u32 p = 0; p < c->r; p++) {
        const float *x = src + ((u64)c->base + p) * ne;
        float *dst = c->dst + (u64)p * ne;

        /* Router: softmax over all experts, then top-k. */
        for (u32 e = 0; e < n_exp; e++)
            probs[e] = gguf_dot_batch(t_gi, (u64)e * ne, ne, x);
        softmax(probs, n_exp);

        for (u32 k = 0; k < n_used; k++) {
            i32 best = -1;
            float bestv = -INFINITY;
            for (u32 e = 0; e < n_exp; e++) {
                bool taken = false;
                for (u32 j = 0; j < k; j++)
                    if (chosen[j] == e) { taken = true; break; }
                if (!taken && probs[e] > bestv) {
                    bestv = probs[e];
                    best = (i32)e;
                }
            }
            if (best < 0) {
                slog(WARN, "moe_swiglu: selection failed at row %u", p);
                sfree(probs); sfree(chosen); sfree(weights); sfree(hidden);
                return false;
            }
            chosen[k] = (u32)best;
            weights[k] = probs[best];
        }

        /* norm_topk_prob = true in Qwen4-Exp. */
        float wsum = 0.0f;
        for (u32 k = 0; k < n_used; k++) wsum += weights[k];
        float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;

        memset(dst, 0, (size_t)ne * sizeof(float));

        for (u32 k = 0; k < n_used; k++) {
            u32 e = chosen[k];
            float w = weights[k] * inv;
            u64 gbase = (u64)e * n_ff * ne;
            u64 dbase = (u64)e * ne * n_ff;

            for (u32 r = 0; r < n_ff; r++) {
                u64 off = gbase + (u64)r * ne;
                float g = gguf_dot_batch(t_ge, off, ne, x);
                float u = gguf_dot_batch(t_ue, off, ne, x);
                hidden[r] = (g * sigmoid(g)) * u;
            }
            for (u32 j = 0; j < ne; j++) {
                float v = gguf_dot_batch(t_dn, dbase + (u64)j * n_ff, n_ff,
                                         hidden);
                dst[j] += w * v;
            }
        }
    }

    sfree(probs); sfree(chosen); sfree(weights); sfree(hidden);
    return true;
}

static bool op_ssm_delta(OpCtx *c) {
    /* Gated DeltaNet recurrence.  Sequential over rows by construction:
     * each row advances the recurrent state. */
    u32 st = op_param(c, 0), n_v = op_param(c, 1);
    u32 n_k = op_param(c, 2), hd = op_param(c, 3);
    if (st >= c->g->n_state) return false;
    u32 key_dim = n_k * hd;
    u64 val_dim = (u64)n_v * hd;
    if (c->od != (u32)val_dim) return false;
    float *state = (float *)c->g->state[st];
    float *fused = op_src(c, 0);
    float *alpha = op_src(c, 1);
    float *beta  = op_src(c, 2);

    /* Per-call scratch: gates, dequantised params, and a private
     * [q|k|v] copy (the fused source is shared with other consumers
     * and must not be mutated). */
    float *gv    = smalloc((u64)n_v * sizeof(float));
    float *bv    = smalloc((u64)n_v * sizeof(float));
    float *a_log = smalloc((u64)n_v * sizeof(float));
    float *dt_bi = smalloc((u64)n_v * sizeof(float));
    float *nw    = smalloc((u64)hd * sizeof(float));
    float *mem   = smalloc(val_dim * sizeof(float));
    float *qkv   = smalloc((2 * (u64)key_dim + val_dim) * sizeof(float));
    if (!gv || !bv || !a_log || !dt_bi || !nw || !mem || !qkv) {
        sfree(gv); sfree(bv); sfree(a_log); sfree(dt_bi);
        sfree(nw); sfree(mem); sfree(qkv);
        return false;
    }
    tensor_get_f32_batch(c->node->weights[0], 0, n_v, a_log);
    tensor_get_f32_batch(c->node->weights[1], 0, n_v, dt_bi);
    if (c->node->weights[2]) tensor_get_f32_batch(c->node->weights[2], 0, hd, nw);

    for (u32 p = 0; p < c->r; p++) {
        u64 fstride = 2 * (u64)key_dim + val_dim;
        const float *fp = fused + ((u64)c->base + p) * fstride;
        const float *ap = alpha + ((u64)c->base + p) * n_v;
        const float *bp = beta  + ((u64)c->base + p) * n_v;
        float *dp = c->dst + (u64)p * c->od;

        /* ssm.a already stores -exp(A_log) in the GGUF (converter:
         * A_log → -exp(A_log)), so the decay gate is
         * g = exp(ssm.a * softplus(alpha + dt_bias)). */
        for (u32 i = 0; i < n_v; i++) {
            gv[i] = expf(a_log[i] * softplus(ap[i] + dt_bi[i]));
            bv[i] = sigmoid(bp[i]);
        }

        memcpy(qkv, fp, fstride * sizeof(float));
        float *q_d = qkv, *k_d = qkv + key_dim, *v_d = qkv + 2 * key_dim;
        l2_norm_rows(q_d, n_k, hd, DEFAULT_EPS);
        l2_norm_rows(k_d, n_k, hd, DEFAULT_EPS);
        /* Q *= 1/sqrt(head_dim): the S^T q readout carries no 1/sqrt(d)
         * of its own, so the scale lives on q. */
        float q_scale = 1.0f / sqrtf((float)hd);
        for (u32 i = 0; i < key_dim; i++)
            q_d[i] *= q_scale;

        gated_delta_step(q_d, k_d, v_d, state, gv, bv, mem, dp, n_v, n_k, hd);

        /* Per-value-head RMS norm on the delta output. */
        if (c->node->weights[2])
            for (u32 grp = 0; grp < n_v; grp++)
                rms_norm_inplace(dp + (u64)grp * hd, nw, hd, DEFAULT_EPS);
    }
    sfree(gv); sfree(bv); sfree(a_log); sfree(dt_bi);
    sfree(nw); sfree(mem); sfree(qkv);
    return true;
}

static bool op_mamba2_conv(OpCtx *c) {
    /* Mamba2 conv stage.  Convolve the xBC slice of the fused ssm_in
     * projection with the per-channel kernel, add the bias, apply SiLU
     * and advance the per-layer (kernel-1) ring buffer.  The input and
     * output live in different slots, so this is an ordinary (non
     * in-place) depthwise convolution. */
    u32 st = op_param(c, 0), ck = op_param(c, 1);
    u32 d_inner = op_param(c, 2), ng = op_param(c, 3);
    u32 ds = op_param(c, 4), nh = op_param(c, 5);
    if (st >= c->g->n_state || ck == 0 || d_inner == 0 || ng == 0 || ds == 0)
        return false;

    u32 conv_dim = d_inner + 2 * ng * ds;
    u32 proj_w   = conv_dim + d_inner + nh;   /* z | xBC | dt */
    if (c->od != conv_dim) return false;

    float *state = (float *)c->g->state[st];
    float *src   = op_src(c, 0);
    float *cw    = smalloc((u64)ck * conv_dim * sizeof(float));
    float *bias  = NULL;
    if (!cw) return false;
    tensor_get_f32_batch(c->node->weights[0], 0, (u64)ck * conv_dim, cw);
    if (c->node->weights[1]) {
        bias = smalloc((u64)conv_dim * sizeof(float));
        if (!bias) { sfree(cw); return false; }
        tensor_get_f32_batch(c->node->weights[1], 0, conv_dim, bias);
    }

    for (u32 p = 0; p < c->r; p++) {
        const float *raw = src + ((u64)c->base + p) * proj_w + d_inner;
        float *dp = c->dst + (u64)p * c->od;

        for (u32 ch = 0; ch < conv_dim; ch++) {
            float sum = 0.0f;
            for (u32 k = 0; k < ck; k++) {
                float x = (k == ck - 1) ? raw[ch]
                                        : state[k * conv_dim + ch];
                sum += x * cw[ch * ck + k];
            }
            if (bias) sum += bias[ch];
            dp[ch] = sum / (1.0f + expf(-sum));
        }

        if (ck > 1) {
            u32 shift_len = (ck - 2) * conv_dim;
            if (shift_len > 0)
                memmove(state, state + conv_dim, (size_t)shift_len * sizeof(float));
            memcpy(state + shift_len, raw, (size_t)conv_dim * sizeof(float));
        }
    }
    sfree(cw);
    sfree(bias);
    return true;
}

static bool op_mamba2_scan(OpCtx *c) {
    /* Mamba2 selective scan.  x/B/C come from the conv output, z/dt
     * from the fused ssm_in projection.  Each row advances the
     * recurrent state, then the D skip and the SiLU z gate are applied
     * (optionally followed by the grouped output RMS norm). */
    u32 st = op_param(c, 0), nh = op_param(c, 1), hd = op_param(c, 2);
    u32 ds = op_param(c, 3), ng = op_param(c, 4), d_inner = op_param(c, 5);
    if (st >= c->g->n_state || nh == 0 || hd == 0 || ds == 0 || ng == 0)
        return false;
    if (nh % ng != 0 || nh * hd != d_inner || c->od != d_inner) return false;

    u32 conv_dim = d_inner + 2 * ng * ds;
    u32 proj_w   = conv_dim + d_inner + nh;   /* z | xBC | dt */
    u32 gsize    = d_inner / ng;
    u32 heads_per_group = nh / ng;

    float *state = (float *)c->g->state[st];
    float *xbc   = op_src(c, 0);
    float *proj  = op_src(c, 1);

    float *avec = smalloc((u64)nh * sizeof(float));
    float *dvec = smalloc((u64)nh * sizeof(float));
    float *dtb  = smalloc((u64)nh * sizeof(float));
    float *nw   = c->node->weights[3] ? smalloc((u64)d_inner * sizeof(float)) : NULL;
    if (!avec || !dvec || !dtb || (c->node->weights[3] && !nw)) {
        sfree(avec); sfree(dvec); sfree(dtb); sfree(nw);
        return false;
    }
    tensor_get_f32_batch(c->node->weights[0], 0, nh, avec);
    tensor_get_f32_batch(c->node->weights[1], 0, nh, dvec);
    tensor_get_f32_batch(c->node->weights[2], 0, nh, dtb);
    if (nw) tensor_get_f32_batch(c->node->weights[3], 0, d_inner, nw);

    for (u32 p = 0; p < c->r; p++) {
        const float *xr = xbc  + ((u64)c->base + p) * conv_dim;
        const float *pr = proj + ((u64)c->base + p) * proj_w;
        const float *B  = xr + d_inner;
        const float *C  = B + ng * ds;
        const float *dt = pr + d_inner + conv_dim;
        float *dp = c->dst + (u64)p * c->od;

        for (u32 h = 0; h < nh; h++) {
            float dtv = softplus(dt[h] + dtb[h]);
            float dA  = expf(dtv * avec[h]);
            u32 g     = h / heads_per_group;
            const float *bg = B + (u64)g * ds;
            const float *cg = C + (u64)g * ds;

            for (u32 d = 0; d < hd; d++) {
                u32 ii = h * hd + d;
                float xv  = xr[ii];
                float xdt = xv * dtv;
                float sum = 0.0f;
                float *sp = state + (u64)ii * ds;
                for (u32 i = 0; i < ds; i++) {
                    float sv = sp[i] * dA + bg[i] * xdt;
                    sp[i] = sv;
                    sum += sv * cg[i];
                }
                float y = sum + xv * dvec[h];
                float z = pr[ii];
                dp[ii] = y * (z / (1.0f + expf(-z)));
            }
        }
        if (nw)
            for (u32 g = 0; g < ng; g++)
                rms_norm_inplace(dp + (u64)g * gsize, nw + (u64)g * gsize,
                                 gsize, DEFAULT_EPS);
    }
    sfree(avec); sfree(dvec); sfree(dtb); sfree(nw);
    return true;
}

static void qsa_heap_sift_down(float *val, u32 *idx, u32 n, u32 i) {
    for (;;) {
        u32 l = 2 * i + 1;
        if (l >= n) break;
        u32 r = l + 1;
        u32 m = l;
        if (r < n && val[r] < val[l]) m = r;
        if (val[i] <= val[m]) break;
        float tv = val[i]; val[i] = val[m]; val[m] = tv;
        u32 ti = idx[i]; idx[i] = idx[m]; idx[m] = ti;
        i = m;
    }
}

static void qsa_heap_add(float *val, u32 *idx, u32 *n, u32 cap,
                         float v, u32 id) {
    if (cap == 0) return;
    if (*n < cap) {
        u32 i = (*n)++;
        val[i] = v;
        idx[i] = id;
        while (i > 0) {
            u32 p = (i - 1) / 2;
            if (val[p] <= val[i]) break;
            float tv = val[p]; val[p] = val[i]; val[i] = tv;
            u32 ti = idx[p]; idx[p] = idx[i]; idx[i] = ti;
            i = p;
        }
    } else if (v > val[0]) {
        val[0] = v;
        idx[0] = id;
        qsa_heap_sift_down(val, idx, *n, 0);
    }
}

/* Normalize one indexer key vector and apply partial RoPE in place. */
static void qsa_norm_rope(float *v, const float *norm_w, u32 dim,
                          u32 rope_dim, u32 pos, float theta) {
    float ss = 0.0f;
    for (u32 i = 0; i < dim; i++) ss += v[i] * v[i];
    float sc = 1.0f / sqrtf(ss / (float)dim + DEFAULT_EPS);
    for (u32 i = 0; i < dim; i++) v[i] *= sc * norm_w[i];
    rope_partial(v, 1, dim, rope_dim, pos, theta);
}

static bool op_qsa_attn(OpCtx *c) {
    /* Sparse QSA attention: write K/V into the standard cache, maintain
     * the indexer raw-key cache and completed block pools, select the
     * top compressed blocks plus the incomplete tail per query, and
     * attend only over those token positions. */
    u32 layer   = op_param(c, 0);
    u32 ratio   = op_param(c, 1);
    u32 top_k   = op_param(c, 2);
    u32 idx_nh  = op_param(c, 3);
    u32 idx_dim = op_param(c, 4);
    u32 k_st    = op_param(c, 5);
    u32 p_st    = op_param(c, 6);
    u32 theta_bits = op_param(c, 7);
    u32 rope_dim = op_param(c, 8);
    float theta;
    memcpy(&theta, &theta_bits, sizeof(theta));

    KvCache *kc = c->g->plan ? c->g->plan->cache : NULL;
    if (!kc || !kc->std || layer >= kc->n_layer) return false;
    AttnKvCache *akc = &kc->std[layer];
    if (!akc->k || !akc->v) return false;

    if (k_st >= c->g->n_state || p_st >= c->g->n_state ||
        ratio == 0 || top_k == 0 || idx_nh == 0 || idx_dim == 0 ||
        rope_dim == 0 || rope_dim > idx_dim)
        return false;

    float *kcache = (float *)c->g->state[k_st];
    float *pcache = (float *)c->g->state[p_st];
    if (!kcache || !pcache || !c->node->weights[0] ||
        !c->node->src2[0])
        return false;
    TensorInfo *t_knorm = c->node->weights[0];
    if (t_knorm->n_element < idx_dim || c->od != c->q_dim) return false;

    u32 n_head = c->cfg->n_head;
    u32 n_kv   = c->cfg->n_kv_head;
    u32 hd     = c->cfg->head_dim;
    u32 khd    = c->cfg->kv_head_dim ? c->cfg->kv_head_dim : hd;
    if (n_kv == 0 || n_head % n_kv != 0 || hd != khd) return false;
    u32 gqa = n_head / n_kv;
    u32 hs  = akc->cap * khd;

    u32 n_tok = c->r;
    u32 base  = c->base;
    u32 pos0  = c->pos + base;
    if ((u64)pos0 + n_tok > c->s->ctx_size) return false;

    float *q    = op_src(c, 0);
    float *k    = op_src(c, 1);
    float *v    = op_src(c, 2);
    float *iq   = op_src(c, 3);
    float *ikr  = (float *)c->node->src2[0]->data;
    u32 q_dim   = c->q_dim;
    u32 kv_dim  = c->kv_dim;

    KvRadixCache *radix = (KvRadixCache *)c->g->plan->radix;
    u32 *slots = NULL;
    if (radix) {
        if (radix->req.len < pos0 + n_tok) return false;
        slots = radix->req.slots;
    }

    /* Write K/V into the standard attention cache. */
    for (u32 i = 0; i < n_tok; i++) {
        u32 pos = pos0 + i;
        u32 slot = slots ? slots[pos] : pos;
        if (slot >= akc->cap) return false;
        const float *kr = k + (u64)(base + i) * kv_dim;
        const float *vr = v + (u64)(base + i) * kv_dim;
        for (u32 h = 0; h < n_kv; h++) {
            memcpy(akc->k + (u64)h * hs + (u64)slot * khd,
                   kr + (u64)h * khd, (size_t)khd * sizeof(float));
            memcpy(akc->v + (u64)h * hs + (u64)slot * khd,
                   vr + (u64)h * khd, (size_t)khd * sizeof(float));
        }
    }
    akc->n = pos0 + n_tok;

    float *knorm = smalloc((u64)idx_dim * sizeof(float));
    float *mean  = smalloc((u64)idx_dim * sizeof(float));
    u32 heap_cap = top_k / ratio;
    if (heap_cap == 0) {
        sfree(knorm); sfree(mean);
        return false;
    }
    float *heap_val = smalloc((u64)heap_cap * sizeof(float));
    u32   *heap_idx = smalloc((u64)heap_cap * sizeof(u32));
    u32   *sel_pos  = smalloc((u64)(top_k + ratio + 1) * sizeof(u32));
    bool ok = false;
    if (!knorm || !mean || !heap_val || !heap_idx || !sel_pos) goto done;
    tensor_get_f32_batch(t_knorm, 0, idx_dim, knorm);

    /* Cache raw indexer keys for this chunk. */
    for (u32 i = 0; i < n_tok; i++) {
        memcpy(kcache + (u64)(pos0 + i) * idx_dim,
               ikr + (u64)(base + i) * idx_dim,
               (size_t)idx_dim * sizeof(float));
    }

    /* Pool any blocks completed inside this chunk. */
    for (u32 i = 0; i < n_tok; i++) {
        u32 pos = pos0 + i;
        if ((pos + 1) % ratio != 0) continue;
        u32 block = (pos + 1) / ratio - 1;
        u64 start = (u64)block * ratio;
        for (u32 d = 0; d < idx_dim; d++) {
            float sum = 0.0f;
            for (u32 j = 0; j < ratio; j++)
                sum += kcache[(start + j) * idx_dim + d];
            mean[d] = sum / (float)ratio;
        }
        qsa_norm_rope(mean, knorm, idx_dim, rope_dim, (u32)start, theta);
        memcpy(pcache + (u64)block * idx_dim, mean,
               (size_t)idx_dim * sizeof(float));
    }

    float *dst = c->dst;
    float inv_idx = 1.0f / sqrtf((float)idx_dim);

    for (u32 p = 0; p < n_tok; p++) {
        u32 qpos = pos0 + p;
        const float *qrow = q + (u64)(base + p) * q_dim;
        const float *iqrow = iq + (u64)(base + p) * (u64)idx_nh * idx_dim;
        float *drow = dst + (u64)p * q_dim;
        memset(drow, 0, (size_t)q_dim * sizeof(float));

        u32 complete = (qpos + 1) / ratio;
        u32 heap_n = 0;
        for (u32 b = 0; b < complete; b++) {
            const float *pool = pcache + (u64)b * idx_dim;
            float score = 0.0f;
            for (u32 h = 0; h < idx_nh; h++) {
                const float *qh = iqrow + (u64)h * idx_dim;
                float dot = 0.0f;
                for (u32 d = 0; d < idx_dim; d++) dot += qh[d] * pool[d];
                if (dot > 0.0f) score += dot;
            }
            score *= inv_idx;
            qsa_heap_add(heap_val, heap_idx, &heap_n, heap_cap, score, b);
        }

        u32 n_sel = 0;
        u32 sel_cap = top_k + ratio + 1;
        for (u32 j = 0; j < heap_n; j++) {
            u64 start = (u64)heap_idx[j] * ratio;
            for (u32 j2 = 0; j2 < ratio; j2++) {
                if (n_sel >= sel_cap) goto done;
                sel_pos[n_sel++] = (u32)(start + j2);
            }
        }
        u32 tail_start = complete * ratio;
        for (u32 pk = tail_start; pk <= qpos; pk++) {
            if (n_sel >= sel_cap) goto done;
            sel_pos[n_sel++] = pk;
        }
        if (n_sel == 0) sel_pos[n_sel++] = qpos;

        for (u32 h = 0; h < n_head; h++) {
            const float *qh = qrow + (u64)h * hd;
            u32 kv_h = h / gqa;
            const float *kh_base = akc->k + (u64)kv_h * hs;
            const float *vh_base = akc->v + (u64)kv_h * hs;
            float *oh = drow + (u64)h * hd;

            for (u32 t = 0; t < n_sel; t++) {
                u32 pk = sel_pos[t];
                u32 slot = slots ? slots[pk] : pk;
                if (slot >= akc->cap) goto done;
                const float *kr = kh_base + (u64)slot * khd;
                float sum = 0.0f;
                for (u32 d = 0; d < khd; d++) sum += qh[d] * kr[d];
                c->scr[t] = sum * c->scale;
            }
            softmax(c->scr, n_sel);

            for (u32 t = 0; t < n_sel; t++) {
                u32 pk = sel_pos[t];
                u32 slot = slots ? slots[pk] : pk;
                const float *vr = vh_base + (u64)slot * khd;
                float w = c->scr[t];
                for (u32 d = 0; d < khd; d++) oh[d] += w * vr[d];
            }
        }
    }
    ok = true;

done:
    sfree(knorm);
    sfree(mean);
    sfree(heap_val);
    sfree(heap_idx);
    sfree(sel_pos);
    return ok;
}

bool cpu_op_qsa_attn(OpCtx *c) {
    return op_qsa_attn(c);
}

static bool op_attn(OpCtx *c) {
    /* Write the batch's K/V into the plan's cache at positions
     * pos..pos+n-1, then attend causally over the cached keys (rows
     * 0..pos+qi) — history included. */
    KvCache *kc = c->g->plan->cache;
    if (!kc || !kc->std) {
        slog(WARN, "cpu_graph_op: OP_ATTN requires the std KV cache");
        return false;
    }
    u32 layer = op_param(c, 0);
    u32 win   = op_param(c, 1);   /* sliding window; 0 = full causal */
    AttnKvCache *akc = &kc->std[layer];
    if (!akc->k || !akc->v) return false;

    float *qd  = op_src(c, 0);
    float *kd  = op_src(c, 1);
    float *vd  = op_src(c, 2);
    float *mask = c->node->src[3] ? op_src(c, 3) : NULL;
    u32 mask_sw = mask ? node_width(c->node->src[3], c->cfg) : 0;
    if (mask && mask_sw == 0) return false;
    u32 n_head = c->cfg->n_head;
    u32 n_kv   = c->cfg->n_kv_head;
    u32 hd     = c->cfg->head_dim;
    u32 khd    = c->cfg->kv_head_dim;
    u32 gqa    = n_head / n_kv;
    u32 hs     = akc->cap * khd;   /* stride between heads */

    KvRadixCache *radix = (KvRadixCache *)c->g->plan->radix;
    u32 *slots = NULL;
    if (radix) {
        if (radix->req.len < c->pos + c->n) return false;
        slots = radix->req.slots;
    }

    /* K/V write-through (head-major: [head][pos][dim]). */
    for (u32 i = 0; i < c->n; i++) {
        u32 slot = slots ? slots[c->pos + i] : c->pos + i;
        if (slot >= akc->cap) return false;
        const float *kr = kd + (u64)i * c->kv_dim;
        const float *vr = vd + (u64)i * c->kv_dim;
        for (u32 h = 0; h < n_kv; h++) {
            memcpy(akc->k + (u64)h * hs + (u64)slot * khd,
                   kr + (u64)h * khd, (size_t)khd * sizeof(float));
            memcpy(akc->v + (u64)h * hs + (u64)slot * khd,
                   vr + (u64)h * khd, (size_t)khd * sizeof(float));
        }
    }
    akc->n = c->pos + c->n;

    memset(c->dst, 0, (size_t)c->n * c->q_dim * sizeof(float));
    for (u32 h = 0; h < n_head; h++) {
        u32 kv_h = h / gqa;
        float *kh_base = akc->k + (u64)kv_h * hs;
        float *vh_base = akc->v + (u64)kv_h * hs;
        for (u32 qi = 0; qi < c->n; qi++) {
            float *qh = qd + (u64)qi * c->q_dim + (u64)h * hd;
            u32 n_keys = c->pos + qi + 1;   /* causal */

            /* Sliding window: only the last `win` keys (including the
             * current one) stay visible; win == 0 means full causal. */
            u32 start = (win && n_keys > win) ? n_keys - win : 0;
            u32 n_vis = n_keys - start;

            if (slots) {
                for (u32 t = 0; t < n_vis; t++) {
                    u32 slot = slots[start + t];
                    if (slot >= akc->cap) return false;
                    const float *kr = kh_base + (u64)slot * khd;
                    float sum = 0.0f;
                    for (u32 d = 0; d < khd; d++)
                        sum += kr[d] * qh[d];
                    c->scr[t] = sum * c->scale;
                }
            } else {
                /* Scores = K-block [n_vis × khd] (contiguous per head) @ qh.
                 * SIMD matrix-vector dot, then apply the 1/sqrt(kv_head_dim)
                 * scale once to the whole score vector. */
                mul_mat_vec(c->scr, kh_base + (u64)start * khd, qh, n_vis, khd);
                for (u32 t = 0; t < n_vis; t++)
                    c->scr[t] *= c->scale;
            }
            if (mask) {
                const float *mr = mask + (u64)qi * mask_sw;
                if (mask_sw >= n_keys) {
                    for (u32 t = 0; t < n_vis; t++)
                        c->scr[t] += mr[start + t];
                } else if (mask_sw >= n_vis) {
                    for (u32 t = 0; t < n_vis; t++)
                        c->scr[t] += mr[t];
                } else {
                    return false;
                }
            }
            softmax(c->scr, n_vis);

            float *oh = c->dst + (u64)qi * c->q_dim + (u64)h * hd;
            if (slots) {
                for (u32 t = 0; t < n_vis; t++) {
                    u32 slot = slots[start + t];
                    float st = c->scr[t];
                    const float *vt = vh_base + (u64)slot * khd;
                    for (u32 d = 0; d < khd; d++)
                        oh[d] += st * vt[d];
                }
            } else {
                float *vt = vh_base + (u64)start * khd;
                for (u32 t = 0; t < n_vis; t++, vt += khd) {
                    float st = c->scr[t];
                    for (u32 d = 0; d < khd; d++)
                        oh[d] += st * vt[d];
                }
            }
        }
    }
    return true;
}

/* ================================================================
 * Dispatch — the CPU twin of graph.c's former op_table
 * ================================================================ */

bool cpu_graph_op(OpCtx *c) {
    if (!c || !c->g || !c->s || !c->cfg || !c->node || !c->dst || c->od == 0)
        return false;
    switch (c->node->op) {
        case OP_EMBED:          return op_embed(c);
        case OP_RMS_NORM:       return op_rms_norm(c);
        case OP_RMS_NORM_HEADS: return op_rms_norm_heads(c);
        case OP_MATMUL:
        case OP_MATMULARRY:
        case OP_MATMUL_T:       return op_matmul(c);
        case OP_BIAS:           return op_bias(c);
        case OP_ADD:
        case OP_MUL:            return op_binary(c);
        case OP_SILU:           return op_silu(c);
        case OP_GELU:           return op_gelu(c);
        case OP_SCALE:          return op_scale(c);
        case OP_SOFTCAP:        return op_softcap(c);
        case OP_SOFTMAX:        return op_softmax(c);
        case OP_SIGMOID:        return op_sigmoid(c);
        case OP_SIGNED_SQRT:    return op_signed_sqrt(c);
        case OP_RMS_NORM_GROUPS:return op_rms_norm_groups(c);
        case OP_GROUP_REDUCE:   return op_group_reduce(c);
        case OP_BROADCAST_MUL:  return op_broadcast_mul(c);
        case OP_TOPK:           return op_topk(c);
        case OP_GATHER_ROWS:    return op_gather_rows(c);
        case OP_BMM:            return op_bmm(c);
        case OP_WEIGHTED_SUM:   return op_weighted_sum(c);
        case OP_NARROW:         return op_narrow(c);
        case OP_ROPE_NEOX:      return op_rope_neox(c);
        case OP_ROPE_NORM:      return op_rope_norm(c);
        case OP_SIGMOID_GATE:   return op_sigmoid_gate(c);
        case OP_SSM_CONV:       return op_ssm_conv(c);
        case OP_SSM_CONV_PLE: return op_ssm_conv_ple(c);
        case OP_SSM_DELTA:      return op_ssm_delta(c);
        case OP_MAMBA2_CONV:    return op_mamba2_conv(c);
        case OP_MAMBA2_SCAN:    return op_mamba2_scan(c);
        case OP_ATTN:           return op_attn(c);
        case OP_QSA_ATTN:       return op_qsa_attn(c);
        case OP_L2_NORM:        return ink_op_l2_norm(c);
        case OP_RMS_NORM_VEC_NW:return ink_op_rms_norm_vec_nw(c);
        case OP_CONCAT:         return ink_op_concat(c);
        case OP_SHORT_CONV:     return ink_op_short_conv(c);
        case OP_REL_ATTN:       return ink_op_rel_attn(c);
        case OP_MIX:            return ink_op_mix(c);
        case OP_CTRL:           return ink_op_ctrl(c);
        case OP_MOE:            return ink_op_moe(c);
        case OP_MOE_SWIGLU:     return cpu_op_moe_swiglu(c);
        case OP_SIGMOID_MUL:    return ink_op_sigmoid_mul(c);
        /* OP_INPUT has nothing to compute; OP_H2D / OP_D2H stay with
         * the executor. */
        default:                return false;
    }
}
