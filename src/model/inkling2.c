/*
 * Inkling-2 / Inkling-2-Loop.
 *
 * The architecture combines:
 *   - short causal convolutions on K, V, the attention output and the
 *     feed-forward output,
 *   - relative-position attention with per-head learned distance profiles
 *     and a learned attention sink,
 *   - block-wise cross-layer residual mixing (attention over depth),
 *   - sigmoid-routed SiTU mixture-of-experts,
 *   - an optional recurrent depth loop over a contiguous layer core.
 *
 * The graph builder unrolls the looped visits and composes the pass from
 * generic graph operators.  Each visit owns a separate host KV / short
 * convolution slot while sharing the same physical weights.  CUDA and
 * Metal run the static matmuls/norms on device; the data-dependent helpers
 * fall back to the host implementation (CUDA stages activations through
 * host memory, Metal uses its shared arena).
 */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "model.h"
#include "../backend/cpu/cpu.h"
#include "../core.h"
#include "../graph.h"
#include "../mm.h"
#include "../pthreads.h"
#include "../slog.h"
#include "../tokenizer.h"
#include "../utils.h"

#define INK_MAX_BLOCKS 6
#define INK_EPS         1e-6f

typedef struct {
    TensorInfo *wq, *wk, *wv, *wo, *wgate, *wrel; /* quantised weights */
    TensorInfo *gate_up_exps, *down_exps;

    float *gate_inp;       /* [n_expert * n_embd]  */
    float *exp_probs_b;    /* [n_expert]           */
    float *gate_scale;     /* [n_expert] outer expert scales, or NULL */
    float *down_scale;     /* [n_expert] outer expert scales, or NULL */
    float *q_clip;         /* [n_head * head_dim]  */
    float *rel_clip;       /* [n_head * n_rel]     */
    float *rel_bias;       /* [extent * n_rel]     */
    float *sink_proj;      /* [n_head * n_embd]    */

    float *k_conv;         /* [kv_dim * k]         */
    float *v_conv;         /* [kv_dim * k]         */
    float *attn_post_conv; /* [n_embd * k]         */
    float *ffn_post_conv;  /* [n_embd * k]         */
    float *k_conv_proj;    /* [k*n_kv * n_embd]    */
    float *v_conv_proj;    /* [k*n_kv * n_embd]    */

    float *norm_attn, *norm_q, *norm_k, *norm_v, *norm_ffn;

    float *attn_res_q;     /* [n_res_q * n_embd]   */
    float *ffn_res_q;      /* [n_embd]             */
    u32    n_res_q;

    /* Recurrent-depth controls (only present on core layers). */
    float *msg_query;      /* [4 * n_embd]         */
    float *ctrl_down[4];   /* [rank * 2*n_embd]    */
    float *ctrl_gain[4];   /* [n_embd * rank]      */
    float *ctrl_forget[4]; /* [n_embd * rank]      */

    /* TensorInfo pointers used by the graph builder; the float copies
     * above are only used by the CPU op implementations. */
    TensorInfo *ti_gate_inp, *ti_exp_probs_b, *ti_gate_scale, *ti_down_scale;
    TensorInfo *ti_q_clip, *ti_rel_clip, *ti_rel_bias, *ti_sink_proj;
    TensorInfo *ti_k_conv, *ti_v_conv, *ti_attn_post_conv, *ti_ffn_post_conv;
    TensorInfo *ti_k_conv_proj, *ti_v_conv_proj;
    TensorInfo *ti_norm_attn, *ti_norm_q, *ti_norm_k, *ti_norm_v, *ti_norm_ffn;
    TensorInfo *ti_attn_res_q, *ti_ffn_res_q, *ti_msg_query;
    TensorInfo *ti_ctrl_down[4], *ti_ctrl_gain[4], *ti_ctrl_forget[4];

    u32  extent;
    bool is_swa;
} InkLayer;

typedef struct {
    Model   *m;
    Weights *w;
    u32      n_phys, n_slots;
    u32      n_embd, n_head, n_kv, head_dim, kv_dim, q_dim;
    u32      n_vocab, n_vocab_pad, ctx;

    u32   n_conv, n_rel, swa, rel_extent;
    float rms_eps, qk_clip, rel_clip, situ_beta, situ_lin;
    float exp_scale, log_alpha, softcap;
    u32   log_floor;
    u32   n_exp, n_exp_used, n_ff_exp;
    u32   block_size;
    u32   core_start, core_end, passes, gate_rank;
    bool  varying;

    InkLayer *layers;

    float *tok_norm, *out_norm, *out_res_q;

    float  *kv;        /* [n_slots][2][ctx][kv_dim] */
    float  *conv;      /* [n_slots][(k-1)*conv_channels] */
    size_t  kv_slot, conv_slot;
    u32     conv_channels;

    u32 cap;
    float *x, *inpSA, *prelude;
    float *attn_in[3];
    float *q, *k, *v, *r, *dyn_k, *dyn_v;
    float *gate, *proj, *ffn_inp, *ffn_mix;
    float *moe_gateup, *moe_h, *moe_down, *router;
    float *msg, *mix_out[4];
    float *norm_states;
    float *ctrl_gate, *ctrl_vec, *gain_buf, *forget_buf;
    float *conv_tmp;
    float *attn_scores;
    float *blocks_store, *bank_store;

    /* generic-op scratch */
    float *clip_tmp;
    float *rel_bias_tmp;
    float *conv_w_tmp;
    float *query_tmp;
    float *_exp_probs_tmp;
    float *_gate_scale_tmp;
    float *_down_scale_tmp;
} Ink2;

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

static TensorInfo *ink_find(Model *m, const char *fmt, ...) {
    char name[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);

    for (u64 i = 0; i < m->n_tensor; i++)
        if (key_streq(m->tensor[i].key, name)) return &m->tensor[i];
    return NULL;
}

static float *ink_load_f32(TensorInfo *t) {
    if (!t) return NULL;
    float *p = scalloc(t->n_element, sizeof(float));
    tensor_get_f32_batch(t, 0, t->n_element, p);
    return p;
}

static void ink_rms(float *dst, const float *src, const float *weight,
                    u32 n, float eps) {
    float ss = 0.0f;
    for (u32 i = 0; i < n; i++) ss += src[i] * src[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    if (weight)
        for (u32 i = 0; i < n; i++) dst[i] = src[i] * scale * weight[i];
    else
        for (u32 i = 0; i < n; i++) dst[i] = src[i] * scale;
}

static float ink_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static bool ink_meta_i32(Model *m, const char *pfx, const char *suffix,
                         i32 *out) {
    char key[160];
    snprintf(key, sizeof(key), "%s.%s", pfx, suffix);
    return model_get_i32(m, key, out);
}

static bool ink_meta_f32(Model *m, const char *pfx, const char *suffix,
                         float *out) {
    char key[160];
    snprintf(key, sizeof(key), "%s.%s", pfx, suffix);
    return model_get_f32(m, key, out);
}

/* ------------------------------------------------------------------ */
/* matrix products                                                     */
/* ------------------------------------------------------------------ */

typedef struct {
    float       *out;
    TensorInfo  *tw;
    const float *x;
    u32          nt, rows, cols;
    u64          base;
} InkMM;

static void ink_mm_worker(void *arg, int tid, int row) {
    (void)tid;
    InkMM *c = (InkMM *)arg;

    /* Dequantise the row once, then reuse it for every token in the
     * micro-batch.  This matters for NVFP4 / IQ experts where the fused
     * per-element fallback would otherwise dominate. */
    static __thread float *rowbuf;
    static __thread u64 rowcap;
    if (rowcap < c->cols) {
        sfree(rowbuf);
        rowbuf = smalloc((u64)c->cols * sizeof(float));
        rowcap = c->cols;
    }

    gguf_dequant_batch(c->tw, c->base + (u64)row * c->cols, c->cols, rowbuf);
    for (u32 t = 0; t < c->nt; t++) {
        const float *x = c->x + (u64)t * c->cols;
        float sum = 0.0f;
        for (u32 j = 0; j < c->cols; j++) sum += rowbuf[j] * x[j];
        c->out[(u64)t * c->rows + (u32)row] = sum;
    }
}

static void ink_mm(float *out, TensorInfo *tw, const float *x, u32 nt,
                   u32 rows, u32 cols, u64 base, pthreads_t *pool) {
    InkMM c = { out, tw, x, nt, rows, cols, base };
    if (pool && rows > 1)
        pthreads_parallel_for(pool, 0, (int)rows, ink_mm_worker, &c);
    else
        for (u32 r = 0; r < rows; r++) ink_mm_worker(&c, 0, (int)r);
}

/* ------------------------------------------------------------------ */
/* cross-layer residual mixing                                         */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* shared host-side implementations for the generic Inkling ops        */
/* ------------------------------------------------------------------ */

static float *ink_src(OpCtx *c, int k) {
    return (float *)c->node->src[k]->data;
}

bool ink_op_l2_norm(OpCtx *c) {
    u32 bits = c->node->params[0];
    float threshold;
    memcpy(&threshold, &bits, sizeof(threshold));
    u32 vec = c->node->params[1], scale_heads = c->node->params[2];
    if (!vec || !scale_heads || c->od % vec) return false;

    Ink2 *ws = (Ink2 *)c->s->arch_data;
    TensorInfo *ts = c->node->weights[0];
    float *scale = NULL;
    if (ts) {
        scale = ws->clip_tmp;
        tensor_get_f32_batch(ts, 0, ts->n_element, scale);
    }

    float *x = ink_src(c, 0);
    u32 nvec = c->od / vec;
    for (u32 p = 0; p < c->r; p++) {
        float *row = x + ((u64)c->base + p) * c->od;
        for (u32 v = 0; v < nvec; v++) {
            float *q = row + (u64)v * vec;
            if (scale) {
                const float *s = scale + (u64)(v % scale_heads) * vec;
                for (u32 j = 0; j < vec; j++) q[j] *= s[j];
            }
            float ss = 0.0f;
            for (u32 j = 0; j < vec; j++) ss += q[j] * q[j];
            float norm = sqrtf(ss);
            float fac = norm > threshold ? threshold / norm : 1.0f;
            for (u32 j = 0; j < vec; j++) q[j] *= fac;
        }
        memcpy(c->dst + (u64)p * c->od, row,
               (size_t)c->od * sizeof(float));
    }
    return true;
}

bool ink_op_rms_norm_vec_nw(OpCtx *c) {
    u32 vec_bits = c->node->params[0], eps_bits = c->node->params[1];
    u32 vec;
    float eps;
    memcpy(&vec, &vec_bits, sizeof(vec));
    memcpy(&eps, &eps_bits, sizeof(eps));
    if (!vec || c->od % vec) return false;

    float *x = ink_src(c, 0);
    u32 nvec = c->od / vec;
    for (u32 p = 0; p < c->r; p++) {
        const float *src = x + ((u64)c->base + p) * c->od;
        float *dst = c->dst + (u64)p * c->od;
        for (u32 v = 0; v < nvec; v++)
            ink_rms(dst + (u64)v * vec, src + (u64)v * vec, NULL, vec, eps);
    }
    return true;
}

bool ink_op_concat(OpCtx *c) {
    u32 wa = c->node->params[0], wb = c->node->params[1];
    if (wa + wb != c->od) return false;
    float *a = ink_src(c, 0), *b = ink_src(c, 1);
    for (u32 p = 0; p < c->r; p++) {
        float *d = c->dst + (u64)p * c->od;
        memcpy(d, a + ((u64)c->base + p) * wa, (size_t)wa * sizeof(float));
        memcpy(d + wa, b + ((u64)c->base + p) * wb,
               (size_t)wb * sizeof(float));
    }
    return true;
}

bool ink_op_short_conv(OpCtx *c) {
    u32 state_id = c->node->params[0];
    u32 K         = c->node->params[1];
    u32 channels  = c->node->params[2];
    u32 n_heads   = c->node->params[3];
    u32 offset    = c->node->params[4];
    if (state_id >= c->g->n_state || !K || channels != c->od ||
        !n_heads || channels % n_heads) return false;

    Ink2 *ws = (Ink2 *)c->s->arch_data;
    float *state = (float *)c->g->state[state_id];
    TensorInfo *tw = c->node->weights[0];
    float *weight = ws->conv_w_tmp;
    tensor_get_f32_batch(tw, 0, tw->n_element, weight);

    float *src = ink_src(c, 0);
    float *dyn = c->node->src[1] ? ink_src(c, 1) : NULL;
    u32 cph = channels / n_heads;
    float scale = 1.0f / sqrtf((float)((dyn ? 2 : 1) * K + 1));
    u32 stride = ws->conv_channels;

    for (u32 p = 0; p < c->r; p++) {
        const float *in = src + ((u64)c->base + p) * channels;
        float *out = c->dst + (u64)p * c->od;
        memcpy(ws->conv_tmp, in, (size_t)channels * sizeof(float));
        for (u32 ch = 0; ch < channels; ch++) {
            u32 h = ch / cph;
            float sum = 0.0f;
            for (u32 k = 0; k < K; k++) {
                float v = (k == K - 1)
                        ? ws->conv_tmp[ch]
                        : state[(u64)k * stride + offset + ch];
                float w = weight[(u64)ch * K + k];
                if (dyn)
                    w += dyn[(u64)p * (K * n_heads) + (u64)h * K + (K - 1 - k)];
                sum += v * w;
            }
            out[ch] = (ws->conv_tmp[ch] + sum) * scale;
        }
        for (u32 k = 0; k + 1 < K - 1; k++)
            memcpy(state + (u64)k * stride + offset,
                   state + (u64)(k + 1) * stride + offset,
                   (size_t)channels * sizeof(float));
        if (K > 1)
            memcpy(state + (u64)(K - 2) * stride + offset, ws->conv_tmp,
                   (size_t)channels * sizeof(float));
    }
    return true;
}

bool ink_op_rel_attn(OpCtx *c) {
    u32 kv_state = c->node->params[0];
    u32 window   = c->node->params[1];
    u32 extent   = c->node->params[2];
    u32 nrel     = c->node->params[3];
    u32 log_scale= c->node->params[4];
    u32 alpha_bits = c->node->params[5];
    u32 floor_n  = c->node->params[6];
    float alpha;
    memcpy(&alpha, &alpha_bits, sizeof(alpha));

    if (kv_state >= c->g->n_state || !nrel) return false;

    Ink2 *ws = (Ink2 *)c->s->arch_data;
    ArchConfig *cfg = c->cfg;
    u32 nh = cfg->n_head, nkv = cfg->n_kv_head;
    u32 hd = cfg->kv_head_dim ? cfg->kv_head_dim : cfg->head_dim;
    u32 q_dim = nh * hd, kv_dim = nkv * hd;
    u32 gqa = nh / nkv;

    float *q = ink_src(c, 0);
    float *k = ink_src(c, 1);
    float *v = ink_src(c, 2);
    float *r = ink_src(c, 3);
    float *sink = c->node->src2[0] ? (float *)c->node->src2[0]->data : NULL;
    if (!sink) return false;

    TensorInfo *tb = c->node->weights[0];
    float *bias = ws->rel_bias_tmp;
    tensor_get_f32_batch(tb, 0, tb->n_element, bias);

    float *kv = (float *)c->g->state[kv_state];
    size_t kstride = (size_t)c->s->ctx_size * kv_dim;
    float *kc = kv;
    float *vc = kv + kstride;

    u32 p0 = c->pos + c->base;
    for (u32 p = 0; p < c->r; p++) {
        u32 pos = p0 + p;
        memcpy(kc + (u64)pos * kv_dim, k + (u64)p * kv_dim,
               (size_t)kv_dim * sizeof(float));
        memcpy(vc + (u64)pos * kv_dim, v + (u64)p * kv_dim,
               (size_t)kv_dim * sizeof(float));
    }

    float inv = 1.0f / sqrtf((float)hd);
    for (u32 p = 0; p < c->r; p++) {
        u32 qpos = p0 + p;
        u32 nkeys = qpos + 1;
        u32 start = (window && nkeys > window) ? nkeys - window : 0;
        u32 nvis = nkeys - start;
        float tau = 1.0f;
        if (log_scale) {
            float ratio = (float)(qpos + 1) / (float)floor_n;
            if (ratio < 1.0f) ratio = 1.0f;
            tau = 1.0f + alpha * logf(ratio);
        }
        for (u32 h = 0; h < nh; h++) {
            const float *qh = q + (u64)p * q_dim + (u64)h * hd;
            u32 kvh = h / gqa;
            const float *rh = r + ((u64)p * nh + h) * nrel;
            float sink_h = sink[(u64)p * nh + h];

            for (u32 i = 0; i < nvis; i++) {
                u32 j = start + i;
                const float *kh = kc + (u64)j * kv_dim + (u64)kvh * hd;
                float sc = 0.0f;
                for (u32 d = 0; d < hd; d++) sc += qh[d] * kh[d];
                sc *= inv;
                u32 dist = qpos - j;
                if (dist < extent) {
                    const float *rb = bias + (u64)dist * nrel;
                    float b = 0.0f;
                    for (u32 rr = 0; rr < nrel; rr++) b += rh[rr] * rb[rr];
                    sc += b;
                }
                ws->attn_scores[i] = sc * tau - sink_h;
            }
            float maxs = 0.0f;
            for (u32 i = 0; i < nvis; i++)
                if (ws->attn_scores[i] > maxs) maxs = ws->attn_scores[i];
            float sum = expf(-maxs);
            for (u32 i = 0; i < nvis; i++) {
                ws->attn_scores[i] = expf(ws->attn_scores[i] - maxs);
                sum += ws->attn_scores[i];
            }
            float isum = 1.0f / sum;
            float *oh = c->dst + (u64)p * q_dim + (u64)h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (u32 i = 0; i < nvis; i++) {
                u32 j = start + i;
                float pr = ws->attn_scores[i] * isum;
                const float *vh = vc + (u64)j * kv_dim + (u64)kvh * hd;
                for (u32 d = 0; d < hd; d++) oh[d] += pr * vh[d];
            }
        }
    }
    return true;
}

bool ink_op_mix(OpCtx *c) {
    u32 n_states = c->node->params[0];
    u32 qi       = c->node->params[1];
    Ink2 *ws = (Ink2 *)c->s->arch_data;
    u32 ne = ws->n_embd;
    if (!n_states || qi * ne >= c->node->weights[0]->n_element) return false;

    float *states = ink_src(c, 0);
    TensorInfo *tq = c->node->weights[0];
    float *query = ws->query_tmp;
    tensor_get_f32_batch(tq, 0, tq->n_element, query);
    const float *qv = query + (u64)qi * ne;
    float inv = 1.0f / sqrtf((float)ne);

    for (u32 p = 0; p < c->r; p++) {
        const float *sp = states + ((u64)c->base + p) * n_states * ne;
        for (u32 s = 0; s < n_states; s++)
            ink_rms(ws->norm_states + (u64)s * ne, sp + (u64)s * ne,
                    NULL, ne, INK_EPS);
        float maxs = -INFINITY;
        for (u32 s = 0; s < n_states; s++) {
            const float *nsv = ws->norm_states + (u64)s * ne;
            float dot = 0.0f;
            for (u32 j = 0; j < ne; j++) dot += nsv[j] * qv[j];
            ws->attn_scores[s] = dot * inv;
            if (ws->attn_scores[s] > maxs) maxs = ws->attn_scores[s];
        }
        float sum = 0.0f;
        for (u32 s = 0; s < n_states; s++) {
            ws->attn_scores[s] = expf(ws->attn_scores[s] - maxs);
            sum += ws->attn_scores[s];
        }
        float isum = 1.0f / sum;
        float *dp = c->dst + (u64)p * ne;
        memset(dp, 0, (size_t)ne * sizeof(float));
        for (u32 s = 0; s < n_states; s++) {
            float pr = ws->attn_scores[s] * isum;
            const float *nsv = ws->norm_states + (u64)s * ne;
            for (u32 j = 0; j < ne; j++) dp[j] += pr * nsv[j];
        }
    }
    return true;
}

bool ink_op_ctrl(OpCtx *c) {
    Ink2 *ws = (Ink2 *)c->s->arch_data;
    u32 ne = ws->n_embd;
    TensorInfo *td = c->node->weights[0];
    TensorInfo *tg = c->node->weights[1];
    TensorInfo *tf = c->node->weights[2];
    if (!td || !tg || !tf) return false;
    u32 rank = (u32)td->dim[0];
    float *cur = ink_src(c, 0);
    float *msg = ink_src(c, 1);

    for (u32 p = 0; p < c->r; p++) {
        const float *cp = cur + ((u64)c->base + p) * ne;
        const float *mp = msg + ((u64)c->base + p) * ne;
        ink_rms(ws->ctrl_gate, cp, NULL, ne, INK_EPS);
        ink_rms(ws->ctrl_gate + ne, mp, NULL, ne, INK_EPS);
        float ss = 0.0f;
        for (u32 j = 0; j < 2 * ne; j++)
            ss += ws->ctrl_gate[j] * ws->ctrl_gate[j];
        float sc = 1.0f / sqrtf(ss / (float)(2 * ne) + INK_EPS);
        for (u32 j = 0; j < 2 * ne; j++) ws->ctrl_gate[j] *= sc;

        ink_mm(ws->ctrl_vec, td, ws->ctrl_gate, 1, rank, 2 * ne, 0, c->s->pthreads);
        ink_mm(ws->gain_buf, tg, ws->ctrl_vec, 1, ne, rank, 0, c->s->pthreads);
        ink_mm(ws->forget_buf, tf, ws->ctrl_vec, 1, ne, rank, 0, c->s->pthreads);

        float *dp = c->dst + (u64)p * ne;
        for (u32 j = 0; j < ne; j++) {
            float g = tanhf(ws->gain_buf[j]);
            float f = tanhf(ws->forget_buf[j]);
            dp[j] = cp[j] - f * cp[j] + g * mp[j];
        }
    }
    return true;
}

bool ink_op_moe(OpCtx *c) {
    Ink2 *ws = (Ink2 *)c->s->arch_data;
    u32 ne = ws->n_embd;
    u32 n_exp = c->node->params[0];
    u32 used  = c->node->params[1];
    u32 nff   = c->node->params[2];
    if (!n_exp || !used || used > n_exp || !nff || n_exp > 512) return false;

    TensorInfo *tgi = c->node->weights[0];
    TensorInfo *tgu = c->node->weights[1];
    TensorInfo *tdn = c->node->weights[2];
    TensorInfo *teb = c->node->weights[3];
    TensorInfo *tgs = c->node->weights2[0];
    TensorInfo *tds = c->node->weights2[1];

    float *bias = ws->_exp_probs_tmp;
    float *gs = ws->_gate_scale_tmp;
    float *ds = ws->_down_scale_tmp;
    if (teb) tensor_get_f32_batch(teb, 0, teb->n_element, bias);
    else memset(bias, 0, (size_t)n_exp * sizeof(float));
    if (tgs) tensor_get_f32_batch(tgs, 0, tgs->n_element, gs);
    else for (u32 i = 0; i < n_exp; i++) gs[i] = 1.0f;
    if (tds) tensor_get_f32_batch(tds, 0, tds->n_element, ds);
    else for (u32 i = 0; i < n_exp; i++) ds[i] = 1.0f;

    float *cur = ink_src(c, 0);
    float *router = ws->router;
    float *gateup = ws->moe_gateup;
    float *hidden = ws->moe_h;
    float *eout = ws->proj;

    ink_mm(router, tgi, cur, c->r, n_exp, ne, 0, c->s->pthreads);

    for (u32 p = 0; p < c->r; p++) {
        float probs[512], sel[512];
        const float *rp = router + ((u64)c->base + p) * n_exp;
        for (u32 e = 0; e < n_exp; e++) {
            probs[e] = ink_sigmoid(rp[e]);
            sel[e] = probs[e] + bias[e];
        }
        int chosen[512];
        for (u32 k = 0; k < used; k++) {
            int best = -1;
            float bestv = -INFINITY;
            for (u32 e = 0; e < n_exp; e++) {
                bool taken = false;
                for (u32 q = 0; q < k; q++)
                    if (chosen[q] == (int)e) { taken = true; break; }
                if (!taken && sel[e] > bestv) { bestv = sel[e]; best = (int)e; }
            }
            chosen[k] = best;
        }
        float wsum = 1e-20f;
        for (u32 k = 0; k < used; k++) wsum += probs[chosen[k]];
        float wscale = ws->exp_scale / wsum;

        const float *in = cur + ((u64)c->base + p) * ne;
        float *acc = c->dst + (u64)p * ne;
        memset(acc, 0, (size_t)ne * sizeof(float));

        for (u32 k = 0; k < used; k++) {
            u32 e = (u32)chosen[k];
            ink_mm(gateup, tgu, in, 1, 2 * nff, ne,
                   (u64)e * 2 * nff * ne, c->s->pthreads);
            float eg = gs[e];
            for (u32 i = 0; i < nff; i++) {
                float g = gateup[i] * eg;
                float u = gateup[nff + i] * eg;
                float a = ws->situ_beta * tanhf(g / ws->situ_beta) *
                          ink_sigmoid(g);
                if (ws->situ_lin > 0.0f)
                    u = ws->situ_lin * tanhf(u / ws->situ_lin);
                hidden[i] = a * u;
            }
            ink_mm(eout, tdn, hidden, 1, ne, nff,
                   (u64)e * ne * nff, c->s->pthreads);
            float w = probs[e] * wscale * ds[e];
            for (u32 j = 0; j < ne; j++) acc[j] += w * eout[j];
        }
    }
    return true;
}

bool ink_op_sigmoid_mul(OpCtx *c) {
    float *a = ink_src(c, 0);
    float *g = ink_src(c, 1);
    u64 n = (u64)c->r * c->od;
    for (u64 i = 0; i < n; i++) c->dst[i] = a[i] * ink_sigmoid(g[i]);
    return true;
}

static bool ink_init(Session *s) {
    if (!s || !s->en || !s->en->model || !s->en->weights) return false;
    Model *m = s->en->model;
    Weights *w = s->en->weights;
    const char *pfx = m->arch_name[0] ? m->arch_name : "inkling2";

    /* Reasoning markers for the generic chat front-ends: Inkling opens
     * the thinking block with its content_thinking token and switches
     * to the answer with content_text, like the Qwen think markers. */
    Vocab *voc = s->en->vocab;
    if (voc && voc->think_start_id == (i32)VOCAB_ID_NONE)
        voc->think_start_id = vocab_lookup(voc, "<|content_thinking|>");
    if (voc && voc->think_end_id == (i32)VOCAB_ID_NONE)
        voc->think_end_id = vocab_lookup(voc, "<|content_text|>");

    s->tokens = scalloc((u64)s->ctx_size, sizeof(u32));
    s->logits = scalloc((u64)s->cfg.n_vocab, sizeof(float));

    Ink2 *ws = scalloc(1, sizeof(Ink2));
    ws->m = m;
    ws->w = w;
    ws->ctx = s->ctx_size;
    ws->n_phys = w->n_layer;
    ws->n_embd = s->cfg.n_embd;
    ws->n_head = s->cfg.n_head;
    ws->n_kv = s->cfg.n_kv_head;
    ws->head_dim = s->cfg.kv_head_dim ? s->cfg.kv_head_dim : s->cfg.head_dim;
    ws->kv_dim = ws->n_kv * ws->head_dim;
    ws->q_dim = ws->n_head * ws->head_dim;
    ws->n_vocab = s->cfg.n_vocab;

    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    TensorInfo *out = w->tensors[TENSOR_OUTPUT];
    if (!te || !out || te->ndim < 2 || out->ndim < 2) {
        slog(ERROR, "inkling2: missing token embedding / output tensor");
        return false;
    }
    ws->n_vocab_pad = (u32)(te->dim[0] == (i64)ws->n_embd ? te->dim[1]
                                                         : te->dim[0]);

    i32 v;
    ws->rms_eps    = 1e-6f;
    ws->qk_clip    = 22.627416f;
    ws->rel_clip   = 8.0f;
    ws->situ_beta  = 4.0f;
    ws->situ_lin   = 25.0f;
    ws->exp_scale  = 1.0f;
    ws->log_alpha  = 0.1f;
    ws->log_floor  = 8192;
    ws->softcap    = 0.0f;
    ws->swa        = 0;
    ws->rel_extent = 1024;
    ws->n_rel      = 16;
    ws->n_conv     = 4;
    ws->block_size = 6;

    ink_meta_f32(m, pfx, "attention.layer_norm_rms_epsilon", &ws->rms_eps);
    ink_meta_f32(m, pfx, "attention.qk_clip",                 &ws->qk_clip);
    ink_meta_f32(m, pfx, "attention.relative_clip",           &ws->rel_clip);
    ink_meta_f32(m, pfx, "activation.situ_beta",              &ws->situ_beta);
    ink_meta_f32(m, pfx, "activation.situ_linear_beta",       &ws->situ_lin);
    ink_meta_f32(m, pfx, "expert_weights_scale",              &ws->exp_scale);
    ink_meta_f32(m, pfx, "attention.log_scale_alpha",         &ws->log_alpha);
    ink_meta_f32(m, pfx, "final_logit_softcapping",           &ws->softcap);

    if (ink_meta_i32(m, pfx, "shortconv.l_cache", &v)) ws->n_conv = (u32)v;
    if (ink_meta_i32(m, pfx, "attention.relative_length", &v)) ws->n_rel = (u32)v;
    if (ink_meta_i32(m, pfx, "attention.relative_extent", &v)) ws->rel_extent = (u32)v;
    if (ink_meta_i32(m, pfx, "attention.sliding_window", &v)) ws->swa = (u32)v;
    if (ink_meta_i32(m, pfx, "attention.log_scale_floor", &v)) ws->log_floor = (u32)v;
    if (ink_meta_i32(m, pfx, "attn_res.block_size", &v)) ws->block_size = (u32)v;
    if (ink_meta_i32(m, pfx, "expert_count", &v)) ws->n_exp = (u32)v;
    if (ink_meta_i32(m, pfx, "expert_used_count", &v)) ws->n_exp_used = (u32)v;
    if (ink_meta_i32(m, pfx, "expert_feed_forward_length", &v)) ws->n_ff_exp = (u32)v;

    ws->core_start = 0;
    ws->core_end   = 0;
    ws->passes     = 1;
    ws->gate_rank  = 0;
    if (ink_meta_i32(m, pfx, "loop.start", &v)) ws->core_start = (u32)v;
    if (ink_meta_i32(m, pfx, "loop.end", &v)) ws->core_end = (u32)v;
    if (ink_meta_i32(m, pfx, "loop.count", &v)) ws->passes = (u32)v;
    if (ink_meta_i32(m, pfx, "loop.gate_rank", &v)) ws->gate_rank = (u32)v;
    if (ink_meta_i32(m, pfx, "loop.varying", &v)) ws->varying = v != 0;

    if (ws->passes < 1) ws->passes = 1;
    if (ws->core_start == 0 || ws->core_end <= ws->core_start ||
        ws->core_end > ws->n_phys) {
        ws->core_start = ws->core_end = 0;
        ws->passes = 1;
    }
    if (ws->passes > 1 && (ws->gate_rank == 0 || ws->core_end == 0)) {
        slog(ERROR, "inkling2: looped core is missing gates or bounds");
        return false;
    }

    ws->n_slots = ws->n_phys;
    if (ws->passes > 1)
        ws->n_slots = ws->n_phys +
                      (ws->passes - 1) * (ws->core_end - ws->core_start);
    if (s->cfg.n_layer > ws->n_slots) ws->n_slots = s->cfg.n_layer;

    ws->tok_norm = ink_load_f32(ink_find(m, "token_embd_norm.weight"));
    ws->out_norm = ink_load_f32(ink_find(m, "output_norm.weight"));
    ws->out_res_q = ink_load_f32(ink_find(m, "output_res_query.weight"));
    if (!ws->tok_norm || !ws->out_norm || !ws->out_res_q) {
        slog(ERROR, "inkling2: missing normalization / output residual tensors");
        return false;
    }

    /* per-layer weight metadata */
    ws->layers = scalloc(ws->n_phys, sizeof(InkLayer));
    for (u32 i = 0; i < ws->n_phys; i++) {
        InkLayer *L = &ws->layers[i];

        L->wq     = ink_find(m, "blk.%u.attn_q.weight", i);
        L->wk     = ink_find(m, "blk.%u.attn_k.weight", i);
        L->wv     = ink_find(m, "blk.%u.attn_v.weight", i);
        L->wo     = ink_find(m, "blk.%u.attn_output.weight", i);
        L->wgate  = ink_find(m, "blk.%u.attn_gate.weight", i);
        L->wrel   = ink_find(m, "blk.%u.attn_rel.weight", i);
        L->gate_up_exps = ink_find(m, "blk.%u.ffn_gate_up_exps.weight", i);
        L->down_exps    = ink_find(m, "blk.%u.ffn_down_exps.weight", i);
        if (!L->wq || !L->wk || !L->wv || !L->wo || !L->wgate || !L->wrel ||
            !L->gate_up_exps || !L->down_exps) {
            slog(ERROR, "inkling2: layer %u is missing core tensors", i);
            return false;
        }

        if (ws->n_exp == 0 && L->gate_up_exps->ndim >= 3)
            ws->n_exp = (u32)L->gate_up_exps->dim[2];
        if (ws->n_ff_exp == 0 && L->gate_up_exps->ndim >= 2)
            ws->n_ff_exp = (u32)(L->gate_up_exps->dim[1] / 2);

#define INK_TI(field, name) do { \
            L->ti_##field = ink_find(m, "blk.%u." name ".weight", i); \
            L->field = ink_load_f32(L->ti_##field); \
        } while (0)
        INK_TI(gate_inp,      "ffn_gate_inp");
        INK_TI(exp_probs_b,   "exp_probs_b.bias");
        INK_TI(gate_scale,    "ffn_gate_up_exps.scale");
        INK_TI(down_scale,    "ffn_down_exps.scale");
        INK_TI(q_clip,        "attn_q_clip");
        INK_TI(rel_clip,      "attn_rel_clip");
        INK_TI(rel_bias,      "attn_rel_bias");
        INK_TI(sink_proj,     "attn_sink_proj");
        INK_TI(k_conv,        "attn_k_conv");
        INK_TI(v_conv,        "attn_v_conv");
        INK_TI(attn_post_conv,"attn_post_conv");
        INK_TI(ffn_post_conv, "ffn_post_conv");
        INK_TI(k_conv_proj,   "attn_k_conv_proj");
        INK_TI(v_conv_proj,   "attn_v_conv_proj");
        INK_TI(norm_attn,     "attn_norm");
        INK_TI(norm_q,        "attn_q_inp_norm");
        INK_TI(norm_k,        "attn_k_inp_norm");
        INK_TI(norm_v,        "attn_v_inp_norm");
        INK_TI(norm_ffn,      "ffn_norm");
#undef INK_TI
        /* The INK_TI macro appends ".weight"; fix the two non-weight names. */
        L->ti_exp_probs_b = ink_find(m, "blk.%u.exp_probs_b.bias", i);
        L->ti_gate_scale  = ink_find(m, "blk.%u.ffn_gate_up_exps.scale", i);
        L->ti_down_scale  = ink_find(m, "blk.%u.ffn_down_exps.scale", i);
        L->exp_probs_b = ink_load_f32(L->ti_exp_probs_b);
        L->gate_scale  = ink_load_f32(L->ti_gate_scale);
        L->down_scale  = ink_load_f32(L->ti_down_scale);

        TensorInfo *rq = ink_find(m, "blk.%u.attn_res_query.weight", i);
        if (rq) {
            /* 2-D metadata has dim[0]/dim[1] swapped by tensor_load. */
            L->n_res_q = rq->ndim >= 2 ? (u32)rq->dim[0] : 1;
            if (L->n_res_q < 1) L->n_res_q = 1;
            L->ti_attn_res_q = rq;
            L->attn_res_q = ink_load_f32(rq);
        }
        L->ti_ffn_res_q = ink_find(m, "blk.%u.ffn_res_query.weight", i);
        L->ffn_res_q = ink_load_f32(L->ti_ffn_res_q);

        if (L->rel_bias && ws->n_rel)
            L->extent = (u32)(ink_find(m, "blk.%u.attn_rel_bias.weight", i)->n_element /
                              ws->n_rel);
        else
            L->extent = ws->rel_extent;

        i32 swa = 0;
        {
            char key[160];
            snprintf(key, sizeof(key), "%s.attention.sliding_window_pattern", pfx);
            if (!model_get_i32_at(m, key, i, &swa)) swa = 0;
        }
        L->is_swa = swa != 0;

        if (!L->norm_ffn || !L->gate_inp || !L->k_conv || !L->v_conv ||
            !L->attn_post_conv || !L->ffn_post_conv || !L->q_clip ||
            !L->rel_clip || !L->rel_bias || !L->sink_proj ||
            !L->ffn_res_q) {
            slog(ERROR, "inkling2: layer %u is missing auxiliary tensors", i);
            return false;
        }
        if (L->is_swa && !L->norm_attn) {
            slog(ERROR, "inkling2: SWA layer %u has no attn_norm", i);
            return false;
        }
        if (!L->is_swa && (!L->norm_q || !L->norm_k || !L->norm_v ||
                           !L->k_conv_proj || !L->v_conv_proj)) {
            slog(ERROR, "inkling2: full-attention layer %u has no input norms", i);
            return false;
        }

        /* recurrent-depth controllers */
        if (i >= ws->core_start && i < ws->core_end && ws->gate_rank) {
            L->ti_msg_query = ink_find(m, "blk.%u.loop_msg_query.weight", i);
            L->msg_query = ink_load_f32(L->ti_msg_query);
            static const char *cn[4] = { "q", "k", "v", "ffn" };
            for (int c = 0; c < 4; c++) {
                L->ti_ctrl_down[c] = ink_find(
                    m, "blk.%u.loop_%s_ctrl_down.weight", i, cn[c]);
                L->ti_ctrl_gain[c] = ink_find(
                    m, "blk.%u.loop_%s_ctrl_gain.weight", i, cn[c]);
                L->ti_ctrl_forget[c] = ink_find(
                    m, "blk.%u.loop_%s_ctrl_forget.weight", i, cn[c]);
                L->ctrl_down[c] = ink_load_f32(L->ti_ctrl_down[c]);
                L->ctrl_gain[c] = ink_load_f32(L->ti_ctrl_gain[c]);
                L->ctrl_forget[c] = ink_load_f32(L->ti_ctrl_forget[c]);
                if (!L->ctrl_down[c] || !L->ctrl_gain[c] || !L->ctrl_forget[c]) {
                    slog(ERROR, "inkling2: layer %u has incomplete loop controls", i);
                    return false;
                }
            }
        }
    }

    if (!ws->n_exp || !ws->n_exp_used || !ws->n_ff_exp) {
        slog(ERROR, "inkling2: invalid expert configuration");
        return false;
    }

    ws->conv_channels = 2 * ws->kv_dim + 2 * ws->n_embd;
    ws->kv_slot   = (size_t)ws->ctx * ws->kv_dim;
    ws->conv_slot = (size_t)(ws->n_conv - 1) * ws->conv_channels;
    ws->kv = scalloc((u64)ws->n_slots * 2 * ws->kv_slot, sizeof(float));
    ws->conv = scalloc((u64)ws->n_slots * ws->conv_slot, sizeof(float));

    ws->cap = s->n_ubatch;
    u32 cap = ws->cap;
    u32 ne = ws->n_embd;
    u32 qd = ws->q_dim, kd = ws->kv_dim, rdim = ws->n_head * ws->n_rel;

    ws->x        = scalloc((u64)cap * ne, sizeof(float));
    ws->inpSA    = scalloc((u64)cap * ne, sizeof(float));
    ws->prelude  = scalloc((u64)cap * ne, sizeof(float));
    for (int j = 0; j < 3; j++)
        ws->attn_in[j] = scalloc((u64)cap * ne, sizeof(float));
    ws->q = scalloc((u64)cap * qd, sizeof(float));
    ws->k = scalloc((u64)cap * kd, sizeof(float));
    ws->v = scalloc((u64)cap * kd, sizeof(float));
    ws->r = scalloc((u64)cap * rdim, sizeof(float));
    ws->dyn_k = scalloc((u64)cap * ws->n_conv * ws->n_kv, sizeof(float));
    ws->dyn_v = scalloc((u64)cap * ws->n_conv * ws->n_kv, sizeof(float));
    ws->gate = scalloc((u64)cap * (qd > ne ? qd : ne), sizeof(float));
    ws->proj = scalloc((u64)cap * (ne + ws->n_head), sizeof(float));
    ws->ffn_inp = scalloc((u64)cap * ne, sizeof(float));
    ws->ffn_mix = scalloc((u64)cap * (ne > qd ? ne : qd), sizeof(float));
    ws->moe_gateup = scalloc((u64)cap * 2 * ws->n_ff_exp, sizeof(float));
    ws->moe_h = scalloc((u64)cap * ws->n_ff_exp, sizeof(float));
    ws->moe_down = scalloc((u64)cap * ne, sizeof(float));
    ws->router = scalloc((u64)cap * ws->n_exp, sizeof(float));
    ws->msg = scalloc((u64)4 * cap * ne, sizeof(float));
    for (int j = 0; j < 4; j++)
        ws->mix_out[j] = scalloc((u64)cap * ne, sizeof(float));
    ws->norm_states = scalloc((u64)(INK_MAX_BLOCKS + 1) * ne, sizeof(float));
    ws->ctrl_gate = scalloc((u64)2 * ne, sizeof(float));
    ws->ctrl_vec = scalloc(ws->gate_rank ? ws->gate_rank : 1, sizeof(float));
    ws->gain_buf = scalloc(ne, sizeof(float));
    ws->forget_buf = scalloc(ne, sizeof(float));
    ws->conv_tmp = scalloc(ws->conv_channels, sizeof(float));
    u32 scr = ws->ctx > INK_MAX_BLOCKS ? ws->ctx : INK_MAX_BLOCKS;
    ws->attn_scores = scalloc(scr, sizeof(float));
    ws->blocks_store = scalloc((u64)INK_MAX_BLOCKS * cap * ne, sizeof(float));
    ws->bank_store = scalloc((u64)INK_MAX_BLOCKS * cap * ne, sizeof(float));

    u32 clip_n = ws->n_head * (ws->head_dim > ws->n_rel ? ws->head_dim : ws->n_rel);
    ws->clip_tmp = scalloc(clip_n, sizeof(float));
    ws->rel_bias_tmp = scalloc((u64)ws->rel_extent * ws->n_rel, sizeof(float));
    ws->conv_w_tmp = scalloc((u64)ws->conv_channels * ws->n_conv, sizeof(float));
    ws->query_tmp = scalloc((u64)4 * ne, sizeof(float));
    ws->_exp_probs_tmp = scalloc(ws->n_exp, sizeof(float));
    ws->_gate_scale_tmp = scalloc(ws->n_exp, sizeof(float));
    ws->_down_scale_tmp = scalloc(ws->n_exp, sizeof(float));

    s->arch_data = ws;
    slog(INFO, "Inkling2 init: n_phys=%u slots=%u n_embd=%u heads=%u/%u "
         "head_dim=%u experts=%u used=%u ff_exp=%u loop=[%u,%u)x%u",
         ws->n_phys, ws->n_slots, ws->n_embd, ws->n_head, ws->n_kv,
         ws->head_dim, ws->n_exp, ws->n_exp_used, ws->n_ff_exp,
         ws->core_start, ws->core_end, ws->passes);
    return true;
}

static void ink_free_layer(InkLayer *L) {
    if (!L) return;
    sfree(L->gate_inp);
    sfree(L->exp_probs_b);
    sfree(L->gate_scale);
    sfree(L->down_scale);
    sfree(L->q_clip);
    sfree(L->rel_clip);
    sfree(L->rel_bias);
    sfree(L->sink_proj);
    sfree(L->k_conv);
    sfree(L->v_conv);
    sfree(L->attn_post_conv);
    sfree(L->ffn_post_conv);
    sfree(L->k_conv_proj);
    sfree(L->v_conv_proj);
    sfree(L->norm_attn);
    sfree(L->norm_q);
    sfree(L->norm_k);
    sfree(L->norm_v);
    sfree(L->norm_ffn);
    sfree(L->attn_res_q);
    sfree(L->ffn_res_q);
    sfree(L->msg_query);
    for (int c = 0; c < 4; c++) {
        sfree(L->ctrl_down[c]);
        sfree(L->ctrl_gain[c]);
        sfree(L->ctrl_forget[c]);
    }
}

static void ink_free(Session *s) {
    sfree(s->tokens);
    sfree(s->logits);
    s->tokens = NULL;
    s->logits = NULL;

    Ink2 *ws = (Ink2 *)s->arch_data;
    if (!ws) return;
    for (u32 i = 0; i < ws->n_phys; i++) ink_free_layer(&ws->layers[i]);
    sfree(ws->layers);
    sfree(ws->tok_norm);
    sfree(ws->out_norm);
    sfree(ws->out_res_q);
    sfree(ws->kv);
    sfree(ws->conv);
    sfree(ws->x);
    sfree(ws->inpSA);
    sfree(ws->prelude);
    for (int j = 0; j < 3; j++) sfree(ws->attn_in[j]);
    sfree(ws->q);
    sfree(ws->k);
    sfree(ws->v);
    sfree(ws->r);
    sfree(ws->dyn_k);
    sfree(ws->dyn_v);
    sfree(ws->gate);
    sfree(ws->proj);
    sfree(ws->ffn_inp);
    sfree(ws->ffn_mix);
    sfree(ws->moe_gateup);
    sfree(ws->moe_h);
    sfree(ws->moe_down);
    sfree(ws->router);
    sfree(ws->msg);
    for (int j = 0; j < 4; j++) sfree(ws->mix_out[j]);
    sfree(ws->norm_states);
    sfree(ws->ctrl_gate);
    sfree(ws->ctrl_vec);
    sfree(ws->gain_buf);
    sfree(ws->forget_buf);
    sfree(ws->conv_tmp);
    sfree(ws->attn_scores);
    sfree(ws->blocks_store);
    sfree(ws->bank_store);
    sfree(ws->clip_tmp);
    sfree(ws->rel_bias_tmp);
    sfree(ws->conv_w_tmp);
    sfree(ws->query_tmp);
    sfree(ws->_exp_probs_tmp);
    sfree(ws->_gate_scale_tmp);
    sfree(ws->_down_scale_tmp);
    sfree(ws);
    s->arch_data = NULL;
}

static void ink_reset(Session *s) {
    s->n_tokens = 0;
    Ink2 *ws = (Ink2 *)s->arch_data;
    if (!ws) return;
    if (ws->kv) memset(ws->kv, 0,
                       (size_t)ws->n_slots * 2 * ws->kv_slot * sizeof(float));
    if (ws->conv) memset(ws->conv, 0,
                         (size_t)ws->n_slots * ws->conv_slot * sizeof(float));
}

static GraphNode *ink_concat_states(Graph *g, GraphNode **list, u32 n,
                                    u32 ne, u32 *width) {
    if (n == 0 || !list[0]) return GRAPH_NODE_NONE;
    GraphNode *acc = list[0];
    u32 w = ne;
    for (u32 i = 1; i < n; i++) {
        acc = graph_concat(g, acc, list[i], w, ne);
        if (acc == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        w += ne;
    }
    *width = w;
    return acc;
}

static GraphNode *ink_build_layer(Ink2 *ws, Session *s, Graph *g,
                                  u32 phys, u32 slot, u32 ip,
                                  GraphNode *cur, GraphNode **blocks,
                                  GraphNode **blocks_gpu, GraphNode **blocks_cpu,
                                  u32 *n_blocks, GraphNode **messages,
                                  u32 kv_state, u32 conv_state,
                                  BackendType layer_backend) {
    const InkLayer *L = &ws->layers[phys];
    u32 ne = ws->n_embd, nh = ws->n_head, nkv = ws->n_kv;
    u32 hd = ws->head_dim, kv_dim = ws->kv_dim;
    u32 nrel = ws->n_rel, nff = ws->n_ff_exp;

    GraphNode *inpSA = cur;
    GraphNode *attn_in[3] = { cur, cur, cur };

    if (L->ti_attn_res_q) {
        GraphNode *list[INK_MAX_BLOCKS + 1];
        for (u32 i = 0; i < *n_blocks; i++) list[i] = blocks[i];
        list[*n_blocks] = cur;
        u32 width = 0;
        GraphNode *states = ink_concat_states(g, list, *n_blocks + 1,
                                               ne, &width);
        if (states == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        for (u32 j = 0; j < L->n_res_q; j++) {
            attn_in[j] = graph_mix(g, states, L->ti_attn_res_q,
                                   *n_blocks + 1, j);
            if (attn_in[j] == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        }
        if (L->n_res_q == 1) attn_in[1] = attn_in[2] = attn_in[0];
    }

    if (messages) {
        for (int j = 0; j < 3; j++) {
            attn_in[j] = graph_ctrl(g, attn_in[j], messages[j],
                                    L->ti_ctrl_down[j], L->ti_ctrl_gain[j],
                                    L->ti_ctrl_forget[j]);
            if (attn_in[j] == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        }
    }

    if (L->is_swa) {
        if (messages) {
            for (int j = 0; j < 3; j++) {
                attn_in[j] = graph_rms_norm(g, attn_in[j], L->ti_norm_attn);
                if (attn_in[j] == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
            }
        } else {
            attn_in[0] = graph_rms_norm(g, attn_in[0], L->ti_norm_attn);
            if (attn_in[0] == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
            attn_in[1] = attn_in[2] = attn_in[0];
        }
    } else {
        const TensorInfo *nw[3] = { L->ti_norm_q, L->ti_norm_k, L->ti_norm_v };
        for (int j = 0; j < 3; j++) {
            attn_in[j] = graph_rms_norm(g, attn_in[j], (TensorInfo *)nw[j]);
            if (attn_in[j] == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        }
    }

    GraphNode *q = graph_mul_mat(g, attn_in[0], L->wq, false);
    GraphNode *k = graph_mul_mat(g, attn_in[1], L->wk, false);
    GraphNode *v = graph_mul_mat(g, attn_in[2], L->wv, false);
    GraphNode *r = graph_mul_mat(g, attn_in[0], L->wrel, false);
    if (q == GRAPH_NODE_NONE || k == GRAPH_NODE_NONE ||
        v == GRAPH_NODE_NONE || r == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *dyn_k = NULL, *dyn_v = NULL;
    if (!L->is_swa) {
        dyn_k = graph_mul_mat(g, attn_in[1], L->ti_k_conv_proj, false);
        dyn_v = graph_mul_mat(g, attn_in[2], L->ti_v_conv_proj, false);
        if (dyn_k == GRAPH_NODE_NONE || dyn_v == GRAPH_NODE_NONE)
            return GRAPH_NODE_NONE;
    }

    k = graph_short_conv(g, k, dyn_k, L->ti_k_conv, conv_state,
                         ws->n_conv, kv_dim, nkv, 0);
    v = graph_short_conv(g, v, dyn_v, L->ti_v_conv, conv_state,
                         ws->n_conv, kv_dim, nkv, kv_dim);
    if (k == GRAPH_NODE_NONE || v == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    q = graph_l2_norm(g, q, L->ti_q_clip, ws->qk_clip, hd, nh);
    k = graph_l2_norm(g, k, NULL, ws->qk_clip, hd, 1);
    v = graph_rms_norm_vec_nw(g, v, hd, ws->rms_eps);
    r = graph_l2_norm(g, r, L->ti_rel_clip, ws->rel_clip, nrel, nh);
    if (q == GRAPH_NODE_NONE || k == GRAPH_NODE_NONE ||
        v == GRAPH_NODE_NONE || r == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *sink = graph_mul_mat(g, attn_in[0], L->ti_sink_proj, false);
    if (sink == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *attn = graph_rel_attn(g, q, k, v, r, sink, L->ti_rel_bias,
                                     kv_state, L->is_swa ? ws->swa : 0,
                                     L->extent, nrel, !L->is_swa,
                                     ws->log_alpha, ws->log_floor);
    if (attn == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *gate = graph_mul_mat(g, attn_in[0], L->wgate, false);
    if (gate == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    attn = graph_sigmoid_mul(g, attn, gate);
    if (attn == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *o = graph_mul_mat(g, attn, L->wo, false);
    if (o == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *attn_conv = graph_short_conv(g, o, NULL, L->ti_attn_post_conv,
                                            conv_state, ws->n_conv, ne, 1,
                                            2 * kv_dim);
    if (attn_conv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    if (ws->block_size && ip % ws->block_size == 0) {
        if (*n_blocks >= INK_MAX_BLOCKS) return GRAPH_NODE_NONE;
        GraphNode *cpu = inpSA;
#if defined(GPU_BUILD)
        if (layer_backend == BACKEND_CUDA &&
            s->n_gpu_layers < (int)s->cfg.n_layer)
            cpu = graph_copy_to_cpu(g, inpSA);
        if (cpu == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
#endif
        blocks_gpu[*n_blocks] = inpSA;
        blocks_cpu[*n_blocks] = cpu;
        blocks[*n_blocks] = (layer_backend == BACKEND_CPU) ? cpu : inpSA;
        (*n_blocks)++;
        cur = attn_conv;
    } else {
        cur = graph_binary(g, OP_ADD, inpSA, attn_conv);
        if (cur == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    }

    GraphNode *ffn_inp = cur;

    GraphNode *list[INK_MAX_BLOCKS + 1];
    for (u32 i = 0; i < *n_blocks; i++) list[i] = blocks[i];
    list[*n_blocks] = cur;
    u32 width = 0;
    GraphNode *states = ink_concat_states(g, list, *n_blocks + 1,
                                           ne, &width);
    if (states == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    GraphNode *ffn_mix = graph_mix(g, states, L->ti_ffn_res_q,
                                   *n_blocks + 1, 0);
    if (ffn_mix == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    if (messages) {
        ffn_mix = graph_ctrl(g, ffn_mix, messages[3], L->ti_ctrl_down[3],
                             L->ti_ctrl_gain[3], L->ti_ctrl_forget[3]);
        if (ffn_mix == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    }
    ffn_mix = graph_rms_norm(g, ffn_mix, L->ti_norm_ffn);
    if (ffn_mix == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *moe = graph_moe(g, ffn_mix, L->ti_gate_inp, L->gate_up_exps,
                               L->down_exps, L->ti_exp_probs_b,
                               L->ti_gate_scale, L->ti_down_scale,
                               ws->n_exp, ws->n_exp_used, nff);
    if (moe == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *ffn_conv = graph_short_conv(g, moe, NULL, L->ti_ffn_post_conv,
                                           conv_state, ws->n_conv, ne, 1,
                                           2 * kv_dim + ne);
    if (ffn_conv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    cur = graph_binary(g, OP_ADD, ffn_inp, ffn_conv);
    if (cur == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    return graph_layer_boundary(g, cur, s, g->cur_layer);
}

static Graph *ink_graph_build(Session *s, u32 n_tokens) {
    if (!s || !s->en || !s->en->weights || !s->arch_data ||
        n_tokens == 0 || n_tokens > s->ctx_size) return NULL;

    Ink2 *ws = (Ink2 *)s->arch_data;
    Model *m = s->en->model;
    Weights *w = s->en->weights;
    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    TensorInfo *out = w->tensors[TENSOR_OUTPUT];
    TensorInfo *tok_norm = ink_find(m, "token_embd_norm.weight");
    TensorInfo *out_norm = ink_find(m, "output_norm.weight");
    TensorInfo *out_res_q = ink_find(m, "output_res_query.weight");
    if (!te || !out || !tok_norm || !out_norm || !out_res_q) return NULL;

    Graph *g = graph_new();
    if (!g) return NULL;

    GraphNode *in = graph_input(g, n_tokens);
    if (in == GRAPH_NODE_NONE) goto fail;
    graph_set_layer(g, 0);
    GraphNode *cur = graph_embed(g, in, te, n_tokens);
    if (cur == GRAPH_NODE_NONE) goto fail;
    cur = graph_rms_norm(g, cur, tok_norm);
    if (cur == GRAPH_NODE_NONE) goto fail;

    u32 *kv_h = smalloc((u64)ws->n_slots * sizeof(u32));
    u32 *conv_h = smalloc((u64)ws->n_slots * sizeof(u32));
    for (u32 slot = 0; slot < ws->n_slots; slot++) {
        kv_h[slot] = graph_state(g, ws->kv + (u64)slot * 2 * ws->kv_slot,
                                 (size_t)2 * ws->kv_slot * sizeof(float),
                                 BACKEND_CPU);
        conv_h[slot] = graph_state(g, ws->conv + (u64)slot * ws->conv_slot,
                                   (size_t)ws->conv_slot * sizeof(float),
                                   BACKEND_CPU);
        if (kv_h[slot] == GRAPH_STATE_NONE || conv_h[slot] == GRAPH_STATE_NONE)
            goto fail_state;
    }

    GraphNode *blocks_gpu[INK_MAX_BLOCKS];
    GraphNode *blocks_cpu[INK_MAX_BLOCKS];
    GraphNode *bank_gpu[INK_MAX_BLOCKS];
    GraphNode *bank_cpu[INK_MAX_BLOCKS];
    GraphNode **blocks = blocks_cpu;
    GraphNode **bank = bank_cpu;
    u32 n_blocks = 0, n_bank = 0, visit = 0;
    u32 start = ws->core_start, end = ws->core_end;
    u32 prelude_blocks = 0;

    for (u32 il = 0; il < start; il++) {
        BackendType b = graph_layer_backend(s, visit);
        blocks = (b == BACKEND_CUDA) ? blocks_gpu : blocks_cpu;
        graph_set_layer(g, visit++);
        cur = ink_build_layer(ws, s, g, il, il, il, cur, blocks,
                              blocks_gpu, blocks_cpu, &n_blocks,
                              NULL, kv_h[il], conv_h[il], b);
        if (cur == GRAPH_NODE_NONE) goto fail_state;
    }
    GraphNode *prelude = cur;
    GraphNode *prelude_cpu = prelude;
#if defined(GPU_BUILD)
    if (s->n_gpu_layers < (int)s->cfg.n_layer &&
        graph_layer_backend(s, visit - 1) == BACKEND_CUDA)
        prelude_cpu = graph_copy_to_cpu(g, prelude);
    if (prelude_cpu == GRAPH_NODE_NONE) goto fail_state;
#endif
    prelude_blocks = n_blocks;

    for (u32 pass = 0; pass < ws->passes; pass++) {
        if (pass > 0) {
            BackendType pb = graph_layer_backend(s, visit);
            cur = (pb == BACKEND_CUDA) ? prelude : prelude_cpu;
            n_blocks = prelude_blocks;
        }
        for (u32 ip = start; ip < end; ip++) {
            u32 slot = pass == 0 ? ip
                     : ws->n_phys + (pass - 1) * (end - start) + (ip - start);
            BackendType b = graph_layer_backend(s, visit);
            blocks = (b == BACKEND_CUDA) ? blocks_gpu : blocks_cpu;
            bank = (b == BACKEND_CUDA) ? bank_gpu : bank_cpu;
            GraphNode *msgs[4] = { NULL, NULL, NULL, NULL };
            if (pass > 0) {
                GraphNode *list[INK_MAX_BLOCKS + 1];
                for (u32 i = 0; i < n_bank; i++) list[i] = bank[i];
                u32 width = 0;
                GraphNode *bank_states = ink_concat_states(
                        g, list, n_bank, ws->n_embd, &width);
                if (bank_states == GRAPH_NODE_NONE) goto fail_state;
                for (u32 c = 0; c < 4; c++) {
                    msgs[c] = graph_mix(g, bank_states,
                                        ws->layers[ip].ti_msg_query,
                                        n_bank, c);
                    if (msgs[c] == GRAPH_NODE_NONE) goto fail_state;
                }
            }
            graph_set_layer(g, visit++);
            cur = ink_build_layer(ws, s, g, ip, slot, ip, cur, blocks,
                                  blocks_gpu, blocks_cpu, &n_blocks,
                                  pass > 0 ? msgs : NULL,
                                  kv_h[slot], conv_h[slot], b);
            if (cur == GRAPH_NODE_NONE) goto fail_state;
        }

        if (pass + 1 < ws->passes) {
            BackendType cb = graph_layer_backend(s, visit);
            n_bank = 0;
            for (u32 b = prelude_blocks + 1; b < n_blocks; b++) {
                bank_gpu[n_bank] = blocks_gpu[b];
                bank_cpu[n_bank] = blocks_cpu[b];
                n_bank++;
            }
            bank_gpu[n_bank] = cur;
            bank_cpu[n_bank] = (cb == BACKEND_CUDA &&
                                s->n_gpu_layers < (int)s->cfg.n_layer)
                             ? graph_copy_to_cpu(g, cur) : cur;
            if (bank_cpu[n_bank] == GRAPH_NODE_NONE) goto fail_state;
            n_bank++;
        }
    }

    for (u32 il = end; il < ws->n_phys; il++) {
        BackendType b = graph_layer_backend(s, visit);
        blocks = (b == BACKEND_CUDA) ? blocks_gpu : blocks_cpu;
        graph_set_layer(g, visit++);
        cur = ink_build_layer(ws, s, g, il, il, il, cur, blocks,
                              blocks_gpu, blocks_cpu, &n_blocks,
                              NULL, kv_h[il], conv_h[il], b);
        if (cur == GRAPH_NODE_NONE) goto fail_state;
    }

    BackendType fb = graph_layer_backend(s, ws->n_slots);
    GraphNode **final_blocks = (fb == BACKEND_CUDA) ? blocks_gpu : blocks_cpu;
    GraphNode *list[INK_MAX_BLOCKS + 1];
    for (u32 i = 0; i < n_blocks; i++) list[i] = final_blocks[i];
    list[n_blocks] = cur;
    u32 width = 0;
    GraphNode *states = ink_concat_states(g, list, n_blocks + 1,
                                           ws->n_embd, &width);
    if (states == GRAPH_NODE_NONE) goto fail_state;
    GraphNode *mix = graph_mix(g, states, out_res_q, n_blocks + 1, 0);
    if (mix == GRAPH_NODE_NONE) goto fail_state;

    graph_set_layer(g, ws->n_slots);
    GraphNode *fn = graph_rms_norm(g, mix, out_norm);
    if (fn == GRAPH_NODE_NONE) goto fail_state;
    if (graph_mul_mat(g, fn, out, false) == GRAPH_NODE_NONE) goto fail_state;

    sfree(kv_h);
    sfree(conv_h);
    return g;

fail_state:
    sfree(kv_h);
    sfree(conv_h);
fail:
    graph_free(g);
    return NULL;
}

static int ink_decode(const u8 *raw, int raw_len, char *out, int max_len) {
    int w = 0;
    for (int b = 0; b < raw_len && w < max_len; b++) {
        unsigned char c = raw[b];
        if (c >= 0x21 && c <= 0x7E) {
            out[w++] = (char)c;
        } else if (c >= 0xC2 && c <= 0xC5 && b + 1 < raw_len) {
            unsigned char nc = raw[b + 1];
            int byte = -1;
            if (nc >= 0x80 && nc <= 0xBF) {
                if      (c == 0xC2) byte = (int)nc;
                else if (c == 0xC3) byte = (int)nc + 0x40;
                else if (c == 0xC4) {
                    if      (nc <= 0xA0) byte = nc - 0x80;
                    else if (nc == 0xA1) byte = 0x7F;
                    else                 byte = nc - 0x22;
                } else if (c == 0xC5) {
                    if      (nc == 0x80) byte = 0x9E;
                    else if (nc == 0x81) byte = 0x9F;
                    else if (nc == 0x82) byte = 0xA0;
                    else if (nc == 0x83) byte = 0xAD;
                }
            }
            if (byte >= 0 && byte <= 255) {
                out[w++] = (char)(unsigned char)byte;
                b++;
            } else {
                out[w++] = (char)c;
            }
        } else {
            out[w++] = (char)c;
        }
    }
    if (w < max_len) out[w] = '\0';
    return w;
}

const ArchOps inkling2_ops = {
    .init        = ink_init,
    .free        = ink_free,
    .reset       = ink_reset,
    .decode            = ink_decode,
    .graph_build       = ink_graph_build,
    .chat_prompt       = inkling_chat_prompt,
    .chat_continuation = inkling_chat_continuation,
    .chat_conversation = inkling_conversation,
};
