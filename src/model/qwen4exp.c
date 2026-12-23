#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include "model.h"
#include "../core.h"
#include "../graph.h"
#include "../mm.h"
#include "../slog.h"
#include "../tokenizer.h"
#include "../tool.h"

typedef struct {
    float *x;               /* [n_embd] hidden state                        */
    float *xb;              /* [n_embd] residual / scratch                  */
    float *xb2;             /* [n_embd] second scratch                      */
    float *q;               /* [n_head * head_dim] query buffer             */
    float *k;               /* [n_kv_head * head_dim] key buffer            */
    float *v;               /* [n_kv_head * head_dim] value buffer          */
    float *qkv_fused;       /* [max_fused] fused QKV buffer                 */
    float *scores;          /* [ctx_size] attention scores (per head)       */
    float *hb;              /* [ffn_hidden] FFN hidden buffer               */
    float *hb2;             /* [ffn_hidden] FFN hidden buffer 2             */
    u32    ffn_hidden;
    float  rope_theta;      /* RoPE frequency base                          */

    /* SSM (Gated DeltaNet) per-layer state. */
    float **ssm_state;      /* [n_layer][n_v * head_v * head_v]             */
    float **conv_state;     /* [n_layer][(conv_kernel-1) * fused]           */

    /* SSM geometry, from the GGUF metadata (same decomposition as the
     * reference loader in llama.cpp src/models/qwen35.cpp):
     *   head_k = ssm.state_size          n_k = ssm.group_count
     *   n_v    = ssm.time_step_rank      head_v = ssm.inner_size / n_v
     *   key_dim = head_k * n_k     val_dim = head_v * n_v
     *   fused   = 2 * key_dim + val_dim   (== conv1d channels)
     * n_k and n_v differ on wider models (16 vs 32 on Qwen3.5-9B), where
     * Q/K heads are reused across value heads (GVA). */
    u32    ssm_head_k;      /* q/k head dim      (ssm.state_size)           */
    u32    ssm_head_v;      /* value head dim    (inner_size / n_v)         */
    u32    ssm_n_k;         /* q/k head count    (ssm.group_count)          */
    u32    ssm_n_v;         /* value head count  (ssm.time_step_rank)       */
    u32    ssm_key_dim;     /* head_k * n_k                                 */
    u32    ssm_val_dim;     /* head_v * n_v      (== ssm.inner_size)        */
    u32    ssm_fused;       /* 2*key_dim + val_dim (fused QKV / conv width) */
    u32    conv_kernel;     /* conv1d kernel size (ssm.conv_kernel)         */
    u32    ssm_gate_dim;    /* SSM output gate width (val_dim)              */
    u32    ssm_proj_dim;    /* ssm_fused + ssm_gate_dim                     */

    /* Hyper-connection residual streams. */
    u32    hc_count;        /* hyper_connection.count                       */
    u32    hc_low_rank;     /* hyper_connection.low_rank                    */
    u32    hc_dim;          /* hc_count * n_embd                            */
    float *hc_res;          /* [hc_dim] wide residual streams               */
    float *hc_normed;       /* [hc_dim] grouped-RMSNorm residual            */
    float *hc_low;          /* [hc_low_rank] down projection                */
    float *hc_mix;          /* [hc_dim] up projection / read weights        */
    float *hc_inject;       /* [hc_count] write-back gates                  */

    /* Sparse MoE / shared expert. */
    u32    n_expert;            /* expert_count                             */
    u32    n_expert_used;       /* expert_used_count                        */
    u32    expert_ffn_hidden;   /* expert_feed_forward_length               */
    u32    shared_ffn_hidden;   /* expert_shared_feed_forward_length        */
    float *router_logits;       /* [n_expert]                               */
    float *router_probs;        /* [n_expert]                               */
    u32   *expert_ids;          /* [n_expert_used]                          */
    float *expert_weights;      /* [n_expert_used]                          */

    /* Per-layer n-gram embedding (PLE). */
    u32    n_ple_layers;
    u32   *ple_layers;          /* [n_ple_layers] layer ids                 */
    u32    ple_ngram_size;      /* ngram_size                               */
    u32    ple_heads_per_ngram; /* heads_per_ngram                          */
    u32    ple_n_heads;         /* (ngram_size - 1) * heads_per_ngram       */
    u32    ple_head_dim;        /* embedding_length_per_layer_input         */
    u32    ple_embd;            /* ple_n_heads * ple_head_dim               */
    u32    ple_conv_kernel;     /* ple.conv_kernel                          */
    u32    ple_dilation;        /* ngram_size                               */
    u32    ple_conv_state_len;  /* (conv_kernel - 1) * dilation             */
    i32    ple_eos_id;          /* ple.eos_token_id                         */
    i32    ple_image_token_id;  /* ple.image_token_id                       */
    u64   *ple_head_offsets;    /* [ple_n_heads]                            */
    u64   *ple_head_vocab_sizes;/* [ple_n_heads]                            */
    u64   *ple_layer_multipliers; /* [ple_ngram_size]                       */
    u32   *ple_ngram_ctx;       /* [ple_ngram_size - 1] token context       */
    float **ple_conv_state;     /* [n_ple_layers] causal conv state         */
    float *ple_e;               /* [ple_embd]                               */
    float *ple_k;               /* [hc_dim]                                 */
    float *ple_v;               /* [n_embd]                                 */
    float *ple_gate;            /* [hc_dim]                                 */

    /* QSA indexer / sparse attention. */
    u32    index_n_head;        /* attention.indexer.head_count             */
    u32    index_head_dim;      /* attention.indexer.key_length             */
    u32    index_top_k;         /* attention.indexer.top_k                  */
    u32    full_attention_interval; /* full_attention_interval              */
    u32    n_qsa_layers;
    u32    n_recurrent_layers;
    u8    *is_recurrent;        /* [n_layer] attention.recurrent_layers     */
    u32   *compress_ratio;      /* [n_layer] attention.compress_ratios      */
    float **index_k_cache;      /* [n_qsa_layers][ctx][index_head_dim]      */
    float **index_pool_cache;   /* [n_qsa_layers][n_blocks][index_head_dim] */
    float *index_scores;        /* [ctx / ratio]                            */
    u32   *index_topk;          /* [index_top_k / ratio]                    */
    float *index_q;             /* [index_n_head * index_head_dim]          */
    float *index_k;             /* [index_head_dim]                         */

    /* Attention scratch. */
    float *q_raw;               /* [2 * q_dim] fused Q + gate               */

    /* RoPE / M-RoPE. */
    u32    rope_sections[4];    /* rope.dimension_sections                  */
    u32    n_rope_sections;
    float  rms_eps;

    /* NextN / MTP. */
    u32    n_trunk_layer;       /* block_count - nextn_predict_layers       */
    u32    n_nextn_layers;      /* nextn_predict_layers                     */
    u32    nextn_layer;         /* first MTP layer id                       */
    float *nextn_in;            /* [2 * n_embd] hidden + token embedding    */
    float *nextn_hidden;        /* [n_embd]                                 */
} Qwen4ExpWorkspace;


static bool qwen4exp_init(Session *s) {
    ArchConfig *c = &s->cfg;
    Model      *m = s->en->model;
    i32         v_i32;
    float       f32;

    u32 q_head_dim  = c->head_dim;
    u32 kv_head_dim = c->kv_head_dim ? c->kv_head_dim : c->head_dim;
    u32 q_dim       = c->n_head * q_head_dim;
    u32 kv_dim      = c->n_kv_head * kv_head_dim;
    u32 n_embd      = c->n_embd;

    if (n_embd == 0 || c->n_head == 0 || q_dim == 0 || kv_dim == 0)
        slog(ERROR, "Qwen4Exp init: invalid attention geometry");

    s->tokens = scalloc((u64)s->ctx_size, sizeof(u32));
    s->logits = scalloc((u64)c->n_vocab, sizeof(float));

    Qwen4ExpWorkspace *ws = scalloc(1, sizeof(Qwen4ExpWorkspace));

    ws->x          = scalloc((u64)n_embd, sizeof(float));
    ws->xb         = scalloc((u64)n_embd, sizeof(float));
    ws->xb2        = scalloc((u64)n_embd, sizeof(float));
    ws->q          = scalloc((u64)q_dim, sizeof(float));
    ws->q_raw      = scalloc((u64)2 * q_dim, sizeof(float));
    ws->k          = scalloc((u64)kv_dim, sizeof(float));
    ws->v          = scalloc((u64)kv_dim, sizeof(float));
    ws->scores     = scalloc((u64)s->ctx_size, sizeof(float));

    ws->rope_theta = DEFAULT_ROPE_THETA;
    (void)model_get_arch_f32(m, "rope.freq_base", &ws->rope_theta);
    ws->rms_eps = DEFAULT_EPS;
    if (model_get_arch_f32(m, "attention.layer_norm_rms_epsilon", &f32))
        ws->rms_eps = f32;
    for (u32 i = 0; i < 4; i++) {
        if (!model_get_arch_i32_at(m, "rope.dimension_sections", i, &v_i32)) break;
        ws->rope_sections[i] = (u32)v_i32;
        ws->n_rope_sections++;
    }

    /* ---- Hyper-connection ---- */
    ws->hc_count    = model_get_arch_u32(m, "hyper_connection.count", 4);
    ws->hc_low_rank = model_get_arch_u32(m, "hyper_connection.low_rank", 256);
    ws->hc_dim      = ws->hc_count * n_embd;
    if (ws->hc_count == 0 || ws->hc_dim == 0 || ws->hc_low_rank == 0)
        slog(ERROR, "Qwen4Exp init: invalid hyper-connection geometry");

    /* ---- MoE / shared expert ---- */
    ws->n_expert = model_get_arch_u32(m, "expert_count", 0);
    ws->n_expert_used = model_get_arch_u32(m, "expert_used_count", 0);
    ws->expert_ffn_hidden = model_get_arch_u32(m, "expert_feed_forward_length", 0);
    ws->shared_ffn_hidden = model_get_arch_u32(m, "expert_shared_feed_forward_length", 0);
    if (ws->n_expert == 0 || ws->n_expert_used == 0 ||
        ws->n_expert_used > ws->n_expert || ws->expert_ffn_hidden == 0)
        slog(ERROR, "Qwen4Exp init: invalid MoE metadata");
    if (ws->shared_ffn_hidden == 0)
        ws->shared_ffn_hidden = ws->expert_ffn_hidden;
    ws->ffn_hidden = ws->expert_ffn_hidden > ws->shared_ffn_hidden
                   ? ws->expert_ffn_hidden : ws->shared_ffn_hidden;

    /* ---- NextN / MTP ---- */
    ws->n_nextn_layers = model_get_arch_u32(m, "nextn_predict_layers", 0);
    if (ws->n_nextn_layers > c->n_layer) ws->n_nextn_layers = c->n_layer;
    ws->n_trunk_layer = c->n_layer - ws->n_nextn_layers;
    ws->nextn_layer = ws->n_trunk_layer;

    /* ---- SSM (Gated DeltaNet) geometry ---- */
    ws->ssm_head_k   = model_get_arch_u32(m, "ssm.state_size", 128);
    ws->ssm_n_k      = model_get_arch_u32(m, "ssm.group_count", 16);
    ws->conv_kernel  = model_get_arch_u32(m, "ssm.conv_kernel", 4);
    if (!model_get_arch_i32(m, "ssm.time_step_rank", &v_i32)) v_i32 = 0;
    i32 n_v_i = v_i32;
    if (!model_get_arch_i32(m, "ssm.inner_size", &v_i32)) v_i32 = 0;
    i32 inner_i = v_i32;

    TensorInfo *t_ba = model_find_tensor(m, "blk.0.ssm_beta_alpha.weight");
    TensorInfo *t_so = model_find_tensor(m, "blk.0.ssm_out.weight");
    if (n_v_i <= 0) {
        u32 w = tensor_other_dim(t_ba, n_embd);
        ws->ssm_n_v = w >= 2 ? w / 2 : ws->ssm_n_k;
    } else {
        ws->ssm_n_v = (u32)n_v_i;
    }
    u32 val_dim = inner_i > 0 ? (u32)inner_i : tensor_other_dim(t_so, n_embd);
    if (val_dim == 0) val_dim = ws->ssm_n_v * ws->ssm_head_k;
    ws->ssm_head_v  = ws->ssm_n_v ? val_dim / ws->ssm_n_v : ws->ssm_head_k;
    if (ws->ssm_head_v == 0) ws->ssm_head_v = ws->ssm_head_k;
    ws->ssm_key_dim = ws->ssm_head_k * ws->ssm_n_k;
    ws->ssm_val_dim = ws->ssm_head_v * ws->ssm_n_v;
    ws->ssm_fused   = 2 * ws->ssm_key_dim + ws->ssm_val_dim;
    ws->ssm_gate_dim = ws->ssm_val_dim;
    ws->ssm_proj_dim = ws->ssm_fused + ws->ssm_gate_dim;

    TensorInfo *t_proj = model_find_tensor(m, "blk.0.attn_qkv_gate.weight");
    u32 proj_w = tensor_other_dim(t_proj, n_embd);
    if (proj_w > ws->ssm_fused) {
        ws->ssm_proj_dim = proj_w;
        ws->ssm_gate_dim = proj_w - ws->ssm_fused;
    }
    if (ws->ssm_head_k == 0 || ws->ssm_n_k == 0 || ws->ssm_n_v == 0 ||
        ws->ssm_head_v == 0 || ws->ssm_fused == 0 || ws->conv_kernel == 0)
        slog(ERROR, "Qwen4Exp init: invalid SSM geometry");

    /* ---- PLE (per-layer n-gram embedding) ---- */
    ws->ple_layers = scalloc((u64)c->n_layer, sizeof(u32));
    ws->n_ple_layers = 0;
    for (u32 i = 0; i < c->n_layer; i++) {
        if (!model_get_arch_i32_at(m, "ple.layers", i, &v_i32)) break;
        if (v_i32 >= 0 && (u32)v_i32 < c->n_layer)
            ws->ple_layers[ws->n_ple_layers++] = (u32)v_i32;
    }
    ws->ple_ngram_size      = model_get_arch_u32(m, "ple.ngram_size", 3);
    ws->ple_heads_per_ngram = model_get_arch_u32(m, "ple.heads_per_ngram", 8);
    if (ws->ple_ngram_size > 1)
        ws->ple_n_heads = (ws->ple_ngram_size - 1) * ws->ple_heads_per_ngram;
    ws->ple_head_dim = model_get_arch_u32(m, "embedding_length_per_layer_input",
                                   ws->ple_n_heads ? n_embd / ws->ple_n_heads : 128);
    if (ws->ple_head_dim == 0) ws->ple_head_dim = 128;
    ws->ple_embd = ws->ple_n_heads * ws->ple_head_dim;
    ws->ple_conv_kernel = model_get_arch_u32(m, "ple.conv_kernel", 4);
    ws->ple_dilation = ws->ple_ngram_size;
    ws->ple_conv_state_len = (ws->ple_conv_kernel > 0 ? ws->ple_conv_kernel - 1 : 0)
                           * ws->ple_dilation;
    ws->ple_eos_id = -1;
    if (model_get_arch_i32(m, "ple.eos_token_id", &v_i32)) ws->ple_eos_id = v_i32;
    ws->ple_image_token_id = -1;
    if (model_get_arch_i32(m, "ple.image_token_id", &v_i32))
        ws->ple_image_token_id = v_i32;

    /* ---- QSA indexer and sparse attention ---- */
    ws->index_n_head = model_get_arch_u32(m, "attention.indexer.head_count", 4);
    ws->index_head_dim = model_get_arch_u32(m, "attention.indexer.key_length", 128);
    ws->index_top_k = model_get_arch_u32(m, "attention.indexer.top_k", 2048);
    ws->full_attention_interval = model_get_arch_u32(m, "full_attention_interval", 4);

    ws->is_recurrent   = scalloc((u64)c->n_layer, sizeof(u8));
    ws->compress_ratio = scalloc((u64)c->n_layer, sizeof(u32));
    u32 min_ratio = 0;
    for (u32 i = 0; i < c->n_layer; i++) {
        i32 rv = 0, cr = 0;
        bool have_r = model_get_arch_i32_at(m, "attention.recurrent_layers", i, &rv);
        bool rec = have_r ? rv != 0
                          : (i < ws->n_trunk_layer &&
                             (i + 1) % ws->full_attention_interval != 0);
        bool have_c = model_get_arch_i32_at(m, "attention.compress_ratios", i, &cr);
        u32 ratio = have_c && cr > 0 ? (u32)cr : 0;
        if (!have_c) ratio = rec ? 0 : 4;
        if (rec) {
            ws->is_recurrent[i] = 1;
            ws->n_recurrent_layers++;
            if (ratio != 0)
                slog(ERROR, "Qwen4Exp init: recurrent layer %u has compress ratio %u",
                     i, ratio);
        } else {
            if (ratio == 0 || ws->index_top_k == 0 ||
                ws->index_top_k % ratio != 0)
                slog(ERROR, "Qwen4Exp init: invalid QSA ratio %u at layer %u",
                     ratio, i);
            ws->compress_ratio[i] = ratio;
            ws->n_qsa_layers++;
            if (min_ratio == 0 || ratio < min_ratio) min_ratio = ratio;
        }
    }
    if (ws->n_qsa_layers &&
        (ws->index_n_head == 0 || ws->index_head_dim == 0 || min_ratio == 0))
        slog(ERROR, "Qwen4Exp init: invalid QSA indexer geometry");

    /* ---- Buffers ---- */
    u32 max_fused = ws->ssm_proj_dim;
    if ((u64)2 * q_dim > max_fused) max_fused = (u32)((u64)2 * q_dim);
    if ((u64)q_dim + 2 * (u64)kv_dim > max_fused)
        max_fused = (u32)((u64)q_dim + 2 * (u64)kv_dim);
    ws->qkv_fused = scalloc(max_fused ? max_fused : 1, sizeof(float));

    u32 hb_dim = ws->ffn_hidden;
    if (ws->ssm_val_dim > hb_dim) hb_dim = ws->ssm_val_dim;
    if (ws->hc_dim > hb_dim) hb_dim = ws->hc_dim;
    if (ws->ple_embd > hb_dim) hb_dim = ws->ple_embd;
    if (hb_dim == 0) hb_dim = n_embd * 4;
    ws->hb  = scalloc((u64)hb_dim, sizeof(float));
    ws->hb2 = scalloc((u64)hb_dim, sizeof(float));

    ws->hc_res    = scalloc((u64)ws->hc_dim, sizeof(float));
    ws->hc_normed = scalloc((u64)ws->hc_dim, sizeof(float));
    ws->hc_low    = scalloc((u64)ws->hc_low_rank, sizeof(float));
    ws->hc_mix    = scalloc((u64)ws->hc_dim, sizeof(float));
    ws->hc_inject = scalloc((u64)ws->hc_count, sizeof(float));

    ws->router_logits  = scalloc((u64)ws->n_expert, sizeof(float));
    ws->router_probs   = scalloc((u64)ws->n_expert, sizeof(float));
    ws->expert_ids     = scalloc((u64)ws->n_expert_used, sizeof(u32));
    ws->expert_weights = scalloc((u64)ws->n_expert_used, sizeof(float));

    if (ws->n_ple_layers > 0 && ws->ple_n_heads > 0) {
        ws->ple_head_offsets = scalloc((u64)ws->ple_n_heads, sizeof(u64));
        ws->ple_head_vocab_sizes = scalloc((u64)ws->ple_n_heads, sizeof(u64));
        for (u32 i = 0; i < ws->ple_n_heads; i++) {
            if (!model_get_arch_u64_at(m, "ple.head_offsets", i,
                                &ws->ple_head_offsets[i]) ||
                !model_get_arch_u64_at(m, "ple.head_vocab_sizes", i,
                                &ws->ple_head_vocab_sizes[i]))
                slog(ERROR, "Qwen4Exp init: missing PLE head metadata at %u", i);
        }
    }
    if (ws->n_ple_layers > 0 && ws->ple_ngram_size > 0) {
        ws->ple_layer_multipliers =
            scalloc((u64)ws->ple_ngram_size, sizeof(u64));
        for (u32 i = 0; i < ws->ple_ngram_size; i++) {
            if (!model_get_arch_u64_at(m, "ple.layer_multipliers", i,
                                &ws->ple_layer_multipliers[i]))
                slog(ERROR, "Qwen4Exp init: missing PLE multiplier at %u", i);
        }
    }
    if (ws->n_ple_layers > 0) {
        u32 ctx_len = ws->ple_ngram_size > 1 ? ws->ple_ngram_size - 1 : 1;
        ws->ple_ngram_ctx = scalloc((u64)ctx_len, sizeof(u32));
        u32 init_ctx = ws->ple_eos_id >= 0 ? (u32)ws->ple_eos_id : 0;
        for (u32 i = 0; i < ctx_len; i++) ws->ple_ngram_ctx[i] = init_ctx;
        ws->ple_e     = scalloc((u64)ws->ple_embd, sizeof(float));
        ws->ple_k     = scalloc((u64)ws->hc_dim, sizeof(float));
        ws->ple_v     = scalloc((u64)n_embd, sizeof(float));
        ws->ple_gate  = scalloc((u64)ws->hc_dim, sizeof(float));
        ws->ple_conv_state =
            scalloc((u64)ws->n_ple_layers, sizeof(float *));
        for (u32 i = 0; i < ws->n_ple_layers; i++) {
            u32 layer = ws->ple_layers[i];
            BackendType sb = graph_layer_backend(s, layer);
            u64 bytes = (u64)ws->ple_conv_state_len * ws->hc_dim * sizeof(float);
            ws->ple_conv_state[i] = graph_state_alloc(bytes, sb);
            if (!ws->ple_conv_state[i])
                slog(ERROR, "Qwen4Exp init: PLE state allocation failed for layer %u",
                     layer);
        }
    }

    if (ws->n_qsa_layers > 0) {
        ws->index_q = scalloc((u64)ws->index_n_head * ws->index_head_dim,
                              sizeof(float));
        ws->index_k = scalloc((u64)ws->index_head_dim, sizeof(float));
        ws->index_topk = scalloc((u64)ws->index_top_k, sizeof(u32));
        u64 max_blocks = ((u64)s->ctx_size + min_ratio - 1) / min_ratio;
        ws->index_scores = scalloc(max_blocks ? max_blocks : 1, sizeof(float));
        ws->index_k_cache = scalloc((u64)c->n_layer, sizeof(float *));
        ws->index_pool_cache = scalloc((u64)c->n_layer, sizeof(float *));
        for (u32 i = 0; i < c->n_layer; i++) {
            u32 ratio = ws->compress_ratio[i];
            if (!ratio || ws->is_recurrent[i]) continue;
            BackendType sb = graph_layer_backend(s, i);
            u64 k_bytes = (u64)s->ctx_size * ws->index_head_dim * sizeof(float);
            u64 n_blocks = ((u64)s->ctx_size + ratio - 1) / ratio;
            u64 p_bytes = n_blocks * ws->index_head_dim * sizeof(float);
            ws->index_k_cache[i] = graph_state_alloc(k_bytes, sb);
            ws->index_pool_cache[i] = graph_state_alloc(p_bytes, sb);
            if (!ws->index_k_cache[i] || !ws->index_pool_cache[i])
                slog(ERROR, "Qwen4Exp init: indexer state allocation failed at layer %u",
                     i);
        }
    }

    /* ---- Recurrent states ---- */
    ws->ssm_state  = scalloc((u64)c->n_layer, sizeof(float *));
    ws->conv_state = scalloc((u64)c->n_layer, sizeof(float *));
    u64 state_sz = (u64)ws->ssm_n_v * ws->ssm_head_v * ws->ssm_head_v;
    u64 conv_sz  = (u64)(ws->conv_kernel - 1) * ws->ssm_fused;
    for (u32 i = 0; i < c->n_layer; i++) {
        if (!ws->is_recurrent[i]) continue;
        BackendType sb = graph_layer_backend(s, i);
        ws->ssm_state[i] = graph_state_alloc(state_sz * sizeof(float), sb);
        ws->conv_state[i] = graph_state_alloc(conv_sz * sizeof(float), sb);
        if (!ws->ssm_state[i] || !ws->conv_state[i])
            slog(ERROR, "Qwen4Exp init: SSM state allocation failed at layer %u", i);
    }

    if (ws->n_nextn_layers > 0) {
        ws->nextn_in = scalloc((u64)2 * n_embd, sizeof(float));
        ws->nextn_hidden = scalloc((u64)n_embd, sizeof(float));
    }

    slog(INFO, "Qwen4Exp init: n_embd=%u n_head=%u n_kv_head=%u head_dim=%u "
         "kv_head_dim=%u n_layer=%u (trunk=%u nextn=%u) n_vocab=%u ctx_size=%u",
         n_embd, c->n_head, c->n_kv_head, q_head_dim, kv_head_dim,
         c->n_layer, ws->n_trunk_layer, ws->n_nextn_layers,
         c->n_vocab, s->ctx_size);
    slog(INFO, "Qwen4Exp HC: count=%u low_rank=%u dim=%u; MoE: experts=%u used=%u "
         "ff=%u shared_ff=%u",
         ws->hc_count, ws->hc_low_rank, ws->hc_dim,
         ws->n_expert, ws->n_expert_used,
         ws->expert_ffn_hidden, ws->shared_ffn_hidden);
    slog(INFO, "Qwen4Exp SSM: n_k=%u n_v=%u head_k=%u head_v=%u key_dim=%u "
         "val_dim=%u fused=%u gate=%u proj=%u conv_k=%u recurrent_layers=%u",
         ws->ssm_n_k, ws->ssm_n_v, ws->ssm_head_k, ws->ssm_head_v,
         ws->ssm_key_dim, ws->ssm_val_dim, ws->ssm_fused,
         ws->ssm_gate_dim, ws->ssm_proj_dim, ws->conv_kernel,
         ws->n_recurrent_layers);
    slog(INFO, "Qwen4Exp PLE: layers=%u ngram=%u heads=%u head_dim=%u embd=%u "
         "conv_k=%u dilation=%u; QSA: heads=%u dim=%u top_k=%u layers=%u",
         ws->n_ple_layers, ws->ple_ngram_size, ws->ple_n_heads,
         ws->ple_head_dim, ws->ple_embd, ws->ple_conv_kernel,
         ws->ple_dilation, ws->index_n_head, ws->index_head_dim,
         ws->index_top_k, ws->n_qsa_layers);

    s->arch_data = ws;
    return true;
}


static void qwen4exp_reset(Session *s) {
    s->n_tokens = 0;

    Qwen4ExpWorkspace *ws = (Qwen4ExpWorkspace *)s->arch_data;
    if (!ws) return;

    if (ws->ssm_state) {
        u64 state_bytes = (u64)ws->ssm_n_v * ws->ssm_head_v * ws->ssm_head_v
                        * sizeof(float);
        u64 conv_bytes  = (u64)(ws->conv_kernel - 1) * ws->ssm_fused
                        * sizeof(float);
        for (u32 i = 0; i < s->cfg.n_layer; i++) {
            BackendType sb = graph_layer_backend(s, i);
            if (ws->ssm_state[i])
                graph_state_zero(ws->ssm_state[i], state_bytes, sb);
            if (ws->conv_state && ws->conv_state[i])
                graph_state_zero(ws->conv_state[i], conv_bytes, sb);
        }
    }

    if (ws->index_k_cache) {
        for (u32 i = 0; i < s->cfg.n_layer; i++) {
            u32 ratio = ws->compress_ratio ? ws->compress_ratio[i] : 0;
            if (!ratio || !ws->index_k_cache[i]) continue;
            BackendType sb = graph_layer_backend(s, i);
            u64 k_bytes = (u64)s->ctx_size * ws->index_head_dim * sizeof(float);
            u64 n_blocks = ((u64)s->ctx_size + ratio - 1) / ratio;
            u64 p_bytes = n_blocks * ws->index_head_dim * sizeof(float);
            graph_state_zero(ws->index_k_cache[i], k_bytes, sb);
            if (ws->index_pool_cache && ws->index_pool_cache[i])
                graph_state_zero(ws->index_pool_cache[i], p_bytes, sb);
        }
    }

    if (ws->ple_conv_state && ws->ple_layers) {
        u64 bytes = (u64)ws->ple_conv_state_len * ws->hc_dim * sizeof(float);
        for (u32 i = 0; i < ws->n_ple_layers; i++) {
            if (!ws->ple_conv_state[i]) continue;
            BackendType sb = graph_layer_backend(s, ws->ple_layers[i]);
            graph_state_zero(ws->ple_conv_state[i], bytes, sb);
        }
    }

    if (ws->ple_ngram_ctx) {
        u32 ctx_len = ws->ple_ngram_size > 1 ? ws->ple_ngram_size - 1 : 1;
        u32 init_ctx = ws->ple_eos_id >= 0 ? (u32)ws->ple_eos_id : 0;
        for (u32 i = 0; i < ctx_len; i++) ws->ple_ngram_ctx[i] = init_ctx;
    }
}


static void qwen4exp_free(Session *s) {
    sfree(s->tokens);
    sfree(s->logits);
    s->tokens = NULL;
    s->logits = NULL;

    Qwen4ExpWorkspace *ws = (Qwen4ExpWorkspace *)s->arch_data;
    if (!ws) return;

    sfree(ws->x);
    sfree(ws->xb);
    sfree(ws->xb2);
    sfree(ws->q);
    sfree(ws->q_raw);
    sfree(ws->k);
    sfree(ws->v);
    sfree(ws->qkv_fused);
    sfree(ws->scores);
    sfree(ws->hb);
    sfree(ws->hb2);

    sfree(ws->hc_res);
    sfree(ws->hc_normed);
    sfree(ws->hc_low);
    sfree(ws->hc_mix);
    sfree(ws->hc_inject);

    sfree(ws->router_logits);
    sfree(ws->router_probs);
    sfree(ws->expert_ids);
    sfree(ws->expert_weights);

    if (ws->ple_conv_state) {
        if (ws->ple_layers) {
            for (u32 i = 0; i < ws->n_ple_layers; i++) {
                BackendType sb = graph_layer_backend(s, ws->ple_layers[i]);
                graph_state_free(ws->ple_conv_state[i], sb);
            }
        }
        sfree(ws->ple_conv_state);
    }
    sfree(ws->ple_layers);
    sfree(ws->ple_head_offsets);
    sfree(ws->ple_head_vocab_sizes);
    sfree(ws->ple_layer_multipliers);
    sfree(ws->ple_ngram_ctx);
    sfree(ws->ple_e);
    sfree(ws->ple_k);
    sfree(ws->ple_v);
    sfree(ws->ple_gate);

    if (ws->index_k_cache || ws->index_pool_cache) {
        for (u32 i = 0; i < s->cfg.n_layer; i++) {
            BackendType sb = graph_layer_backend(s, i);
            if (ws->index_k_cache)
                graph_state_free(ws->index_k_cache[i], sb);
            if (ws->index_pool_cache)
                graph_state_free(ws->index_pool_cache[i], sb);
        }
        sfree(ws->index_k_cache);
        sfree(ws->index_pool_cache);
    }
    sfree(ws->index_scores);
    sfree(ws->index_topk);
    sfree(ws->index_q);
    sfree(ws->index_k);
    sfree(ws->is_recurrent);
    sfree(ws->compress_ratio);

    if (ws->ssm_state || ws->conv_state) {
        for (u32 i = 0; i < s->cfg.n_layer; i++) {
            BackendType sb = graph_layer_backend(s, i);
            if (ws->ssm_state)
                graph_state_free(ws->ssm_state[i], sb);
            if (ws->conv_state)
                graph_state_free(ws->conv_state[i], sb);
        }
        sfree(ws->ssm_state);
        sfree(ws->conv_state);
    }

    sfree(ws->nextn_in);
    sfree(ws->nextn_hidden);
    sfree(ws);
    s->arch_data = NULL;
}


static int qwen4exp_decode(const u8 *raw, int raw_len, char *out, int max_len) {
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

typedef struct {
    GraphNode *cur;      /* mixed single stream [n_embd] */
    GraphNode *inject;   /* per-stream write-back weights [hc_count] */
} Q4HcMix;

/* True when `t` must be read transposed for out = t @ x. */
static bool q4_mm_trans(TensorInfo *t, u64 out, u64 in) {
    if (!t || t->ndim < 2) return false;
    u64 d0 = (u64)t->dim[0], d1 = (u64)t->dim[1];
    if (d0 == out && d1 == in) return false;   /* stored [out, in] */
    if (d0 == in  && d1 == out) return true;   /* stored [in, out] */
    return d0 == in;
}

static GraphNode *q4_mm(Graph *g, GraphNode *x, TensorInfo *t,
                        u64 out, u64 in) {
    if (!g || !x || !t) return GRAPH_NODE_NONE;
    return graph_mul_mat(g, x, t, q4_mm_trans(t, out, in));
}

static bool q4_ple_layer_index(const Qwen4ExpWorkspace *ws, u32 layer,
                               u32 *out_idx) {
    for (u32 i = 0; i < ws->n_ple_layers; i++) {
        if (ws->ple_layers[i] == layer) {
            if (out_idx) *out_idx = i;
            return true;
        }
    }
    return false;
}

/* Hyper-connection mixer.  `merged` is true for the per-layer
 * hc_*_down_inject tensor ([low_rank | hc_count] output rows); false
 * for the final output_hc_down tensor ([low_rank] output rows). */
static Q4HcMix q4_hc_mix(Graph *g, const ArchConfig *c,
                         Qwen4ExpWorkspace *ws, GraphNode *x,
                         TensorInfo *w_norm, TensorInfo *w_down,
                         TensorInfo *w_up, bool merged) {
    Q4HcMix r = { GRAPH_NODE_NONE, GRAPH_NODE_NONE };
    u32 hc = ws->hc_count, ne = c->n_embd, lr = ws->hc_low_rank;

    if (!g || !x || !w_norm || !w_down || !w_up) return r;

    /* Grouped RMSNorm, one group of n_embd per residual stream. */
    GraphNode *xn = graph_rms_norm_groups(g, x, w_norm, hc, ne);
    if (xn == GRAPH_NODE_NONE) return r;

    GraphNode *lo = GRAPH_NODE_NONE;
    if (merged) {
        /* One matmul gives [hc_low_rank rows | hc_count inject rows]. */
        GraphNode *li = q4_mm(g, xn, w_down, lr + hc, ws->hc_dim);
        if (li == GRAPH_NODE_NONE) return r;
        li = graph_scale(g, li, 1.0f / (float)hc);
        if (li == GRAPH_NODE_NONE) return r;

        lo = graph_narrow(g, li, 0, lr);
        r.inject = graph_narrow(g, li, lr, hc);
        if (lo == GRAPH_NODE_NONE || r.inject == GRAPH_NODE_NONE) {
            r.cur = r.inject = GRAPH_NODE_NONE;
            return r;
        }
    } else {
        lo = q4_mm(g, xn, w_down, lr, ws->hc_dim);
        if (lo == GRAPH_NODE_NONE) return r;
        lo = graph_scale(g, lo, 1.0f / (float)hc);
        if (lo == GRAPH_NODE_NONE) return r;
    }

    lo = graph_silu(g, lo);
    if (lo == GRAPH_NODE_NONE) return r;

    GraphNode *gate = q4_mm(g, lo, w_up, ws->hc_dim, lr);
    if (gate == GRAPH_NODE_NONE) return r;
    gate = graph_sigmoid(g, gate);
    if (gate == GRAPH_NODE_NONE) return r;

    GraphNode *prod = graph_binary(g, OP_MUL, xn, gate);
    if (prod == GRAPH_NODE_NONE) return r;

    /* Mean across the hc streams: axis=1 reduces groups, output n_embd. */
    r.cur = graph_group_reduce(g, prod, hc, ne, /*mode mean*/1, /*axis*/1);
    return r;
}

/* res_hc += block_out (broadcast to every stream) * 2*sigmoid(inject). */
static GraphNode *q4_hc_combine(Graph *g, const ArchConfig *c,
                                Qwen4ExpWorkspace *ws, GraphNode *res_hc,
                                GraphNode *block_out, GraphNode *inject) {
    if (!g || !res_hc || !block_out || !inject) return GRAPH_NODE_NONE;

    GraphNode *w = graph_sigmoid(g, inject);
    if (w == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    w = graph_scale(g, w, 2.0f);
    if (w == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *delta = graph_broadcast_mul(g, w, block_out,
                                            ws->hc_count, c->n_embd);
    if (delta == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    return graph_binary(g, OP_ADD, res_hc, delta);
}

/* ---- Gated DeltaNet / recurrent layer --------------------------- */
static GraphNode *q4_ssm_attention(Session *s, Graph *g,
                                   Qwen4ExpWorkspace *ws, u32 l,
                                   GraphNode *x) {
    const ArchConfig *c = &s->cfg;
    LayerWeights *lw = &s->en->weights->layers[l];

    TensorInfo *t_qkvz = lw->tensors[TENSOR_ATTN_QKV_GATE];
    TensorInfo *t_ba   = lw->tensors[TENSOR_SSM_BETA_ALPHA];
    TensorInfo *t_conv = lw->tensors[TENSOR_SSM_CONV1D];
    TensorInfo *t_a    = lw->tensors[TENSOR_SSM_A];
    TensorInfo *t_dt   = lw->tensors[TENSOR_SSM_DT_BIAS];
    TensorInfo *t_norm = lw->tensors[TENSOR_SSM_NORM];
    TensorInfo *t_out  = lw->tensors[TENSOR_SSM_OUT];

    if (!t_qkvz || !t_ba || !t_conv || !t_a || !t_dt || !t_norm || !t_out ||
        !ws->conv_state[l] || !ws->ssm_state[l]) {
        slog(WARN, "qwen4exp: layer %u missing SSM tensors or state", l);
        return GRAPH_NODE_NONE;
    }
    if (ws->ssm_head_k != ws->ssm_head_v ||
        ws->ssm_gate_dim != ws->ssm_val_dim) {
        slog(WARN, "qwen4exp: layer %u unsupported SSM head/gate geometry", l);
        return GRAPH_NODE_NONE;
    }

    BackendType sb = graph_layer_backend(s, l);
    u32 conv_st = graph_state(g, ws->conv_state[l],
            (size_t)(ws->conv_kernel - 1) * ws->ssm_fused * sizeof(float), sb);
    u32 ssm_st  = graph_state(g, ws->ssm_state[l],
            (size_t)ws->ssm_n_v * ws->ssm_head_v * ws->ssm_head_v * sizeof(float), sb);
    if (conv_st == GRAPH_STATE_NONE || ssm_st == GRAPH_STATE_NONE)
        return GRAPH_NODE_NONE;

    /* [qkv | z] fused projection. */
    GraphNode *qkvz = q4_mm(g, x, t_qkvz, ws->ssm_proj_dim, c->n_embd);
    if (qkvz == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *qkv = graph_narrow(g, qkvz, 0, ws->ssm_fused);
    GraphNode *z   = graph_narrow(g, qkvz, ws->ssm_fused, ws->ssm_gate_dim);
    if (qkv == GRAPH_NODE_NONE || z == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    qkv = graph_ssm_conv(g, qkv, t_conv, conv_st, ws->conv_kernel);
    if (qkv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    qkv = graph_silu(g, qkv);
    if (qkv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* [beta | alpha] fused projection.  graph_ssm_delta applies
     * sigmoid(beta) and softplus/ssm_a internally, so pass them raw. */
    GraphNode *ba = q4_mm(g, x, t_ba, 2 * ws->ssm_n_v, c->n_embd);
    if (ba == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *beta  = graph_narrow(g, ba, 0, ws->ssm_n_v);
    GraphNode *alpha = graph_narrow(g, ba, ws->ssm_n_v, ws->ssm_n_v);
    if (beta == GRAPH_NODE_NONE || alpha == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    GraphSsmDelta dlt = {
        .fused     = qkv,
        .alpha     = alpha,
        .beta      = beta,
        .ssm_a     = t_a,
        .dt_bias   = t_dt,
        .norm      = t_norm,          /* per-value-head RMS norm */
        .state     = ssm_st,
        .n_v_heads = ws->ssm_n_v,
        .n_k_heads = ws->ssm_n_k,
        .head_dim  = ws->ssm_head_v,
    };
    GraphNode *d = graph_ssm_delta(g, &dlt);
    if (d == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* Qwen4-Exp uses a sigmoid output gate, after the gated norm. */
    z = graph_sigmoid(g, z);
    if (z == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    d = graph_binary(g, OP_MUL, d, z);
    if (d == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    return q4_mm(g, d, t_out, c->n_embd, ws->ssm_val_dim);
}

/* ---- Dense full-attention layer --------------------------------- */
static GraphNode *q4_dense_attention(Session *s, Graph *g,
                                     Qwen4ExpWorkspace *ws, u32 l,
                                     GraphNode *x) {
    const ArchConfig *c = &s->cfg;
    LayerWeights *lw = &s->en->weights->layers[l];

    TensorInfo *t_q   = lw->tensors[TENSOR_ATTN_Q];
    TensorInfo *t_k   = lw->tensors[TENSOR_ATTN_K];
    TensorInfo *t_v   = lw->tensors[TENSOR_ATTN_V];
    TensorInfo *t_o   = lw->tensors[TENSOR_ATTN_OUT];
    TensorInfo *t_qn  = lw->tensors[TENSOR_ATTN_Q_NORM];
    TensorInfo *t_kn  = lw->tensors[TENSOR_ATTN_K_NORM];

    if (!t_q || !t_k || !t_v || !t_o || !t_qn || !t_kn) {
        slog(WARN, "qwen4exp: layer %u missing attention tensors", l);
        return GRAPH_NODE_NONE;
    }

    u32 hd  = c->head_dim;
    u32 khd = c->kv_head_dim ? c->kv_head_dim : c->head_dim;
    u32 ne  = c->n_embd;
    u32 q_dim  = c->n_head * hd;
    u32 kv_dim = c->n_kv_head * khd;

    /* ---- QSA indexer --------------------------------------------- */
    TensorInfo *t_iq  = lw->tensors[TENSOR_INDEXER_Q_PROJ];
    TensorInfo *t_ik  = lw->tensors[TENSOR_INDEXER_K_PROJ];
    TensorInfo *t_iqn = lw->tensors[TENSOR_INDEXER_Q_NORM];
    TensorInfo *t_ikn = lw->tensors[TENSOR_INDEXER_K_NORM];
    bool use_qsa = ws->compress_ratio[l] > 0 && t_iq && t_ik && t_iqn &&
                   t_ikn && ws->index_k_cache && ws->index_pool_cache &&
                   ws->index_k_cache[l] && ws->index_pool_cache[l] &&
                   ws->index_n_head && ws->index_head_dim &&
                   c->rope_dim <= ws->index_head_dim;
    if (ws->compress_ratio[l] > 0 && !use_qsa)
        slog(WARN, "qwen4exp: QSA layer %u missing tensors/state; using dense attention", l);

    /* Q projection emits [Q | gate] interleaved per head. */
    GraphNode *fq = q4_mm(g, x, t_q, 2 * q_dim, ne);
    if (fq == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *q = graph_rms_norm_heads(g, fq, t_qn,
                                        c->n_head, hd, 2 * hd, hd);
    if (q == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *k = q4_mm(g, x, t_k, kv_dim, ne);
    if (k == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    k = graph_rms_norm_heads(g, k, t_kn,
                             c->n_kv_head, khd, khd, khd);
    if (k == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *v = q4_mm(g, x, t_v, kv_dim, ne);
    if (v == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    q = graph_rope(g, q, ws->rope_theta, c->n_head, hd, c->rope_dim);
    k = graph_rope(g, k, ws->rope_theta, c->n_kv_head, khd, c->rope_dim);
    if (q == GRAPH_NODE_NONE || k == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    GraphNode *attn;
    if (use_qsa) {
        u32 ih   = ws->index_n_head;
        u32 idim = ws->index_head_dim;
        u32 ratio = ws->compress_ratio[l];

        GraphNode *idx_q = q4_mm(g, x, t_iq, ih * idim, ne);
        if (idx_q == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        idx_q = graph_rms_norm_heads(g, idx_q, t_iqn,
                                     ih, idim, idim, idim);
        if (idx_q == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
        idx_q = graph_rope(g, idx_q, ws->rope_theta, ih, idim, c->rope_dim);
        if (idx_q == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

        GraphNode *idx_k_raw = q4_mm(g, x, t_ik, idim, ne);
        if (idx_k_raw == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

        BackendType sb = graph_layer_backend(s, l);
        u64 n_blocks = ((u64)s->ctx_size + ratio - 1) / ratio;
        u32 k_st = graph_state(g, ws->index_k_cache[l],
                (size_t)s->ctx_size * idim * sizeof(float), sb);
        u32 p_st = graph_state(g, ws->index_pool_cache[l],
                (size_t)n_blocks * idim * sizeof(float), sb);
        if (k_st == GRAPH_STATE_NONE || p_st == GRAPH_STATE_NONE)
            return GRAPH_NODE_NONE;

        attn = graph_qsa_attn(g, q, k, v, idx_q, idx_k_raw, t_ikn,
                              l, ratio, ws->index_top_k, ih, idim,
                              k_st, p_st, ws->rope_theta, c->rope_dim);
    } else {
        attn = graph_attn(g, q, k, v, l, 0);
    }
    if (attn == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* Multiply attention output by sigmoid(gate half of fused Q). */
    attn = graph_sigmoid_gate(g, attn, fq, c->n_head, hd);
    if (attn == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    return q4_mm(g, attn, t_o, ne, q_dim);
}

/* ---- Dense SwiGLU FFN ------------------------------------------- */
static GraphNode *q4_dense_ffn(Session *s, Graph *g,
                               Qwen4ExpWorkspace *ws, u32 l,
                               GraphNode *x) {
    LayerWeights *lw = &s->en->weights->layers[l];
    TensorInfo *t_g = lw->tensors[TENSOR_FFN_GATE];
    TensorInfo *t_u = lw->tensors[TENSOR_FFN_UP];
    TensorInfo *t_d = lw->tensors[TENSOR_FFN_DOWN];
    if (!t_g || !t_u || !t_d) return GRAPH_NODE_NONE;

    u32 ne = s->cfg.n_embd;
    u32 ff = ws->ffn_hidden;

    GraphNode *gate = q4_mm(g, x, t_g, ff, ne);
    GraphNode *up   = q4_mm(g, x, t_u, ff, ne);
    if (gate == GRAPH_NODE_NONE || up == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    gate = graph_silu(g, gate);
    if (gate == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *h = graph_binary(g, OP_MUL, gate, up);
    if (h == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    return q4_mm(g, h, t_d, ne, ff);
}

/* ---- Dense FFN or routed MoE + shared expert -------------------- */
static GraphNode *q4_ffn(Session *s, Graph *g, Qwen4ExpWorkspace *ws,
                         u32 l, GraphNode *x) {
    LayerWeights *lw = &s->en->weights->layers[l];
    TensorInfo *t_gi = lw->tensors[TENSOR_FFN_GATE_INP];
    if (!t_gi)
        return q4_dense_ffn(s, g, ws, l, x);

    TensorInfo *t_ge = lw->tensors[TENSOR_FFN_GATE_EXPS];
    TensorInfo *t_ue = lw->tensors[TENSOR_FFN_UP_EXPS];
    TensorInfo *t_de = lw->tensors[TENSOR_FFN_DOWN_EXPS];
    if (!t_ge || !t_ue || !t_de ||
        ws->n_expert == 0 || ws->n_expert_used == 0 ||
        ws->expert_ffn_hidden == 0) {
        slog(WARN, "qwen4exp: layer %u incomplete routed MoE tensors", l);
        return GRAPH_NODE_NONE;
    }

    GraphNode *routed = graph_moe_swiglu(
        g, x, t_gi, t_ge, t_ue, t_de,
        ws->n_expert, ws->n_expert_used, ws->expert_ffn_hidden);
    if (routed == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    TensorInfo *t_gs  = lw->tensors[TENSOR_FFN_GATE_SHEXP];
    TensorInfo *t_us  = lw->tensors[TENSOR_FFN_UP_SHEXP];
    TensorInfo *t_ds  = lw->tensors[TENSOR_FFN_DOWN_SHEXP];
    TensorInfo *t_gis = lw->tensors[TENSOR_FFN_GATE_INP_SHEXP];
    if (!t_gs && !t_us && !t_ds && !t_gis)
        return routed;
    if (!t_gs || !t_us || !t_ds || !t_gis || ws->shared_ffn_hidden == 0) {
        slog(WARN, "qwen4exp: layer %u incomplete shared expert tensors", l);
        return GRAPH_NODE_NONE;
    }

    u32 ne = s->cfg.n_embd;
    u32 sf = ws->shared_ffn_hidden;

    GraphNode *sg = q4_mm(g, x, t_gs, sf, ne);
    GraphNode *su = q4_mm(g, x, t_us, sf, ne);
    if (sg == GRAPH_NODE_NONE || su == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    sg = graph_silu(g, sg);
    if (sg == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *h = graph_binary(g, OP_MUL, sg, su);
    if (h == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *shared = q4_mm(g, h, t_ds, ne, sf);
    if (shared == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* Shared expert output * sigmoid(ffn_gate_inp_shexp @ x). */
    GraphNode *sgate = q4_mm(g, x, t_gis, 1, ne);
    if (sgate == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    sgate = graph_sigmoid(g, sgate);
    if (sgate == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    shared = graph_broadcast_mul(g, sgate, shared, 1, ne);
    if (shared == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    return graph_binary(g, OP_ADD, routed, shared);
}

/* ---- PLE globals / n-gram ids ----------------------------------- */
/* Host-side n-gram hash: for each token i and n-gram size n = 2..N,
 *   mixed = ctx[0]*mult[0] ^ ... ^ ctx[n-1]*mult[n-1]
 *   row[h] = mixed % vocab[h] + offset[h], h = (n-2)*heads_per_ngram+g.
 * History comes from s->tokens (graph_execute copies the chunk there
 * before running the graph); missing history / EOS resets the context. */
static bool qwen4exp_fill_ple_ids(Session *s, u32 *dst, u32 pos, u32 n,
                                  u32 stride) {
    Qwen4ExpWorkspace *ws = (Qwen4ExpWorkspace *)s->arch_data;
    if (!ws || !dst || !s->tokens || !ws->ple_ngram_size ||
        !ws->ple_n_heads || stride < ws->ple_n_heads)
        return false;

    u32 ngram = ws->ple_ngram_size;
    u32 per   = ws->ple_heads_per_ngram;
    u32 nh    = ws->ple_n_heads;
    if (ngram < 2 || ngram > 64 || per == 0 || nh == 0 ||
        per * (ngram - 1) != nh || !ws->ple_layer_multipliers ||
        !ws->ple_head_offsets || !ws->ple_head_vocab_sizes) {
        slog(WARN, "qwen4exp: invalid PLE hash metadata");
        return false;
    }

    u32 eos = ws->ple_eos_id >= 0 ? (u32)ws->ple_eos_id : 0;
    u32 ctx[64];

    for (u32 i = 0; i < n; i++) {
        u32 abs = pos + i;
        ctx[0] = s->tokens[abs];

        bool cut = false;
        for (u32 s_idx = 1; s_idx < ngram; s_idx++) {
            if (!cut && abs >= s_idx) {
                u32 t = s->tokens[abs - s_idx];
                if (t == eos) cut = true;
                ctx[s_idx] = cut ? eos : t;
            } else {
                cut = true;
                ctx[s_idx] = eos;
            }
        }

        u32 *out = dst + (u64)i * stride;
        for (u32 gn = 2; gn <= ngram; gn++) {
            u64 mixed = (u64)ctx[0] * ws->ple_layer_multipliers[0];
            for (u32 j = 1; j < gn; j++)
                mixed ^= (u64)ctx[j] * ws->ple_layer_multipliers[j];

            u32 base = (gn - 2) * per;
            for (u32 g = 0; g < per; g++) {
                u32 h = base + g;
                u64 vocab = ws->ple_head_vocab_sizes[h];
                if (vocab == 0) return false;
                u64 row = mixed % vocab + ws->ple_head_offsets[h];
                if (row > UINT32_MAX) return false;
                out[h] = (u32)row;
            }
        }
    }
    return true;
}

static GraphNode *q4_ple_ids_input(Graph *g, u32 n_tokens, u32 n_heads) {
    return graph_ple_ids(g, n_tokens, n_heads);
}

/* Dilated depthwise causal conv for PLE:
 *   out[c,t] = silu(sum_k w[k,c] * x[c, t - (k-1)*dilation]).
 * State: ws->ple_conv_state[ple_idx], length
 *   (ws->ple_conv_kernel - 1) * ws->ple_dilation * ws->hc_dim floats. */
static GraphNode *q4_ple_conv(Graph *g, Session *s, Qwen4ExpWorkspace *ws,
                              u32 l, u32 ple_idx, GraphNode *x) {
    if (!g || !s || !ws || !x || ple_idx >= ws->n_ple_layers)
        return GRAPH_NODE_NONE;
    LayerWeights *lw = &s->en->weights->layers[l];
    TensorInfo *t_conv = lw->tensors[TENSOR_PLE_CONV1D];
    if (!t_conv || !ws->ple_conv_state || !ws->ple_conv_state[ple_idx] ||
        ws->ple_conv_kernel == 0 || ws->ple_dilation == 0) {
        slog(WARN, "qwen4exp: layer %u missing PLE conv tensors/state", l);
        return GRAPH_NODE_NONE;
    }

    BackendType sb = graph_layer_backend(s, l);
    size_t bytes = (size_t)ws->ple_conv_state_len * ws->hc_dim * sizeof(float);
    u32 st = graph_state(g, ws->ple_conv_state[ple_idx], bytes, sb);
    if (st == GRAPH_STATE_NONE) return GRAPH_NODE_NONE;

    GraphNode *conv = graph_ssm_conv_ple(g, x, t_conv, st,
                                         ws->ple_conv_kernel, ws->ple_dilation);
    if (conv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    return graph_silu(g, conv);
}

static GraphNode *q4_ple(Session *s, Graph *g, Qwen4ExpWorkspace *ws,
                         u32 l, u32 ple_idx, GraphNode *res_hc,
                         GraphNode *ple_ids) {
    const ArchConfig *c = &s->cfg;
    LayerWeights *lw = &s->en->weights->layers[l];
    TensorInfo *tab = s->en->weights->tensors[TENSOR_PER_LAYER_TOKEN_EMBD];
    TensorInfo *t_k = lw->tensors[TENSOR_PLE_KEY];
    TensorInfo *t_v = lw->tensors[TENSOR_PLE_VALUE];
    TensorInfo *t_nk = lw->tensors[TENSOR_PLE_NORM_KEY];
    TensorInfo *t_nq = lw->tensors[TENSOR_PLE_NORM_QUERY];
    TensorInfo *t_nc = lw->tensors[TENSOR_PLE_NORM_CONV];
    if (!tab || !t_k || !t_v || !t_nk || !t_nq || !t_nc ||
        !ple_ids || ws->ple_n_heads == 0 || ws->ple_head_dim == 0) {
        slog(WARN, "qwen4exp: layer %u PLE metadata/inputs incomplete", l);
        return GRAPH_NODE_NONE;
    }

    u32 ne = c->n_embd, hc = ws->hc_count;

    /* Gather ple_n_heads rows of width ple_head_dim per token. */
    GraphNode *e = graph_gather_rows(g, ple_ids, tab,
                                     ws->ple_n_heads, ws->ple_head_dim);
    if (e == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *key = q4_mm(g, e, t_k, ws->hc_dim, ws->ple_embd);
    GraphNode *val = q4_mm(g, e, t_v, ne, ws->ple_embd);
    if (key == GRAPH_NODE_NONE || val == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    key = graph_rms_norm_groups(g, key, t_nk, hc, ne);
    GraphNode *qry = graph_rms_norm_groups(g, res_hc, t_nq, hc, ne);
    if (key == GRAPH_NODE_NONE || qry == GRAPH_NODE_NONE)
        return GRAPH_NODE_NONE;

    /* Per-stream dot product, /sqrt(n_embd), signed sqrt, sigmoid. */
    GraphNode *dot = graph_binary(g, OP_MUL, key, qry);
    if (dot == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    dot = graph_group_reduce(g, dot, hc, ne, /*sum*/0, /*axis*/0);
    if (dot == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    dot = graph_scale(g, dot, 1.0f / sqrtf((float)ne));
    if (dot == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    dot = graph_signed_sqrt(g, dot);
    if (dot == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    GraphNode *gate = graph_sigmoid(g, dot);
    if (gate == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* Broadcast value across streams under the per-stream gate. */
    GraphNode *gated = graph_broadcast_mul(g, gate, val, hc, ne);
    if (gated == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *normed = graph_rms_norm_groups(g, gated, t_nc, hc, ne);
    if (normed == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    GraphNode *conv = q4_ple_conv(g, s, ws, l, ple_idx, normed);
    if (conv == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;

    /* PLE returns hidden + gated_value + silu(conv(normed)). */
    GraphNode *out = graph_binary(g, OP_ADD, res_hc, gated);
    if (out == GRAPH_NODE_NONE) return GRAPH_NODE_NONE;
    return graph_binary(g, OP_ADD, out, conv);
}

/* ---- Main graph builder ----------------------------------------- */
static Graph *qwen4exp_graph_build(Session *s, u32 n_tokens) {
    if (!s || !s->en || !s->en->weights || !s->arch_data ||
        n_tokens == 0 || n_tokens > s->ctx_size)
        return NULL;

    Qwen4ExpWorkspace *ws = (Qwen4ExpWorkspace *)s->arch_data;
    const ArchConfig *c = &s->cfg;
    Weights *w = s->en->weights;

    TensorInfo *te = w->tensors[TENSOR_TOKEN_EMBD];
    if (!te || te->ndim < 2) {
        slog(WARN, "qwen4exp: missing token embedding");
        return NULL;
    }

    Graph *g = graph_new();
    if (!g) return NULL;

    GraphNode *in = graph_input(g, n_tokens);
    if (in == GRAPH_NODE_NONE) goto fail;

    GraphNode *emb = graph_embed(g, in, te, n_tokens);
    if (emb == GRAPH_NODE_NONE) goto fail;

    /* Wide residual starts as hc_count identical copies of the embedding. */
    graph_set_layer(g, 0);
    GraphNode *res_hc = emb;
    u32 wcur = c->n_embd;
    while (wcur < ws->hc_dim) {
        res_hc = graph_concat(g, res_hc, emb, wcur, c->n_embd);
        if (res_hc == GRAPH_NODE_NONE) goto fail;
        wcur += c->n_embd;
    }

    for (u32 l = 0; l < ws->n_trunk_layer; l++) {
        graph_set_layer(g, l);
        LayerWeights *lw = &w->layers[l];
        u32 ple_idx = 0;

        if (q4_ple_layer_index(ws, l, &ple_idx)) {
            GraphNode *ple_ids = q4_ple_ids_input(g, n_tokens, ws->ple_n_heads);
            if (ple_ids == GRAPH_NODE_NONE) {
                slog(WARN, "qwen4exp: layer %u failed to build PLE id leaf", l);
                goto fail;
            }
            res_hc = q4_ple(s, g, ws, l, ple_idx, res_hc, ple_ids);
            if (res_hc == GRAPH_NODE_NONE) goto fail;
        }

        /* ---- Attention HC mixer ---- */
        Q4HcMix am = q4_hc_mix(g, c, ws, res_hc,
                lw->tensors[TENSOR_HC_ATTN_NORM],
                lw->tensors[TENSOR_HC_ATTN_DOWN_INJECT],
                lw->tensors[TENSOR_HC_ATTN_UP], true);
        if (am.cur == GRAPH_NODE_NONE || am.inject == GRAPH_NODE_NONE) goto fail;

        GraphNode *y = ws->is_recurrent[l]
                     ? q4_ssm_attention(s, g, ws, l, am.cur)
                     : q4_dense_attention(s, g, ws, l, am.cur);
        if (y == GRAPH_NODE_NONE) goto fail;

        res_hc = q4_hc_combine(g, c, ws, res_hc, y, am.inject);
        if (res_hc == GRAPH_NODE_NONE) goto fail;

        /* ---- FFN/MoE HC mixer ---- */
        Q4HcMix fm = q4_hc_mix(g, c, ws, res_hc,
                lw->tensors[TENSOR_HC_FFN_NORM],
                lw->tensors[TENSOR_HC_FFN_DOWN_INJECT],
                lw->tensors[TENSOR_HC_FFN_UP], true);
        if (fm.cur == GRAPH_NODE_NONE || fm.inject == GRAPH_NODE_NONE) goto fail;

        GraphNode *z = q4_ffn(s, g, ws, l, fm.cur);
        if (z == GRAPH_NODE_NONE) goto fail;

        res_hc = q4_hc_combine(g, c, ws, res_hc, z, fm.inject);
        if (res_hc == GRAPH_NODE_NONE) goto fail;

        res_hc = graph_layer_boundary(g, res_hc, s, l);
        if (res_hc == GRAPH_NODE_NONE) goto fail;
    }

    /* Final HC head mixer; there is no separate output_norm tensor. */
    graph_set_layer(g, c->n_layer);
    Q4HcMix hm = q4_hc_mix(g, c, ws, res_hc,
            w->tensors[TENSOR_OUTPUT_HC_FN],
            w->tensors[TENSOR_OUTPUT_HC_BASE],
            w->tensors[TENSOR_OUTPUT_HC_SCALE], false);
    if (hm.cur == GRAPH_NODE_NONE) goto fail;

    TensorInfo *t_out = w->tensors[TENSOR_OUTPUT];
    if (!t_out) t_out = te;              /* tied LM head */

    if (q4_mm(g, hm.cur, t_out, c->n_vocab, c->n_embd) == GRAPH_NODE_NONE)
        goto fail;

    return g;

fail:
    graph_free(g);
    return NULL;
}


const ArchOps qwen4exp_ops = {
    .init              = qwen4exp_init,
    .free              = qwen4exp_free,
    .reset             = qwen4exp_reset,
    .decode            = qwen4exp_decode,
    .graph_build       = qwen4exp_graph_build,
    .ple_ids           = qwen4exp_fill_ple_ids,
    .chat_prompt       = chatml_prompt,
    .chat_continuation = chatml_continuation,
    .chat_conversation = chatml_conversation,
    .tools             = &qwen35_tool_ops,
};

