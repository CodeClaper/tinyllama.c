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
    return 0;
}


static Graph *qwen4exp_graph_build(Session *s, u32 n_tokens) {
    return NULL;
}


const ArchOps qwen4exp_ops = {
    .init              = qwen4exp_init,
    .free              = qwen4exp_free,
    .reset             = qwen4exp_reset,
    .decode            = qwen4exp_decode,
    .graph_build       = qwen4exp_graph_build,
    .chat_prompt       = chatml_prompt,
    .chat_continuation = chatml_continuation,
    .chat_conversation = chatml_conversation,
    .tools             = &qwen35_tool_ops,
};

