#include "../core.h"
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
    return false;
}


static void qwen4exp_reset(Session *s) {

}


static void qwen4exp_free(Session *s) {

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

