#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef __DEF_H__
#define __DEF_H__

#define MAX_DIMS        8
#define VOCAB_ID_NONE   ((u32)-1)
#define DEFAULT_EPS        (1e-6f)
#define DEFAULT_ROPE_THETA (10000000.0f)
#define INT64CONST(x)   (x##L)
#define UINT64CONST(x)  (x##UL)

typedef uint8_t     u8;
typedef uint16_t    u16;
typedef uint32_t    u32;
typedef uint64_t    u64;
typedef int8_t      i8;
typedef int16_t     i16;
typedef int32_t     i32;
typedef int64_t     i64;

/* GGUF tensor types — format-level constants, shared by all arches. */
typedef enum {
    GGUF_TYPE_F32      = 0,
    GGUF_TYPE_F16      = 1,
    GGUF_TYPE_Q4_0     = 2,
    GGUF_TYPE_Q4_1     = 3,
    GGUF_TYPE_Q5_0     = 6,
    GGUF_TYPE_Q5_1     = 7,
    GGUF_TYPE_Q8_0     = 8,
    GGUF_TYPE_Q8_1     = 9,
    GGUF_TYPE_Q2_K     = 10,
    GGUF_TYPE_Q3_K     = 11,
    GGUF_TYPE_Q4_K     = 12,
    GGUF_TYPE_Q5_K     = 13,
    GGUF_TYPE_Q6_K     = 14,
    GGUF_TYPE_Q8_K     = 15,
    GGUF_TYPE_IQ2_XXS  = 16,
    GGUF_TYPE_IQ2_XS   = 17,
    GGUF_TYPE_IQ3_XXS  = 18,
    GGUF_TYPE_IQ1_S    = 19,
    GGUF_TYPE_IQ4_NL   = 20,
    GGUF_TYPE_IQ3_S    = 21,
    GGUF_TYPE_IQ2_S    = 22,
    GGUF_TYPE_IQ4_XS   = 23,
    GGUF_TYPE_I8       = 24,
    GGUF_TYPE_I16      = 25,
    GGUF_TYPE_I32      = 26,
    GGUF_TYPE_I64      = 27,
    GGUF_TYPE_F64      = 28,
    GGUF_TYPE_IQ1_M    = 29,
    GGUF_TYPE_BF16     = 30,
    GGUF_TYPE_NVFP4    = 40,
} GGUFType;

typedef enum {
    TOKENIZER_TYPE_NONE,
    TOKENIZER_TYPE_SPM,
    TOKENIZER_TYPE_BPE,
    TOKENIZER_TYPE_WPM,
    TOKENIZER_TYPE_UGM,
    TOKENIZER_TYPE_RWKV,
    TOKENIZER_TYPE_WHISPER
} TokenizerType;

/* Compute backend selection for tensor operations (CPU SIMD,
 * CUDA GPU, Metal GPU). */
typedef enum {
    BACKEND_CPU,
    BACKEND_CUDA,
    BACKEND_METAL,
} BackendType;

#define BACKEND_COUNT 3   /* one slot per BackendType */

typedef struct {
    const char *model_path;
    bool inspect;
} EngineOptons;

typedef struct {
    float temperature;
    u32   top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    u32   repeat_last_n;
    float frequency_penalty;
    float presence_penalty;
} SampleParam;

typedef struct {
    EngineOptons engine;
    char *host;
    int port;
    int ctx_size;
    int n_ubatch;
    int default_tokens;
    int nthread;
    int n_gpu_layers;
    int n_parallel;
    SampleParam sample;
    bool inspect;
    bool show_graph;
    bool show_graph_stats;
    bool no_think;
} ServerOptions;

typedef struct {
    u8 len;
    char *content;
} Key;

typedef struct {
    u32 type;
    u64 len;
    u64 data_pos;
} ArrayRef;

typedef struct {
    Key key;
    u32 type;
    u64 value_pos;
} KV;

typedef struct {
    Key key;
    u32 ndim;
    u64 dim[MAX_DIMS];
    u32 type;
    u64 offset;
    void *data;     /* resolved pointer to the tensor data (map + offset) */
    u64 n_element;
    u64 bytes;
    u64 padded_dim; /* padded last-dimension stride for quantised types */
    u32 shard;      /* index into Model.shards owning this tensor */
} TensorInfo;

typedef struct {
    Key key;
    i32 value;
    bool used;
} TokenizerEntry;

typedef struct {
    TokenizerEntry *entry;
    u64 cap;
    u64 used;
} TokenizerTable;

typedef struct {
    Key *token;
    u32 n_vocab;
    float *scores;   /* per-token unigram log-prob (SPM); NULL for BPE */
    i32 bos_id;
    i32 eos_id;
    i32 user_id;
    i32 assistant_id;
    i32 think_start_id;
    i32 think_end_id;
    i32 dsml_id;
    i32 im_start_id;
    i32 im_end_id;
    i32 start_of_turn_id;
    i32 end_of_turn_id;
    i32 byte_token_ids[256];
    TokenizerType  tokenizer_type;
    TokenizerTable tokens;
    TokenizerTable merges;
} Vocab;

typedef enum {
    ARCH_UNKNOWN,
    ARCH_LLAMA,
    ARCH_QWEN2,
    ARCH_QWEN3,
    ARCH_QWEN4EXP,
    ARCH_DEEPSEEK,
    ARCH_FALCON,
    ARCH_FALCON_H1,
    ARCH_GEMMA3,
    ARCH_INKLING2,
} ModelArch;

typedef enum {
    TENSOR_TOKEN_EMBD,
    TENSOR_OUTPUT,
    TENSOR_OUTPUT_NORM,
    TENSOR_ATTN_NORM,
    TENSOR_ATTN_Q,
    TENSOR_ATTN_K,
    TENSOR_ATTN_V,
    TENSOR_ATTN_Q_BIAS,
    TENSOR_ATTN_K_BIAS,
    TENSOR_ATTN_V_BIAS,
    TENSOR_ATTN_QKV,
    TENSOR_ATTN_OUT,
    TENSOR_ATTN_GATE,
    TENSOR_POST_ATTN_NORM,
    TENSOR_FFN_NORM,        /* pre-feedforward layernorm (Gemma)   */
    TENSOR_FFN_POST_NORM,   /* post-feedforward layernorm (Gemma)  */
    TENSOR_FFN_GATE,
    TENSOR_FFN_DOWN,
    TENSOR_FFN_UP,
    TENSOR_SSM_IN,
    TENSOR_SSM_CONV1D,
    TENSOR_SSM_ALPHA,
    TENSOR_SSM_BETA,
    TENSOR_SSM_A,
    TENSOR_SSM_DT_BIAS,
    TENSOR_SSM_OUT,
    TENSOR_SSM_NORM,
    TENSOR_SSM_D,
    TENSOR_SSM_CONV1D_BIAS,
    TENSOR_ATTN_Q_NORM,
    TENSOR_ATTN_K_NORM,
    TENSOR_OUTPUT_HC_BASE,
    TENSOR_OUTPUT_HC_FN,
    TENSOR_OUTPUT_HC_SCALE,
    TENSOR_PER_LAYER_TOKEN_EMBD,
    TENSOR_ATTN_QKV_GATE,
    TENSOR_SSM_BETA_ALPHA,
    TENSOR_HC_ATTN_NORM,
    TENSOR_HC_ATTN_DOWN_INJECT,
    TENSOR_HC_ATTN_UP,
    TENSOR_HC_FFN_NORM,
    TENSOR_HC_FFN_DOWN_INJECT,
    TENSOR_HC_FFN_UP,
    TENSOR_FFN_GATE_INP,
    TENSOR_FFN_GATE_INP_SHEXP,
    TENSOR_FFN_GATE_EXPS,
    TENSOR_FFN_UP_EXPS,
    TENSOR_FFN_DOWN_EXPS,
    TENSOR_FFN_GATE_SHEXP,
    TENSOR_FFN_UP_SHEXP,
    TENSOR_FFN_DOWN_SHEXP,
    TENSOR_INDEXER_Q_PROJ,
    TENSOR_INDEXER_K_PROJ,
    TENSOR_INDEXER_Q_NORM,
    TENSOR_INDEXER_K_NORM,
    TENSOR_PLE_KEY,
    TENSOR_PLE_VALUE,
    TENSOR_PLE_CONV1D,
    TENSOR_PLE_NORM_KEY,
    TENSOR_PLE_NORM_QUERY,
    TENSOR_PLE_NORM_CONV,
    TENSOR_NEXTN_EH_PROJ,
    TENSOR_NEXTN_ENORM,
    TENSOR_NEXTN_HNORM,
    TENSOR_NEXTN_HC_HEAD_DOWN,
    TENSOR_NEXTN_HC_HEAD_NORM,
    TENSOR_NEXTN_HC_HEAD_UP,
    TENSOR_COUNT,
} TensorRole;

typedef struct {
    TensorInfo *tensors[TENSOR_COUNT];
} LayerWeights;

typedef struct {
    u32 n_layer;
    TensorInfo *tensors[TENSOR_COUNT];
    LayerWeights *layers;
} Weights;

typedef struct {
    int fd;
    u64 size;
    u8  *map;
} ModelShard;

typedef struct {
    int fd;
    u64 size;
    u8  *map;
    ModelShard *shards;
    u64 n_shard;
    u32 version;
    u64 n_kv;
    u64 n_tensor;
    u64 alignment;
    ModelArch arch;
    char  arch_name[32];
    KV  *kv;
    TensorInfo *tensor;
    u64 bytes;
} Model;

typedef struct {
    Model *model;
    Vocab *vocab;
    Weights *weights;

    /* Cached result of the -ngl auto-fit calculation.  The fit depends
     * on ctx_size / n_ubatch / the number of parallel slots, and must be
     * resolved once before any session allocates device memory so every
     * slot gets the same offload depth.  -1 means "not resolved yet". */
    int  auto_gpu_layers;
    u32  auto_gpu_layers_ctx;
    u32  auto_gpu_layers_ubatch;
    int  auto_gpu_layers_parallel;
} Engine;

/* ================================================================
 * Architecture Config
 * ================================================================
 * Hyper-parameters extracted from GGUF metadata, used by all
 * architecture backends to size buffers / configure computation. */

typedef struct {
    u32 n_head;           /* attention.head_count                  */
    u32 n_kv_head;        /* attention.head_count_kv (1 = MHA)     */
    u32 head_dim;         /* attention head dimension (Q)          */
    u32 kv_head_dim;      /* K/V per-head dimension                */
    u32 rope_dim;         /* partial RoPE dimension (0 = full)     */
    u32 n_embd;           /* embedding_length                     */
    u32 n_layer;          /* block_count                          */
    u32 n_vocab;          /* vocabulary size                      */

    /* ---- DeepSeek MLA ---- */
    u32 kv_lora_rank;     /* attention.kv_lora_rank               */
    u32 qk_nope_head_dim; /* attention.qk_nope_head_dim           */
    u32 qk_rope_head_dim; /* attention.qk_rope_head_dim           */
} ArchConfig;

/* ================================================================
 * KV Cache
 * ================================================================
 * Two cache shapes: standard attention (Llama-style) and MLA
 * (DeepSeek).  The KvCache union picks the right one at init
 * time based on ModelArch. */

/* Standard per-layer KV cache — Llama / Qwen2 / Falcon. */
typedef struct {
    float *k;       /* [cap * n_kv_head * head_dim]               */
    float *v;       /* [cap * n_kv_head * head_dim]               */
    u32    n;       /* cached token count                         */
    u32    cap;     /* capacity (= ctx_size)                      */
} AttnKvCache;

/* DeepSeek MLA per-layer cache — compressed latent KV. */
typedef struct {
    float *raw_kv;
    u32    n_raw;
    u32    cap_raw;

    u32    compress_ratio;
    u32    comp_cap;
    u32    n_comp;
    float *attn_comp_kv;
    float *attn_state_kv;
    float *attn_state_score;

    u32    n_index_comp;
    float *index_comp_kv;
    float *index_state_kv;
    float *index_state_score;
} MLAKvCache;

typedef struct {
    u32 n_layer;
    u32 head_dim;
    u32 n_kv_head;
    bool is_mla;            /* selects which union arm is live     */
    union {
        AttnKvCache *std;   /* [n_layer] — non-MLA architectures   */
        MLAKvCache  *mla;   /* [n_layer] — DeepSeek MLA            */
    };
} KvCache;

/* ================================================================
 * Session
 * ================================================================
 * Session owns the inference loop state and delegates per-
 * architecture computation to an ArchOps vtable.  Server code
 * only sees the generic Session type. */

typedef struct Session Session;
typedef struct Graph Graph;
typedef struct GraphNode GraphNode;

/* One turn of a chat conversation, in wire order. */
typedef struct {
    const char *role;
    const char *content;
    const char *end_marker; /* Optional architecture-specific turn ending. */
} ChatMessage;

#define TOOL_NAME_MAX   128
#define TOOL_ARGS_MAX   8192
#define TOOL_MAX_PARAMS 16

/* A function advertised in an OpenAI `tools` request, including the
 * parameter names needed to repair sloppy model output. */
typedef struct {
    char name[TOOL_NAME_MAX];
    int  n_params;
    char params[TOOL_MAX_PARAMS][TOOL_NAME_MAX];
    bool required[TOOL_MAX_PARAMS];
} ToolDef;

/* A tool call parsed from generated text.  `arguments` is the JSON
 * object expected by the OpenAI API; parsers normalize XML/JSON forms
 * into it. */
typedef struct {
    bool valid;
    char name[TOOL_NAME_MAX];
    char id[64]; /* populated by the server, not the parser */
    char arguments[TOOL_ARGS_MAX];
    int  arguments_len;
} ToolCall;

/* Per-architecture function-calling protocol.  Families whose chat
 * template and output format are known provide one of these. */
typedef struct {
    bool (*parse)(const char *text, int len,
                  const ToolDef *tools, int n_tools, ToolCall *out);
    char *(*format_call)(const char *name, const char *arguments);
    const char *prompt_hint;    /* output-format instructions for the prompt */
    const char *call_end;       /* token that terminates a call */
    const char *result_role;    /* role used for tool output turns */
    const char *result_prefix;  /* optional wrapper around tool output */
    const char *result_suffix;
} ToolOps;

typedef struct {
    bool   (*init)              (Session *s);
    void   (*free)              (Session *s);
    void   (*reset)             (Session *s);
    int    (*decode)            (const u8 *raw, int raw_len, char *out, int max_len);
    /* Builds the static graph at ctx_size capacity (see graph_build). */
    Graph* (*graph_build)       (Session *s, u32 n_tokens);
    /* Host-side PLE n-gram row ids for one batch chunk (optional).
     * `dst` is [n][stride] u32; returns false on bad metadata. */
    bool   (*ple_ids)            (Session *s, u32 *dst, u32 pos, u32 n, u32 stride);
    /* Chat prompt formatting.  chat_prompt lays out the first turn
     * (system + user + assistant header); chat_continuation appends a
     * user→assistant round after a previous reply.  Either may be NULL,
     * in which case callers fall back to tokenizing the raw input. */
    int    (*chat_prompt)       (Session *s, const char *user, const char *sys, u32 *out, int max);
    int    (*chat_continuation) (Session *s, const char *user, u32 *out, int max);
    /* Lays out a complete ordered conversation (system/user/assistant
     * turns) and opens the final assistant turn for generation. */
    int    (*chat_conversation) (Session *s, const ChatMessage *msgs, int n_msgs, u32 *out, int max);
    /* Function-calling protocol; NULL when the architecture does not
     * support tools. */
    const ToolOps *tools;
} ArchOps;

struct Session {
    Engine    *en;
    ArchConfig cfg;
    ArchOps    ops;

    /* ---- Inference state ---- */
    u32       *tokens;       /* [ctx_size] ring buffer             */
    u32        n_tokens;     /* current position in ring buffer    */
    float     *logits;       /* [n_vocab] output buffer            */
    u32        ctx_size;
    u32        n_ubatch;     /* max tokens per forward pass        */

    /* ---- Arch-specific workspace ---- */
    void       *arch_data;

    /* ---- Thread pool ---- */
    struct pthreads *pthreads;

    /* ---- Sampling ---- */
    SampleParam sample;
    u32        max_tokens;

    /* Disable the ChatML reasoning block (Qwen3.x) in generated prompts. */
    bool       no_think;
    
    /* --- Graph --- */
    Graph       *graph;

    /* Number of leading transformer layers placed on the GPU.  0 = all
     * CPU, n_layer (or more) = all GPU, anything between = layer-split
     * offload.  Resolved before ops.init() so state buffers can be
     * allocated on the right backend. */
    int          n_gpu_layers;
};

#define GRAPH_NODE_NONE  ((GraphNode *)0) /* invalid node handle (builder return) */
#define GRAPH_STATE_NONE ((u32)-1)        /* invalid graph_state() handle */

/* Fan-in / attached-weight capacity of a node.  src[] and weights[] are
 * filled and scanned in lockstep by node_add()/arena_plan()/graph_compute(),
 * so one bound governs both.  The widest ops today need 3 entries
 * (OP_ATTN: q,k,v — OP_SSM_DELTA: fused,alpha,beta + a,dt_bias,norm),
 * so 4 keeps a slot of headroom.  NOTE: the builders in graph.c pass
 * brace literals with exactly GRAPH_NODE_MAX_SRC entries; changing this
 * trips the _Static_assert() there. */
#define GRAPH_NODE_MAX_SRC 4

typedef enum {
    OP_INPUT,           /* leaf: caller-seeded value, produced externally */
    OP_PLE_IDS,         /* leaf: host-seeded n-gram row ids [n][stride]   */
    OP_ADD,             /* out = a + b                 (element-wise)     */
    OP_MUL,             /* out = a * b                 (element-wise)     */
    OP_MATMUL,          /* out = W @ x                 (mat-vec)          */
    OP_MATMULARRY,      /* out[b] = W @ x[b]           (mat-mat, batch)   */
    OP_MATMUL_T,        /* out = W^T @ x               (mat-vec)          */
    OP_SCALE,
    OP_RMS_NORM,        /* out = rms(x) * w                               */
    OP_RMS_NORM_HEADS,  /* per-head rms(x)*w over [n_heads, head_dim]     */
    OP_SIGMOID_GATE,    /* out = a * sigmoid(gate half of b)              */
    OP_ROPE_NEOX,       /* out = rope(in), split-half pairs (Qwen)        */
    OP_ROPE_NORM,       /* out = rope(in), consecutive pairs (Llama)      */
    OP_SOFTMAX,         /* out = softmax(x)  (per-row over last dim)      */
    OP_SILU,            /* out = silu(x)                                  */
    OP_GELU,            /* out = gelu(x)                                  */
    OP_EMBED,           /* out = token_embd[token]                        */
    OP_BIAS,            /* out = x + bias      (per-row over weight)      */
    OP_ATTN,            /* out = attn(q, k, v) (causal multi-head, GQA)   */
    OP_QSA_ATTN,        /* sparse QSA attention via cached indexer blocks */
    OP_SSM_CONV,        /* depthwise causal conv1d (Gated DeltaNet)       */
    OP_SSM_CONV_PLE,/* depthwise causal conv1d with dilation (PLE)    */
    OP_SSM_DELTA,       /* gated delta recurrence (Gated DeltaNet)       */
    OP_MAMBA2_CONV,     /* Mamba2 conv over the xBC slice of ssm_in      */
    OP_MAMBA2_SCAN,     /* Mamba2 selective scan + D + z gate            */
    OP_SOFTCAP,         /* out = tanh(x / cap) * cap  (Gemma logit cap)   */
    OP_L2_NORM,         /* x * min(1, t / |x|) per vector, optional scale */
    OP_RMS_NORM_VEC_NW, /* per-vector RMS norm without a weight           */
    OP_CONCAT,          /* concatenate features of two row tensors        */
    OP_SHORT_CONV,      /* causal depthwise conv (+ optional dynamic taps)*/
    OP_REL_ATTN,        /* relative-bias attention with a sink            */
    OP_MIX,             /* softmax mix over a bank of residual states     */
    OP_CTRL,            /* gated low-rank loop message controller         */
    OP_MOE,             /* sigmoid-routed SiTU mixture-of-experts         */
    OP_MOE_SWIGLU,      /* softmax top-k SwiGLU mixture-of-experts        */
    OP_SIGMOID_MUL,     /* out = a * sigmoid(b), element-wise             */

    /* Generic atomic tensor primitives (architecture-neutral). */
    OP_RMS_NORM_GROUPS, /* grouped RMSNorm with optional per-element gamma */
    OP_GROUP_REDUCE,    /* sum/mean within or across groups               */
    OP_SIGMOID,         /* out = sigmoid(x)                               */
    OP_SIGNED_SQRT,     /* out = sign(x) * sqrt(|x|)                      */
    OP_BROADCAST_MUL,   /* outer/broadcast product [G] x [D] -> [G*D]     */
    OP_TOPK,            /* top-k scores -> packed values + u32 indices    */
    OP_GATHER_ROWS,     /* gather table rows by u32 indices               */
    OP_BMM,             /* activation x activation batched matmul         */
    OP_WEIGHTED_SUM,    /* weighted reduction over slot dimension         */
    OP_NARROW,          /* narrow a row tensor (byte/column slice)        */

    OP_H2D,             /* copy a host activation slot to the device      */
    OP_D2H,             /* copy a device activation slot to the host      */
} GraphOp;

typedef struct GraphNode {
    GraphOp     op;
    u32         idx;                            /* build order index; 0..n_node-1 */
    u32         layer;                          /* owning transformer layer,     *
                                                 * n_layer == final norm / head   */
    BackendType backend;                        /* where this node executes      */
    GraphNode   *src[GRAPH_NODE_MAX_SRC];       /* source nodes; NULL = unused */
    GraphNode   *src2[GRAPH_NODE_MAX_SRC];      /* extra sources when 4 is not enough */
    TensorInfo  *weights[GRAPH_NODE_MAX_SRC];
    TensorInfo  *weights2[2];                   /* extra weights (e.g. MoE scales) */
    u32         params[64 / sizeof(u32)];
    i64         ne[MAX_DIMS];                   /* number of elements */
    i64         nb[MAX_DIMS];                   /* stride in bytes:
                                                   nb[0] = ggml_type_size(type)
                                                   nb[1] = nb[0]   * (ne[0] / ggml_blck_size(type)) + padding
                                                   nb[i] = nb[i-1] * ne[i-1] */
    void        *data;                          /* output buffer: slot inside the graph arena */
    size_t      data_cap;                       /* bytes available at data */
    GraphNode   *next;                          /* the next node. */
} GraphNode;


typedef struct GraphPlan {
    BackendType backend;        /* primary backend (all-GPU / all-CPU)  */
    /* Static peak-size execution arenas (graph.c), one per backend used
     * by the plan.  Every node->data aliases a slot inside the arena of
     * its own backend; slot offsets are assigned once by a lifetime
     * analysis on the first execution. */
    void        *arena[BACKEND_COUNT];
    size_t      arena_size[BACKEND_COUNT];
    size_t      weights_size[BACKEND_COUNT];
    KvCache     *cache;         /* KV cache descriptors (host)          */
    void        *radix;         /* optional KvRadixCache prefix index   */
    void        *cache_arena[BACKEND_COUNT]; /* KV float storage      */
    size_t      kvcache_size[BACKEND_COUNT];
    bool        ready;          /* plan + arenas + KV + warmup done     */
} GraphPlan;


/* Static DAG.  Nodes are appended in build order; because every edge
 * points strictly backward, build order is also a valid topo order. */
typedef struct Graph {
    GraphNode   *head;
    GraphNode   *tail;
    u32         n_node;
    u32         cur_layer;      /* layer tag applied by node_add()      */
    GraphPlan   *plan;
    /* Buffers borrowed from the arch workspace by stateful ops (e.g.
     * the Gated DeltaNet conv ring + recurrent state).  Indexed by the
     * handle graph_state() returns, which ops bake into params[].
     * Borrowed only — graph_free() never frees the targets. */
    void        **state;
    size_t       *state_size;   /* bytes per registered state buffer */
    BackendType  *state_backend;
    u32         n_state;
    u32         state_cap;
    bool        print_stats;    /* dump timing/arena stats in graph_free() */
} Graph;

/* Execution batch: `n` token ids starting at absolute position `pos`
 * (row i of the batch == position pos+i).  The executor RoPEs each row
 * at its absolute position and OP_ATTN extends the session KV cache
 * with the batch, so calls with n=1 at consecutive positions perform
 * incremental decoding without recomputing the history. */
typedef struct {
    const u32 *tokens;
    u32        pos;
    u32        n;
} GraphBatch;

/* Per-node execution context, shared by every operator backend.
 * Mirrors graph.c's executor fields: the node, its output slot, and
 * the row window to fill (r rows starting at batch row `base`, whose
 * absolute position is pos + base).  On the CPU path the pointers are
 * host addresses; on device backends (CUDA/Metal graph ops) the same
 * fields carry VRAM pointers — the struct is backend-agnostic. */
typedef struct {
    Graph      *g;
    Session    *s;
    ArchConfig *cfg;
    GraphNode  *node;  /* node being executed                        */
    float      *dst;   /* node->data: output slot                    */
    u32         od;    /* output row width (floats)                  */
    u32         r;     /* rows to produce (sinks: 1)                 */
    u32         base;  /* batch row of local row 0                   */
    u32         pos;   /* absolute position of batch row 0           */
    u32         n;     /* batch rows                                 */
    float      *scr;   /* [pos + n] attention score scratch          */
    float       scale; /* 1 / sqrt(kv_head_dim)                      */
    u32         q_dim; /* n_head    * head_dim                       */
    u32         kv_dim;/* n_kv_head * kv_head_dim                    */
} OpCtx;
#endif
