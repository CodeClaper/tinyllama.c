#ifndef __GRAPH_H__
#define __GRAPH_H__

#include "def.h"

/* Builders append a node to the graph's linked list and return it (a
 * tensor handle).  Sources always point backwards: build order ==
 * execution order. */

/* Inputs for graph_ssm_delta() (Gated DeltaNet recurrence). */
typedef struct {
    GraphNode  *fused;      /* conv + SiLU output                         */
    GraphNode  *alpha;      /* decay projection   [n_v_heads]             */
    GraphNode  *beta;       /* update projection  [n_v_heads]             */
    TensorInfo *ssm_a;      /* per-v-head decay parameter                 */
    TensorInfo *dt_bias;    /* per-v-head dt bias                         */
    TensorInfo *norm;       /* per-v-head RMS norm weight (may be NULL)   */
    u32         state;      /* graph_state() handle for the recurrent state */
    u32         n_v_heads;
    u32         n_k_heads;
    u32         head_dim;
} GraphSsmDelta;

Graph *graph_new(void);
void graph_free(Graph *g);

/* Print an ASCII rendering of the built graph workflow: every node in
 * build (= execution) order with its op, layer, backend, inputs and
 * attached weights, followed by a summary of the sink nodes. */
void graph_drawer(const Graph *g);

/* Print the per-op timing and arena memory stats. */
void graph_stats_print(const Graph *g);

/* Tag every node appended after this call with `layer`.  Builders call
 * it once per transformer layer; layer == cfg.n_layer marks the final
 * norm / LM head so it stays on the CPU side of an offload split. */
void graph_set_layer(Graph *g, u32 layer);

/* Backend a given transformer layer should use under the session's
 * -ngl setting.  Also used by arch code to place recurrent state. */
BackendType graph_layer_backend(const Session *s, u32 layer);

/* Insert a device->host copy after a layer when it is the last GPU
 * layer of a split plan; returns `src` unchanged otherwise. */
GraphNode *graph_layer_boundary(Graph *g, GraphNode *src, Session *s, u32 layer);

/* Backend-aware recurrent-state allocation (CPU host memory or CUDA
 * device memory; Metal keeps a host mirror). */
void *graph_state_alloc(size_t bytes, BackendType backend);
void  graph_state_free(void *ptr, BackendType backend);
void  graph_state_zero(void *ptr, size_t bytes, BackendType backend);

GraphNode *graph_input(Graph *g, u32 n_tokens);
GraphNode *graph_ple_ids(Graph *g, u32 n_tokens, u32 n_heads);

/* Generic building blocks added for the Inkling-2 family.  They are
 * deliberately architecture-neutral so other models can reuse them. */
GraphNode *graph_l2_norm(Graph *g, GraphNode *src, TensorInfo *scale,
                         float threshold, u32 vec, u32 scale_heads);
GraphNode *graph_rms_norm_vec_nw(Graph *g, GraphNode *src, u32 vec, float eps);
GraphNode *graph_concat(Graph *g, GraphNode *a, GraphNode *b,
                        u32 wa, u32 wb);
GraphNode *graph_short_conv(Graph *g, GraphNode *src, GraphNode *dyn,
                            TensorInfo *weight, u32 state, u32 kernel,
                            u32 channels, u32 n_heads, u32 offset);
GraphNode *graph_rel_attn(Graph *g, GraphNode *q, GraphNode *k, GraphNode *v,
                          GraphNode *r, GraphNode *sink,
                          TensorInfo *rel_bias, u32 kv_state, u32 window,
                          u32 extent, u32 n_rel, u32 use_log_scale,
                          float log_alpha, u32 log_floor);
GraphNode *graph_mix(Graph *g, GraphNode *states, TensorInfo *query,
                     u32 n_states, u32 query_idx);
GraphNode *graph_ctrl(Graph *g, GraphNode *cur, GraphNode *msg,
                      TensorInfo *down, TensorInfo *gain, TensorInfo *forget);
GraphNode *graph_moe(Graph *g, GraphNode *cur,
                     TensorInfo *gate_inp, TensorInfo *gate_up,
                     TensorInfo *down, TensorInfo *exp_bias,
                     TensorInfo *gate_scale, TensorInfo *down_scale,
                     u32 n_exp, u32 n_used, u32 n_ff);
GraphNode *graph_moe_swiglu(Graph *g, GraphNode *cur,
                            TensorInfo *gate_inp,
                            TensorInfo *gate_exps, TensorInfo *up_exps,
                            TensorInfo *down_exps,
                            u32 n_exp, u32 n_used, u32 n_ff);
GraphNode *graph_sigmoid_mul(Graph *g, GraphNode *a, GraphNode *gate);

/* Generic atomic tensor primitives used by newer architectures. */
GraphNode *graph_rms_norm_groups(Graph *g, GraphNode *src, TensorInfo *weight,
                                 u32 n_groups, u32 group_size);
GraphNode *graph_group_reduce(Graph *g, GraphNode *src, u32 n_groups,
                              u32 group_size, u32 mode, u32 axis);
GraphNode *graph_sigmoid(Graph *g, GraphNode *src);
GraphNode *graph_signed_sqrt(Graph *g, GraphNode *src);
GraphNode *graph_broadcast_mul(Graph *g, GraphNode *gates, GraphNode *values,
                               u32 n_gates, u32 n_values);
GraphNode *graph_topk(Graph *g, GraphNode *src, u32 k);
GraphNode *graph_gather_rows(Graph *g, GraphNode *ids, TensorInfo *table,
                             u32 ids_per_row, u32 row_dim);
GraphNode *graph_bmm(Graph *g, GraphNode *a, GraphNode *b,
                     u32 m, u32 k, u32 n, bool trans_a, bool trans_b);
GraphNode *graph_weighted_sum(Graph *g, GraphNode *slots,
                              GraphNode *weights, u32 n_slots, u32 out_dim);
GraphNode *graph_narrow(Graph *g, GraphNode *src, u32 offset, u32 length);
GraphNode *graph_attn_mask(Graph *g, GraphNode *q, GraphNode *k, GraphNode *v,
                           GraphNode *mask, u32 layer, u32 window);

/* Explicit boundary copy used by architectures that bank checkpoints
 * across an offload split. */
GraphNode *graph_copy_to_cpu(Graph *g, GraphNode *src);
GraphNode *graph_embed(Graph *g, GraphNode *token_id, TensorInfo *weight, u32 n_tokens);
GraphNode *graph_rms_norm(Graph *g, GraphNode *src, TensorInfo *weight);
GraphNode *graph_rms_norm_heads(Graph *g, GraphNode *src, TensorInfo *weight, u32 n_heads, u32 head_dim, u32 in_stride, u32 out_stride);
GraphNode *graph_mul_mat(Graph *g, GraphNode *src, TensorInfo *weight, bool trans);
GraphNode *graph_binary(Graph *g, GraphOp op, GraphNode *a, GraphNode *b);
GraphNode *graph_rope(Graph *g, GraphNode *src, float theta, u32 n_heads, u32 head_dim, u32 rope_dim);
GraphNode *graph_rope_norm(Graph *g, GraphNode *src, float theta, u32 n_heads, u32 head_dim, u32 rope_dim);
GraphNode *graph_silu(Graph *g, GraphNode *src);
GraphNode *graph_gelu(Graph *g, GraphNode *src);
GraphNode *graph_softmax(Graph *g, GraphNode *src);
GraphNode *graph_scale(Graph *g, GraphNode *src, float scale);
GraphNode *graph_softcap(Graph *g, GraphNode *src, float cap);
GraphNode *graph_bias(Graph *g, GraphNode *src, TensorInfo *bias);
GraphNode *graph_sigmoid_gate(Graph *g, GraphNode *a, GraphNode *gate, u32 n_heads, u32 head_dim);
GraphNode *graph_ssm_conv(Graph *g, GraphNode *src, TensorInfo *weight, u32 state, u32 kernel);
GraphNode *graph_ssm_conv_ple(Graph *g, GraphNode *src, TensorInfo *weight,
                                  u32 state, u32 kernel, u32 dilation);
GraphNode *graph_ssm_delta(Graph *g, const GraphSsmDelta *args);
GraphNode *graph_mamba2_conv(Graph *g, GraphNode *src, TensorInfo *weight,
                             TensorInfo *bias, u32 state, u32 kernel,
                             u32 d_inner, u32 n_group, u32 d_state,
                             u32 n_head);
GraphNode *graph_mamba2_scan(Graph *g, GraphNode *conv, GraphNode *proj,
                             TensorInfo *ssm_a, TensorInfo *ssm_d,
                             TensorInfo *dt_bias, TensorInfo *norm,
                             u32 state, u32 n_head, u32 head_dim,
                             u32 d_state, u32 n_group, u32 d_inner);
GraphNode *graph_attn(Graph *g, GraphNode *q, GraphNode *k, GraphNode *v, u32 layer, u32 window);
GraphNode *graph_qsa_attn(Graph *g,
                          GraphNode *q, GraphNode *k, GraphNode *v,
                          GraphNode *idx_q, GraphNode *idx_k_raw,
                          TensorInfo *idx_k_norm,
                          u32 layer, u32 ratio, u32 top_k,
                          u32 idx_n_head, u32 idx_dim,
                          u32 k_cache_state, u32 pool_cache_state,
                          float rope_theta, u32 rope_dim);
u32 graph_state(Graph *g, void *ptr, size_t bytes, BackendType backend);

/* Generic checkpointing of every buffer registered with graph_state(). */
size_t graph_state_bytes(Session *s);
bool   graph_state_save(Session *s, void *dst, size_t cap);
bool   graph_state_load(Session *s, const void *src, size_t len);

/* Runs tokens through the graph, splitting batches larger than
 * Session.n_ubatch into micro-batches.  Generates the execution plan
 * (arena slot layout) once: node->data pointers are baked into the graph
 * and any n <= n_ubatch reuses the slots. */
bool graph_execute(Session *s, const u32 *tokens, u32 n_tokens, float *logits);

/* Prefix-cache preparation for a new request.  `matched` is the longest
 * resident prefix; `resume` is where the forward pass may start after
 * restoring the best recurrent-state checkpoint. */
typedef struct {
    u32  matched;
    u32  resume;
    bool continuation;
} GraphKvPlan;

GraphKvPlan graph_kv_prepare(Session *s, const u32 *tokens, u32 n);

/* Snapshot the current recurrent state at the current position. */
void graph_kv_checkpoint(Session *s);

/* Build the graph (if needed), generate the execution plan and preload
 * every weight onto the device backend.  Call once at startup so the
 * first request does not pay the graph-build / planning / H2D cost
 * (warmup).  Safe to call repeatedly. */
bool graph_prepare(Session *s);

#endif
