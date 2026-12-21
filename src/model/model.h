#ifndef __MODEL_H__
#define __MODEL_H__

#include "../def.h"

extern const ArchOps llama_ops;
extern const ArchOps qwen25_ops;
extern const ArchOps qwen35_ops;
extern const ArchOps qwen4exp_ops;
extern const ArchOps deepseek_ops;
extern const ArchOps falcon_ops;
extern const ArchOps falcon_h1_ops;
extern const ArchOps gemma3_ops;
extern const ArchOps inkling2_ops;

/* Shared host-side implementations for the generic Inkling-2 graph ops.
 * The CPU backend calls these directly; CUDA/Metal use a host fallback
 * for the same routines. */
bool ink_op_l2_norm(OpCtx *c);
bool ink_op_rms_norm_vec_nw(OpCtx *c);
bool ink_op_concat(OpCtx *c);
bool ink_op_short_conv(OpCtx *c);
bool ink_op_rel_attn(OpCtx *c);
bool ink_op_mix(OpCtx *c);
bool ink_op_ctrl(OpCtx *c);
bool ink_op_moe(OpCtx *c);
bool ink_op_sigmoid_mul(OpCtx *c);

#endif
