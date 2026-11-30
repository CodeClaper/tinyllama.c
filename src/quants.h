#ifndef __QUANTS_H__
#define __QUANTS_H__

#include "def.h"

/* ---- public API ---- */
float gguf_dequant(TensorInfo *ti, u64 i);

/* ---- shared by CPU-specific dequant kernels ---- */
float f16_to_f32(u16 bits);
void q4k_scale_min(const u8 *s, u32 sb, u8 *scale, u8 *min);
void gguf_iq2_xs_block(const u8 *data, float *out);
void gguf_iq2_s_block(const u8 *data, float *out);
void gguf_iq3_xxs_block(const u8 *data, float *out);
void gguf_iq3_s_block(const u8 *data, float *out);

extern const float iq2_xxs_grid[];
extern const float iq2_xs_grid[];
extern const float iq3_xxs_grid[];
extern const float iq1_s_grid[];
extern const float iq4_nl_values[];
extern const float iq3_s_grid[];

#endif
