/*
 * gpu.cu — CUDA batch dequantization backend.
 *
 * Each thread dequantizes one element directly from the raw GGUF bytes
 * that were uploaded to device memory, mirroring the scalar reference
 * implementation in quants.c (and the SIMD CPU batch kernels in
 * backend/cpu/cpu.c) so GPU output is bit-for-bit comparable.
 *
 * The IQ importance grids / value tables live on the host in quants.c;
 * they are copied into __constant__ memory once at first use.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdlib.h>

#include "../../def.h"
#include "gpu.h"

namespace wmma = nvcuda::wmma;

extern "C" {
/* Scalar reference dequant, used only by the CPU fallback paths. */
float gguf_dequant(TensorInfo *ti, u64 i);

/* IQ grids / value tables defined in quants.c, copied to __constant__ at
 * first use.  (quants.h is not included here because its extern helper
 * prototypes clash with the __device__ versions below.) */
extern const float iq2_xxs_grid[];
extern const float iq2_xs_grid[];
extern const float iq3_xxs_grid[];
extern const float iq1_s_grid[];
extern const float iq4_nl_values[];
extern const float iq3_s_grid[];
}

/* ================================================================
 * Device lookup tables (copied from quants.c into __constant__)
 * ================================================================ */

#define IQ2_XXS_SIZE 256
#define IQ2_XS_SIZE  512
#define IQ3_XXS_SIZE 256
#define IQ1_S_SIZE   256
#define IQ4_NL_SIZE  16
#define IQ3_S_SIZE   512

__device__ __constant__ float d_iq2_xxs_grid[IQ2_XXS_SIZE];
__device__ __constant__ float d_iq2_xs_grid[IQ2_XS_SIZE];
__device__ __constant__ float d_iq3_xxs_grid[IQ3_XXS_SIZE];
__device__ __constant__ float d_iq1_s_grid[IQ1_S_SIZE];
__device__ float d_iq4_nl_values[IQ4_NL_SIZE];
__device__ __constant__ float d_iq3_s_grid[IQ3_S_SIZE];

/* ================================================================
 * Device helpers
 * ================================================================ */

/* Hardware conversion.  Bit-identical to the scalar f16_to_f32() in
 * quants.c for every finite value and infinity; only NaN payloads are
 * quieted differently, and quant block headers never carry NaNs. */
__device__ static inline float f16_to_f32(u16 bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ static inline float bf16_to_f32(u16 bits) {
    return __int_as_float((int)((u32)bits << 16));
}

/* Alignment-safe multi-byte loads.  GGUF quant blocks start on odd byte
 * strides (e.g. q5_0 is 22 bytes), so a raw `*(const u32*)` cast would
 * fault with a misaligned-address error on some GPUs.  Assembling from
 * bytes is correct for every possible alignment. */
__device__ static inline u16 ld_u16(const u8 *p) {
    return (u16)p[0] | ((u16)p[1] << 8);
}
__device__ static inline u32 ld_u32(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
__device__ static inline u64 ld_u64(const u8 *p) {
    return (u64)ld_u32(p) | ((u64)ld_u32(p + 4) << 32);
}
__device__ static inline float ld_f32(const u8 *p) {
    return __uint_as_float(ld_u32(p));
}
__device__ static inline double ld_f64(const u8 *p) {
    return __longlong_as_double((long long)ld_u64(p));
}

__device__ static inline void q4k_scale_min(const u8 *s, u32 sb, u8 *scale, u8 *min) {
    u8 d  = s[sb & 3];
    u8 m  = s[4 + (sb & 3)];
    u8 md = s[8 + (sb & 3)];
    if (sb < 4) {
        *scale = d & 0x3F;
        *min   = m & 0x3F;
    } else {
        *scale = (md & 0x0F) | ((d >> 2) & 0x30);
        *min   = (md >> 4) | ((m >> 2) & 0x30);
    }
}

/* ================================================================
 * Simple (non-block) types
 * ================================================================ */

__device__ static inline float dequant_f32(const u8 *data, u64 i) {
    return ld_f32(data + i * 4);
}
__device__ static inline float dequant_f16(const u8 *data, u64 i) {
    return f16_to_f32(ld_u16(data + i * 2));
}
__device__ static inline float dequant_bf16(const u8 *data, u64 i) {
    return bf16_to_f32(ld_u16(data + i * 2));
}
__device__ static inline float dequant_f64(const u8 *data, u64 i) {
    return (float)(ld_f64(data + i * 8));
}
__device__ static inline float dequant_i8(const u8 *data, u64 i) {
    return (float)(*(const i8 *)(data + i));
}
__device__ static inline float dequant_i16(const u8 *data, u64 i) {
    return (float)(i16)ld_u16(data + i * 2);
}
__device__ static inline float dequant_i32(const u8 *data, u64 i) {
    return (float)(i32)ld_u32(data + i * 4);
}
__device__ static inline float dequant_i64(const u8 *data, u64 i) {
    return (float)(i64)ld_u64(data + i * 8);
}

/* ================================================================
 * Simple block types (block_size = 32)
 * ================================================================ */

__device__ static inline float dequant_q8_0(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 34;
    float d = f16_to_f32(ld_u16(blk));
    return (float)((const i8 *)(blk + 2))[o] * d;
}

__device__ static inline float dequant_q8_1(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 40;
    float d = ld_f32(blk);
    return (float)((const i8 *)(blk + 8))[o] * d;
}

/* Q4_0/Q4_1/Q5_0/Q5_1 pack 32 values as two 16-value halves: the low
 * nibbles of qs[0..15] are elements 0..15 and the high nibbles are
 * elements 16..31 (ggml dequantize_row_q4_0/_q4_1/_q5_0/_q5_1). */
__device__ static inline u32 q4_nibble(const u8 *qs, u32 o) {
    return (qs[o & 15] >> ((o < 16) ? 0 : 4)) & 0xF;
}

__device__ static inline float dequant_q4_0(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 18;
    float d = f16_to_f32(ld_u16(blk));
    u32 nib = q4_nibble(blk + 2, o);
    return ((float)(i32)nib - 8.0f) * d;
}

__device__ static inline float dequant_q4_1(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 20;
    float d = f16_to_f32(ld_u16(blk));
    float m = f16_to_f32(ld_u16(blk + 2));
    u32 nib = q4_nibble(blk + 4, o);
    return (float)nib * d + m;
}

__device__ static inline float dequant_q5_0(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 22;
    float d = f16_to_f32(ld_u16(blk));
    u32 qh = ld_u32(blk + 2);
    u32 hi = (qh >> o) & 1;
    u32 lo = q4_nibble(blk + 6, o);
    return ((float)(i32)((hi << 4) | lo) - 16.0f) * d;
}

__device__ static inline float dequant_q5_1(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 24;
    float d = f16_to_f32(ld_u16(blk));
    float m = f16_to_f32(ld_u16(blk + 2));
    u32 qh = ld_u32(blk + 4);
    u32 hi = (qh >> o) & 1;
    u32 lo = q4_nibble(blk + 8, o);
    return (float)((hi << 4) | lo) * d + m;
}

/* ================================================================
 * K-quant types (block_size = 256)
 * ================================================================ */

__device__ static inline float dequant_q8_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 292;
    float d = ld_f32(blk);
    float bs = f16_to_f32(ld_u16(blk + 4 + 2 * (o >> 4)));
    return (float)((const i8 *)(blk + 36))[o] * bs * d;
}

__device__ static inline float dequant_q6_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 210;
    float d = f16_to_f32(ld_u16(blk + 208));
    i32 sc = (i8)blk[192 + (o >> 4)];

    u32 hl      = o & 127;          /* position within 128-element half   */
    u32 which   = hl >> 5;          /* 0..3: which 32-element sub-group   */
    u32 l       = hl & 31;          /* 0..31: position inside sub-group   */
    u32 half    = o >> 7;           /* 0 or 1: which 128-element half     */

    u32 ql_off  = (half << 6) + ((which & 1) << 5) + l;
    u32 lo      = (which >= 2) ? ((blk[ql_off] >> 4) & 0xF)
                               :  (blk[ql_off] & 0xF);

    u32 qh_off  = 128 + (half << 5) + l;
    u32 hi      = (blk[qh_off] >> (which * 2)) & 0x3;

    i32 q  = (i32)(lo | (hi << 4)) - 32;
    return d * (float)sc * (float)q;
}

__device__ static inline float dequant_q5_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 176;
    float d    = f16_to_f32(ld_u16(blk));
    float dmin = f16_to_f32(ld_u16(blk + 2));
    u32 sb = o >> 5;
    u8 sc, mn;
    q4k_scale_min(blk + 4, sb, &sc, &mn);
    u32 g  = o >> 6;
    u32 nb = (o >> 5) & 1;
    u32 bc = o & 31;
    u32 lo = (blk[48 + g * 32 + bc] >> (nb * 4)) & 0xF;
    u32 hi = (blk[16 + (o & 31)] >> (o >> 5)) & 1;
    i32 q  = (i32)(lo | (hi << 4));
    return d * (float)sc * (float)q - dmin * (float)mn;
}

__device__ static inline float dequant_q4_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 144;
    float d    = f16_to_f32(ld_u16(blk));
    float dmin = f16_to_f32(ld_u16(blk + 2));
    u32 sb = o >> 5;
    u8 sc, mn;
    q4k_scale_min(blk + 4, sb, &sc, &mn);
    u32 g  = o >> 6;
    u32 nb = (o >> 5) & 1;
    u32 bc = o & 31;
    u32 nib = (blk[16 + g * 32 + bc] >> (nb * 4)) & 0xF;
    return d * (float)sc * (float)nib - dmin * (float)mn;
}

__device__ static inline float dequant_q3_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 110;
    float d = f16_to_f32(ld_u16(blk + 108));
    u32 s = o >> 4;
    u32 g  = o >> 7;
    u32 pr = (o >> 5) & 3;
    u32 bc = o & 31;
    u32 lo = (blk[32 + g * 32 + bc] >> (pr * 2)) & 3;
    u32 hi = (blk[o & 31] >> (o >> 5)) & 1;
    u32 sc_low  = (blk[96 + (s & 7)]  >> (s >= 8 ? 4 : 0)) & 0xF;
    u32 sc_high = (blk[104 + (s & 3)] >> ((s >> 2) * 2)) & 0x3;
    i32 sc = (i32)(sc_low | (sc_high << 4)) - 32;
    i32 q  = (i32)(lo | (hi << 2)) - 4;
    return d * (float)sc * (float)q;
}

__device__ static inline float dequant_q2_k(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 84;
    float d  = f16_to_f32(ld_u16(blk + 64 + 16));
    float mn = f16_to_f32(ld_u16(blk + 64 + 16 + 2));
    u32 sb  = o >> 4;
    u32 sc  = blk[64 + (sb >> 1)];
    if (sb & 1) sc >>= 4; else sc &= 0xF;
    u32 q2 = (blk[(o >> 2)] >> ((o & 3) << 1)) & 0x3;
    i32 q  = (i32)q2 - (i32)((blk[(o >> 3)] >> (o & 7)) & 1) * 4;
    float sc_f = (float)(i32)sc;
    return d * sc_f * (float)q - mn;
}

/* ================================================================
 * Block-cooperative GEMV
 *
 * The per-element helpers above take a flat element index, so they must
 * re-derive (and re-convert) their quant block's scale/min header on
 * every call: two software f16_to_f32() calls, plus the header loads,
 * per ELEMENT.  On K-quants that decode work is the whole kernel —
 * matmul_kernel_nontrans() plateaued near 40 GB/s on a card capable of
 * ~170 GB/s, because it spent its time converting the same two f16
 * headers 256 times per block.
 *
 * The helpers below split decode in two, so the header is converted
 * once per lane per block instead of once per element:
 *
 *   blk_scale<TYPE>()  block scale/min for this lane's element range
 *   blk_elem <TYPE>()  one element, given the already-decoded scale
 *
 * Lane `lane` owns the EPT consecutive elements
 *   [lane*EPT, lane*EPT + EPT)
 * of a block of QK elements, so a 32-lane warp covers a whole block
 * (32 * EPT == QK) and every byte of the block is read by exactly the
 * lanes that need it.  Each quant type's sub-block scale is chosen so
 * that it is constant across a lane's EPT elements — verified for
 * every type below, since blk_scale() indexes it with the lane's first
 * element only.
 *
 * Requires cols % QK == 0 so no block straddles a row; matmul_launch()
 * checks that and falls back to the per-element kernels otherwise.
 * ================================================================ */

/* Decoded per-lane block header.  Slot meanings are type-specific; most
 * types use v[0] as the block scale and v[1] as the block minimum. */
struct BlkS { float v[4]; };

/* Per-type block geometry.  QK is the element count of one quant block;
 * EPT is the number of elements one lane decodes from that block.
 *
 * Only quantized types are listed.  The unquantized ones (F32/F16/BF16/
 * I8/I16/I32/I64/F64) have no block header, so there is nothing for
 * blk_scale() to hoist: their per-element decode is already one load +
 * one convert + one FMA, and measured against a 220 GB/s read ceiling
 * on the reference card the plain warp-per-row kernel already reaches
 * ~205 GB/s on BF16 (94%).  Leaving QK = 0 for them keeps them on that
 * kernel, which measured 7% faster than this one (the returned BlkS is
 * dead weight the compiler cannot always sink). */
template<int TYPE> struct QT { enum { QK = 0, BS = 0, EPT = 0 }; };

#define QT_DEF(T, qk, bs)                                 \
    template<> struct QT<GGUF_TYPE_##T> {                 \
        enum { QK = (qk), BS = (bs), EPT = (qk) / 32 };   \
    };

QT_DEF(Q4_0,  32,  18)
QT_DEF(Q4_1,  32,  20)
QT_DEF(Q5_0,  32,  22)
QT_DEF(Q5_1,  32,  24)
QT_DEF(Q8_0,  32,  34)
QT_DEF(Q8_1,  32,  40)
QT_DEF(Q2_K, 256,  84)
QT_DEF(Q3_K, 256, 110)
QT_DEF(Q4_K, 256, 144)
QT_DEF(Q5_K, 256, 176)
QT_DEF(Q6_K, 256, 210)
QT_DEF(Q8_K, 256, 292)
#undef QT_DEF

/* Block header for the element range this lane owns. */
template<int TYPE>
__device__ __forceinline__ BlkS blk_scale(const u8 *blk, u32 lane) {
    constexpr int EPT = QT<TYPE>::EPT;
    const u32 o0 = lane * (u32)EPT;   /* first element owned by this lane */
    BlkS s = {};   /* unquantized types have no header; leave it zeroed */

    if constexpr (TYPE == GGUF_TYPE_Q4_K || TYPE == GGUF_TYPE_Q5_K) {
        /* sb = o >> 5 is lane >> 2 across the lane's EPT = 8 elements. */
        s.v[0] = f16_to_f32(ld_u16(blk));
        s.v[1] = f16_to_f32(ld_u16(blk + 2));
        u8 sc, mn;
        q4k_scale_min(blk + 4, o0 >> 5, &sc, &mn);
        s.v[2] = (float)sc;
        s.v[3] = (float)mn;
    } else if constexpr (TYPE == GGUF_TYPE_Q6_K) {
        s.v[0] = f16_to_f32(ld_u16(blk + 208));
        s.v[1] = (float)(i8)blk[192 + (o0 >> 4)];
    } else if constexpr (TYPE == GGUF_TYPE_Q8_K) {
        /* Sub-block scale covers 16 elements -> constant over EPT = 8. */
        s.v[0] = ld_f32(blk);
        s.v[1] = f16_to_f32(ld_u16(blk + 4 + 2 * (o0 >> 4)));
    } else if constexpr (TYPE == GGUF_TYPE_Q2_K) {
        /* Sub-block scale covers 16 elements -> constant over EPT = 8. */
        u32 sb = o0 >> 4;
        u32 sc = blk[64 + (sb >> 1)];
        sc = (sb & 1) ? (sc >> 4) : (sc & 0xF);
        s.v[0] = f16_to_f32(ld_u16(blk + 80));
        s.v[1] = f16_to_f32(ld_u16(blk + 82));
        s.v[2] = (float)(i32)sc;
    } else if constexpr (TYPE == GGUF_TYPE_Q3_K) {
        /* 6-bit scale, sub-block covers 16 elements -> constant over 8. */
        u32 t = o0 >> 4;
        u32 sc_low  = (blk[96 + (t & 7)]  >> (t >= 8 ? 4 : 0)) & 0xF;
        u32 sc_high = (blk[104 + (t & 3)] >> ((t >> 2) * 2))    & 0x3;
        s.v[0] = f16_to_f32(ld_u16(blk + 108));
        s.v[1] = (float)((i32)(sc_low | (sc_high << 4)) - 32);
    } else if constexpr (TYPE == GGUF_TYPE_Q8_0 || TYPE == GGUF_TYPE_Q4_0 ||
                         TYPE == GGUF_TYPE_Q5_0) {
        s.v[0] = f16_to_f32(ld_u16(blk));
    } else if constexpr (TYPE == GGUF_TYPE_Q4_1 || TYPE == GGUF_TYPE_Q5_1) {
        s.v[0] = f16_to_f32(ld_u16(blk));
        s.v[1] = f16_to_f32(ld_u16(blk + 2));
    } else if constexpr (TYPE == GGUF_TYPE_Q8_1) {
        s.v[0] = ld_f32(blk);
    }
    return s;
}

/* Element `lane*EPT + j` of the block, given the header from
 * blk_scale().  Every byte read here is one this lane owns, so a warp's
 * reads for fixed j are contiguous within the block. */
template<int TYPE>
__device__ __forceinline__ float blk_elem(const u8 *blk, u32 lane, u32 j, const BlkS &s) {
    constexpr int EPT = QT<TYPE>::EPT;
    const u32 o = lane * (u32)EPT + j;

    if constexpr (TYPE == GGUF_TYPE_Q4_K || TYPE == GGUF_TYPE_Q5_K) {
        /* g = o >> 6 == lane >> 3, nb = (o >> 5) & 1 == (lane >> 2) & 1,
         * bc = o & 31 == 8*(lane & 3) + j  -> 8 contiguous payload bytes. */
        const u32 g  = lane >> 3;
        const u32 bc = 8u * (lane & 3u) + j;
        const u32 nb = (lane >> 2) & 1u;
        u32 q;
        if constexpr (TYPE == GGUF_TYPE_Q4_K) {
            q = (blk[16 + g * 32 + bc] >> (nb * 4)) & 0xF;
        } else {
            const u32 lo = (blk[48 + g * 32 + bc] >> (nb * 4)) & 0xF;
            const u32 hi = (blk[16 + bc] >> (lane >> 2)) & 1u;
            q = lo | (hi << 4);
        }
        return s.v[0] * s.v[2] * (float)q - s.v[1] * s.v[3];
    } else if constexpr (TYPE == GGUF_TYPE_Q6_K) {
        /* half = o >> 7 == lane >> 4, m = lane & 15, which = m >> 2,
         * l_idx = 8*(m & 3) + j. */
        const u32 m     = lane & 15u;
        const u32 which = m >> 2;
        const u32 l     = 8u * (m & 3u) + j;
        const u32 ql    = 64u * (lane >> 4) + ((which & 1u) << 5) + l;
        const u32 lo    = (which >= 2) ? ((blk[ql] >> 4) & 0xF) : (blk[ql] & 0xF);
        const u32 hi    = (blk[128 + (lane >> 4) * 32 + l] >> (which * 2)) & 0x3;
        return s.v[0] * s.v[1] * (float)((i32)(lo | (hi << 4)) - 32);
    } else if constexpr (TYPE == GGUF_TYPE_Q8_K) {
        return (float)(i8)blk[36 + o] * s.v[1] * s.v[0];
    } else if constexpr (TYPE == GGUF_TYPE_Q2_K) {
        /* o = 8*lane + j: q2 lives in blk[2*lane + j/2], the sign bit in
         * blk[lane] -> three bytes cover all 8 elements. */
        const u32 q2 = (blk[2u * lane + (j >> 2)] >> ((j & 3u) << 1)) & 0x3;
        const i32 q  = (i32)q2 - (i32)((blk[lane] >> j) & 1u) * 4;
        return s.v[0] * s.v[2] * (float)q - s.v[1];
    } else if constexpr (TYPE == GGUF_TYPE_Q3_K) {
        /* g = o >> 7 == lane >> 4, pr = (o >> 5) & 3 == (lane >> 2) & 3,
         * bc = o & 31 == 8*(lane & 3) + j. */
        const u32 bc = 8u * (lane & 3u) + j;
        const u32 lo = (blk[32 + (lane >> 4) * 32 + bc] >> (((lane >> 2) & 3u) * 2)) & 0x3;
        const u32 hi = (blk[bc] >> (lane >> 2)) & 1u;
        return s.v[0] * s.v[1] * (float)((i32)(lo | (hi << 2)) - 4);
    } else if constexpr (TYPE == GGUF_TYPE_Q8_0) {
        return (float)(i8)blk[2 + o] * s.v[0];
    } else if constexpr (TYPE == GGUF_TYPE_Q8_1) {
        return (float)(i8)blk[8 + o] * s.v[0];
    } else if constexpr (TYPE == GGUF_TYPE_Q4_0) {
        const u32 nib = q4_nibble(blk + 2, o);
        return ((float)(i32)nib - 8.0f) * s.v[0];
    } else if constexpr (TYPE == GGUF_TYPE_Q4_1) {
        const u32 nib = q4_nibble(blk + 4, o);
        return (float)nib * s.v[0] + s.v[1];
    } else if constexpr (TYPE == GGUF_TYPE_Q5_0) {
        const u32 qh = ld_u32(blk + 2);
        const u32 hi = (qh >> o) & 1u;
        const u32 lo = q4_nibble(blk + 6, o);
        return ((float)(i32)((hi << 4) | lo) - 16.0f) * s.v[0];
    } else if constexpr (TYPE == GGUF_TYPE_Q5_1) {
        const u32 qh = ld_u32(blk + 4);
        const u32 hi = (qh >> o) & 1u;
        const u32 lo = q4_nibble(blk + 8, o);
        return (float)((hi << 4) | lo) * s.v[0] + s.v[1];
    }
    /* No branch for the unquantized types (F32/F16/BF16/I8/I16/I32/I64/
     * F64): QT<TYPE>::QK == 0 keeps them off this kernel entirely. */
    return 0.0f;
}

/* One warp per output row: y[b*rows + r] = sum_c w[r*cols + c] * x[b*cols + c].
 *
 * Rows are covered grid-stride so the launch works for any `rows`
 * (lm_head is ~152k rows).  Within a row the warp walks the row's
 * quant blocks, decoding each block header once per lane. */
template<int TYPE>
__global__ void gemv_block_kernel(const u8 *__restrict__ w,
                                  const float *__restrict__ x,
                                  float *__restrict__ y,
                                  u64 rows, u64 cols) {
    constexpr int QK  = QT<TYPE>::QK;
    constexpr int BS  = QT<TYPE>::BS;
    constexpr int EPT = QT<TYPE>::EPT;

    const u32 lane = threadIdx.x & 31u;
    const u64 bpr  = cols / (u64)QK;                  /* blocks per row  */
    const float *xr = x + (u64)blockIdx.y * cols;
    float *yr       = y + (u64)blockIdx.y * rows;

    for (u64 r = (u64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         r < rows;
         r += (u64)gridDim.x * (blockDim.x >> 5)) {
        u64 blk0 = (r * cols) / (u64)QK;              /* first block of row */
        float sum = 0.0f;
        for (u64 b = 0; b < bpr; b++) {
            const u8 *bp = w + (blk0 + b) * (u64)BS;
            const BlkS s = blk_scale<TYPE>(bp, lane);
            #pragma unroll
            for (int j = 0; j < EPT; j++)
                sum += blk_elem<TYPE>(bp, lane, j, s) * xr[b * (u64)QK + lane * (u64)EPT + j];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) yr[r] = sum;
    }
}

/* IQ4_NL GEMV: four output rows per warp, eight lanes per row.
 *
 * Each lane owns two qs bytes (four elements: both nibbles of two
 * bytes), so a warp's 8-lane row group covers all 32 elements of a
 * block.  The non-linear 16-value codebook is staged in shared memory
 * once per block: indexing it by a per-lane value is cheap there,
 * unlike divergent __constant__ loads.  Four rows share each x load,
 * which is the main win over the generic one-row-per-warp kernel. */
__global__ void gemv_iq4_nl_kernel(const u8 *__restrict__ w,
                                   const float *__restrict__ x,
                                   float *__restrict__ y,
                                   u64 rows, u64 cols) {
    __shared__ float tbl[16];
    if (threadIdx.x < 16)
        tbl[threadIdx.x] = __ldg(&d_iq4_nl_values[threadIdx.x]);
    __syncthreads();

    const u32 lane = threadIdx.x & 31u;
    const u32 sub  = lane >> 3;        /* row within this warp: 0..3 */
    const u32 l    = lane & 7u;        /* 2 qs bytes / 4 elements    */
    const u64 bpr  = cols >> 5;        /* 32-element blocks per row  */
    const float *xb = x + (u64)blockIdx.y * cols;
    float *yb       = y + (u64)blockIdx.y * rows;

    u64 r0 = (u64)blockIdx.x * 32u + (u64)(threadIdx.x >> 5) * 4u;
    u64 rstep = (u64)gridDim.x * 32u;
    for (; r0 < rows; r0 += rstep) {
        u64 r = r0 + sub;
        float sum = 0.0f;
        /* Tail lanes skip the weight reads but still join the reduction. */
        if (r < rows) {
            u64 blk0 = (r * cols) >> 5;
            for (u64 b = 0; b < bpr; b++) {
                const u8 *bp = w + (blk0 + b) * 18;
                float d = f16_to_f32(ld_u16(bp));
                u32 qa = bp[2 + 2u * l];
                u32 qb = bp[2 + 2u * l + 1u];
                const float *xbk = xb + b * 32u;
                sum += d * (tbl[qa & 0xFu]       * xbk[2u * l] +
                            tbl[qa >> 4]         * xbk[16u + 2u * l] +
                            tbl[qb & 0xFu]       * xbk[2u * l + 1u] +
                            tbl[qb >> 4]         * xbk[16u + 2u * l + 1u]);
            }
        }
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, o, 8);
        if (l == 0 && r < rows)
            yb[r] = sum;
    }
}

/* ================================================================
 * Q4_K dp4a GEMV
 * ================================================================
 * The generic gemv_block_kernel decodes every Q4_K element to f32 and
 * runs an FP32 FMA, so it reads one byte per element even though a
 * Q4_K byte holds two elements and it pays a nibble decode per
 * element.  This path instead quantises the activation row to int8
 * once (one warp per 32-element group) and runs the weight dot as
 * packed int8 MACs:
 *
 *   w[c] = d * sc[sb] * q4[c] - dmin * mn[sb]
 *   dot  = sum_c w[c] * (dx[sb] * q8[c])
 *        = dx[sb] * (d * sc[sb] * sum(q4*q8)
 *                    - dmin * mn[sb] * sum(q8))
 *
 * A Q4_K block holds 256 elements in four groups of 64.  Within a
 * group the 32 qs bytes hold the low nibbles (one sub-block) and the
 * high nibbles (the next sub-block).  Eight lanes cover a group: lane
 * l owns four consecutive bytes, i.e. four elements of each nibble
 * half, so a warp covers all eight sub-blocks of a 256-element block
 * and every weight byte is loaded exactly once.
 */

#define GPU_KQ_THREADS 256

/* Quantise one activation row to int8, one 32-element group per warp.
 * Besides the group scale, publish the signed int8 sum: the K-quant
 * min term needs sum(q8) over each 32-element group, and computing it
 * once here is cheaper than a second __dp4a per weight block. */
__global__ void quantize_q8_32_kernel(const float *__restrict__ x,
                                      i8 *__restrict__ qx,
                                      float *__restrict__ dx,
                                      int *__restrict__ bs,
                                      u32 nblk) {
    const u32 lane  = threadIdx.x & 31u;
    const u32 nwarp = blockDim.x >> 5;
    for (u32 blk = blockIdx.x * nwarp + (threadIdx.x >> 5);
         blk < nblk;
         blk += gridDim.x * nwarp) {
        const float v = x[(u64)blk * 32u + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

        const float d  = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        qx[(u64)blk * 32u + lane] = (i8)q;

        int sum = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, o);

        if (lane == 0) { dx[blk] = d; bs[blk] = sum; }
    }
}

/* Q4_K / Q5_K GEMV.  A warp processes eight 256-element blocks at once:
 * each group of four lanes owns one block, and each lane owns one
 * 32-element sub-block pair (both nibble halves of one qs group).  The
 * 32-element dot is eight __dp4a instructions; the scale/min are applied
 * once per sub-block, and the warp does a single reduction at the end
 * of the row.  This is the same amount of int8 work as the old kernel
 * but removes the per-block cross-lane shuffle chain and reads every
 * weight byte exactly once. */
template<int TYPE>
__global__ void gemv_q45k_dp4a_kernel(const u8 *__restrict__ w,
                                      const i8 *__restrict__ qx,
                                      const float *__restrict__ dx,
                                      const int *__restrict__ bs,
                                      float *__restrict__ y,
                                      u64 rows, u64 cols) {
    const u32 lane  = threadIdx.x & 31u;
    const u32 bi    = lane >> 2;       /* block within the 8-block group */
    const u32 g     = lane & 3u;       /* qs group: 0..3                 */
    const u32 sb_lo = 2u * g;
    const u32 sb_hi = sb_lo + 1u;
    const u64 bpr   = cols >> 8;       /* 256-element blocks/row         */
    constexpr u32 BS     = (TYPE == GGUF_TYPE_Q4_K) ? 144u : 176u;
    constexpr u32 QS_OFF = (TYPE == GGUF_TYPE_Q4_K) ? 16u  : 48u;

    const u8    *xr = (const u8 *)qx + (u64)blockIdx.y * cols;
    const float *dr = dx + (u64)blockIdx.y * (cols >> 5);
    const int   *br = bs + (u64)blockIdx.y * (cols >> 5);
    float       *yr = y  + (u64)blockIdx.y * rows;

    for (u64 r = (u64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
         r < rows;
         r += (u64)gridDim.x * (blockDim.x >> 5)) {
        const u64 blk0 = (r * cols) >> 8;
        float acc_lo = 0.0f, acc_hi = 0.0f;

        for (u64 b0 = 0; b0 < bpr; b0 += 8u) {
            const u64 b = b0 + bi;
            if (b >= bpr) continue;

            const u8 *bp = w + (blk0 + b) * BS;
            const float d    = f16_to_f32(ld_u16(bp));
            const float dmin = f16_to_f32(ld_u16(bp + 2));

            u8 sc_lo, mn_lo, sc_hi, mn_hi;
            q4k_scale_min(bp + 4, sb_lo, &sc_lo, &mn_lo);
            q4k_scale_min(bp + 4, sb_hi, &sc_hi, &mn_hi);

            /* All K-quant block offsets are 16-byte aligned, so the
             * 32-byte qs / qh / activation groups are read with two
             * vector loads instead of eight scalar ones. */
            const uint4 *qsv = (const uint4 *)(bp + QS_OFF + g * 32u);
            const u64 xb = b << 8;
            const uint4 *xlv = (const uint4 *)(xr + xb + sb_lo * 32u);
            const uint4 *xhv = (const uint4 *)(xr + xb + sb_hi * 32u);
            int dot_lo = 0, dot_hi = 0;
            #pragma unroll
            for (u32 k = 0; k < 2; k++) {
                const uint4 wv  = qsv[k];
                const uint4 xl  = xlv[k];
                const uint4 xh  = xhv[k];
                const u32 rw[4]  = { wv.x, wv.y, wv.z, wv.w };
                const u32 xlw[4] = { xl.x, xl.y, xl.z, xl.w };
                const u32 xhw[4] = { xh.x, xh.y, xh.z, xh.w };
                u32 qhw[4] = { 0, 0, 0, 0 };
                if constexpr (TYPE == GGUF_TYPE_Q5_K) {
                    /* Q5_K carries the fifth bit in blk[16 + bc], one
                     * bit per 32-element sub-block. */
                    const uint4 qv = *(const uint4 *)(bp + 16u + k * 16u);
                    qhw[0] = qv.x; qhw[1] = qv.y;
                    qhw[2] = qv.z; qhw[3] = qv.w;
                }
                #pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    u32 w_lo =  rw[j]       & 0x0F0F0F0Fu;
                    u32 w_hi = (rw[j] >> 4) & 0x0F0F0F0Fu;
                    if constexpr (TYPE == GGUF_TYPE_Q5_K) {
                        w_lo |= ((qhw[j] >> sb_lo) & 0x01010101u) << 4;
                        w_hi |= ((qhw[j] >> sb_hi) & 0x01010101u) << 4;
                    }
                    dot_lo = __dp4a((int)w_lo, (int)xlw[j], dot_lo);
                    dot_hi = __dp4a((int)w_hi, (int)xhw[j], dot_hi);
                }
            }

            const u64 gb = (b << 3) + sb_lo;
            acc_lo += dr[gb]     * (d * (float)sc_lo * (float)dot_lo
                                    - dmin * (float)mn_lo * (float)br[gb]);
            acc_hi += dr[gb + 1] * (d * (float)sc_hi * (float)dot_hi
                                    - dmin * (float)mn_hi * (float)br[gb + 1]);
        }

        float acc = acc_lo + acc_hi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) yr[r] = acc;
    }
}

/* Q6_K layout: each 16-element sub-block has its own i8 scale, and each
 * lane owns eight contiguous elements, so a lane never straddles a
 * sub-block.  We reconstruct the 6-bit values as 0..63 (int8-safe) and
 * account for the -32 bias as -32*sum(x); both the dot and the sum are
 * int8 __dp4a operations.  Again scales are applied per lane and the
 * warp reduces once per row.
 *
 * SPLIT=2 puts two warps on one row (each handling every other 256-
 * element block).  A small number of rows with a long K -- the FFN down
 * projection is rows=hidden and cols=ffn -- otherwise leaves the card
 * under-occupied, and the extra parallelism is worth the shared-memory
 * merge.  SPLIT=1 is the wide-matrix case (LM head, QKV/FFN up/gate). */
template<int SPLIT>
__global__ void gemv_q6k_dp4a_kernel(const u8 *__restrict__ w,
                                     const i8 *__restrict__ qx,
                                     const float *__restrict__ dx,
                                     float *__restrict__ y,
                                     u64 rows, u64 cols) {
    const u32 lane  = threadIdx.x & 31u;
    const u32 warp  = threadIdx.x >> 5u;
    const u32 pair  = warp / SPLIT;
    const u32 split = warp % SPLIT;
    const u32 rpb   = (blockDim.x >> 5) / SPLIT;
    const u64 bpr   = cols >> 8;
    const u32 half      = lane >> 4;             /* 128-element half   */
    const u32 which     = (lane >> 2) & 3u;      /* 32-element group   */
    const u32 l0        = (lane & 3u) * 8u;      /* 8-byte slice       */
    const u32 ql_base   = half * 64u + ((which & 1u) << 5) + l0;
    const u32 qh_base   = 128u + half * 32u + l0;
    const u32 x_base    = lane * 8u;
    const u32 q8_group  = lane >> 2;             /* one scale / 32 elems */
    const u32 sb16      = lane >> 1;             /* one scale / 16 elems */
    const u32 nib_shift = (which & 2u) ? 4u : 0u;
    const u32 hi_shift  = which * 2u;
    __shared__ float sh[GPU_KQ_THREADS / 32u];

    const u8    *xr = (const u8 *)qx + (u64)blockIdx.y * cols;
    const float *dr = dx + (u64)blockIdx.y * (cols >> 5);
    float       *yr = y  + (u64)blockIdx.y * rows;

    for (u64 base = (u64)blockIdx.x * rpb;
         base < rows;
         base += (u64)gridDim.x * rpb) {
        const u64 r = base + pair;
        float acc = 0.0f;

        if (r < rows) {
            const u64 blk0 = (r * cols) >> 8;
            for (u64 b = split; b < bpr; b += SPLIT) {
                const u8 *bp = w + (blk0 + b) * 210u;
                const float d  = f16_to_f32(ld_u16(bp + 208));
                const float sc = (float)(i8)bp[192u + sb16];
                const float xd = dr[(b << 3) + q8_group];

                const u64 ql = ld_u64(bp + ql_base);
                const u64 qh = ld_u64(bp + qh_base);
                /* Reconstruct four 6-bit values per 32-bit word with
                 * byte masks: shifting a whole word by 4/2/6 moves each
                 * byte's target bits into its low nibble and the mask
                 * drops the bits that crossed in from the neighbouring
                 * byte. */
                const u32 q0 = (((u32)ql         >> nib_shift) & 0x0F0F0F0Fu)
                             | ((((u32)qh         >> hi_shift) & 0x03030303u) << 4);
                const u32 q1 = (((u32)(ql >> 32) >> nib_shift) & 0x0F0F0F0Fu)
                             | ((((u32)(qh >> 32) >> hi_shift) & 0x03030303u) << 4);

                const u64 xb = b << 8;
                const u64 xw = ld_u64(xr + xb + x_base);
                const u32 x0 = (u32)xw;
                const u32 x1 = (u32)(xw >> 32);
                const int dot = __dp4a((int)q0, (int)x0,
                                       __dp4a((int)q1, (int)x1, 0));
                const int sx  = __dp4a(0x01010101, (int)x0,
                                       __dp4a(0x01010101, (int)x1, 0));
                acc += d * sc * xd * ((float)dot - 32.0f * (float)sx);
            }
        }

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);

        if constexpr (SPLIT == 1) {
            if (lane == 0 && r < rows) yr[r] = acc;
        } else {
            if (lane == 0) sh[warp] = acc;
            __syncthreads();
            if (split == 0 && lane == 0 && r < rows)
                yr[r] = sh[warp] + sh[warp + 1];
            __syncthreads();
        }
    }
}

/* Persistent scratch for the activation quantisation.  cols is the
 * activation width (a few thousand), so these buffers are tiny and are
 * grown once per distinct width. */
static i8    *g_kq_qx = NULL; static u64 g_kq_qx_n = 0;
static float *g_kq_dx = NULL; static u64 g_kq_dx_n = 0;
static int   *g_kq_bs = NULL;

static void kq_scratch_free(void) {
    if (g_kq_qx) { cudaFree(g_kq_qx); g_kq_qx = NULL; }
    if (g_kq_dx) { cudaFree(g_kq_dx); g_kq_dx = NULL; }
    if (g_kq_bs) { cudaFree(g_kq_bs); g_kq_bs = NULL; }
    g_kq_qx_n = g_kq_dx_n = 0;
}

template<int TYPE>
static void gpu_kquant_dp4a(const u8 *w, const float *x, float *y,
                            u64 rows, u64 cols, u64 batch) {
    const u64 nblk_row = cols / 32u;
    const u64 nblk     = batch * nblk_row;
    const u64 nx       = batch * cols;
    if (nx > g_kq_qx_n) {
        kq_scratch_free();
        CHECK(cudaMalloc(&g_kq_qx, nx));
        g_kq_qx_n = nx;
    }
    if (nblk > g_kq_dx_n) {
        if (g_kq_dx) cudaFree(g_kq_dx);
        if (g_kq_bs) cudaFree(g_kq_bs);
        CHECK(cudaMalloc(&g_kq_dx, nblk * sizeof(float)));
        CHECK(cudaMalloc(&g_kq_bs, nblk * sizeof(int)));
        g_kq_dx_n = nblk;
    }

    const u32 warps_per_block = GPU_KQ_THREADS / 32u;
    u64 qwant = (nblk + warps_per_block - 1) / warps_per_block;
    u32 qgrid = (u32)(qwant < 65535u ? qwant : 65535u);
    quantize_q8_32_kernel<<<qgrid, GPU_KQ_THREADS>>>(
        x, g_kq_qx, g_kq_dx, g_kq_bs, (u32)nblk);
    CHECK(cudaGetLastError());

    if constexpr (TYPE == GGUF_TYPE_Q6_K) {
        /* Rows are few and K is long for the FFN down projection:
         * two warps per row keeps the SMs busy. */
        if (rows <= 4096 && cols >= 4096) {
            const u32 rpb = GPU_KQ_THREADS / 32u / 2u;
            dim3 grid((unsigned)((rows + rpb - 1) / rpb), (unsigned)batch);
            gemv_q6k_dp4a_kernel<2><<<grid, GPU_KQ_THREADS>>>(
                w, g_kq_qx, g_kq_dx, y, rows, cols);
        } else {
            const u32 rpb = GPU_KQ_THREADS / 32u;
            dim3 grid((unsigned)((rows + rpb - 1) / rpb), (unsigned)batch);
            gemv_q6k_dp4a_kernel<1><<<grid, GPU_KQ_THREADS>>>(
                w, g_kq_qx, g_kq_dx, y, rows, cols);
        }
    } else {
        dim3 grid((unsigned)((rows + 7) / 8), (unsigned)batch);
        gemv_q45k_dp4a_kernel<TYPE><<<grid, GPU_KQ_THREADS>>>(
            w, g_kq_qx, g_kq_dx, g_kq_bs, y, rows, cols);
    }
    CHECK(cudaGetLastError());
}

/* ================================================================
 * IQ (importance-matrix-aware) types
 * ================================================================ */

__device__ static inline float dequant_iq2_xxs(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 66;
    float d = f16_to_f32(ld_u16(blk));
    u32 q = (blk[2 + (o >> 2)] >> ((o & 3) << 1)) & 0x3;
    u32 sign_bit = (blk[2 + (o >> 3)] >> (o & 7)) & 1;
    float v = d_iq2_xxs_grid[q | (sign_bit << 2)];
    return v * d;
}

__device__ static inline float dequant_iq2_xs(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 74;
    float d = f16_to_f32(ld_u16(blk));
    u32 sh = (blk[2 + (o >> 3)] >> (o & 7)) & 1;
    u32 q  = (blk[2 + 32 + (o >> 2)] >> ((o & 3) << 1)) & 0x3;
    u32 idx = q | (sh << 2);
    i8  sc = (i8)(blk[2 + 32 + 64 + (o >> 4)]);
    return d * (float)sc * d_iq2_xs_grid[idx];
}

__device__ static inline float dequant_iq3_xxs(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 98;
    float d = f16_to_f32(ld_u16(blk));
    u32 qh = (blk[2 + (o >> 5)] >> (o & 31)) & 1;
    u32 qm = (blk[2 + 8 + (o >> 3)] >> (o & 7)) & 1;
    u32 ql = (blk[2 + 8 + 32 + (o >> 1)] >> ((o & 1) << 2)) & 0xF;
    u32 grp = (blk[2 + 8 + 32 + 128 + (o >> 3)] >> ((o & 7) << 1)) & 0x3;
    u32 idx = ql | (qm << 4) | (qh << 5) | (grp << 6);
    i8  sc  = (i8)(blk[2 + 8 + 32 + 128 + 64 + (o >> 4)]);
    return d * (float)sc * d_iq3_xxs_grid[idx];
}

__device__ static inline float dequant_iq1_s(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 110;
    float d = f16_to_f32(ld_u16(blk));
    u32 q  = ((blk[2 + (o >> 3)] >> (o & 7)) & 1) |
             (((blk[2 + 32 + (o >> 3)] >> (o & 7)) & 1) << 1);
    u32 idx = q | (((o >> 4) & 0xF) << 2);
    return d * d_iq1_s_grid[idx];
}

__device__ static inline float dequant_iq4_nl(const u8 *data, u64 i) {
    u64 bi = i >> 5; u32 o = i & 31;
    const u8 *blk = data + bi * 18;
    float d = f16_to_f32(ld_u16(blk));
    u32 q = (o < 16) ? (blk[2 + o] & 0xF) : (blk[2 + o - 16] >> 4);
    return d * __ldg(&d_iq4_nl_values[q]);
}

__device__ static inline float dequant_iq1_m(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 56;
    float d = f16_to_f32(ld_u16(blk + 54));
    u32 sb    = o >> 4;
    u32 sc    = (blk[sb >> 1] >> ((sb & 1) << 2)) & 0xF;
    float sc_f = (float)(i32)sc + 1.0f;
    u32 val  = (blk[8 + (o >> 3)] >> (o & 7)) & 1;
    u32 sign = (blk[8 + 32 + (o >> 3)] >> (o & 7)) & 1;
    float v = sign ? -(float)val : (float)val;
    return v * sc_f * d;
}

__device__ static inline float dequant_iq3_s(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 110;
    float d = f16_to_f32(ld_u16(blk));
    u32 sign = (blk[2 + (o >> 3)] >> (o & 7)) & 1;
    u32 qh   = (blk[2 + 32 + (o >> 5)] >> (o & 31)) & 1;
    u32 qm   = (blk[2 + 32 + 8 + (o >> 3)] >> (o & 7)) & 1;
    u32 ql   = (blk[2 + 32 + 8 + 32 + (o >> 1)] >> ((o & 1) << 2)) & 0xF;
    u32 idx  = ql | (qm << 4) | (qh << 5) | (sign << 6);
    i8  sc   = (i8)blk[2 + 32 + 8 + 32 + 128 + (o >> 4)];
    return d * (float)sc * d_iq3_s_grid[idx];
}

__device__ static inline float dequant_iq2_s(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 82;
    float d = f16_to_f32(ld_u16(blk));
    u32 sign = (blk[2 + (o >> 3)] >> (o & 7)) & 1;
    u32 qh   = (blk[2 + 32 + (o >> 5)] >> (o & 31)) & 1;
    u32 ql   = (blk[2 + 32 + 8 + (o >> 1)] >> ((o & 1) << 2)) & 0xF;
    u32 idx  = ql | (qh << 4) | (sign << 5);
    i8  sc   = (i8)blk[2 + 32 + 8 + 128 + (o >> 4) + ((o >> 4) & 1) * 16];
    u32 sc_l = (blk[2 + 32 + 8 + 128 + (o >> 5)] >> ((o & 31) >> 2)) & 0x3;
    float sc_f = (float)sc + 0.125f * (float)(i32)sc_l;
    return d * sc_f * d_iq2_xs_grid[idx];
}

__device__ static inline float dequant_iq4_xs(const u8 *data, u64 i) {
    u64 bi = i >> 8; u32 o = i & 255;
    const u8 *blk = data + bi * 136;
    float d = f16_to_f32(ld_u16(blk));
    u32 ib = o >> 5;
    u32 j  = o & 31;
    u32 qb = blk[8 + ib * 16 + (j & 15)];
    u32 q  = (j < 16) ? (qb & 0xF) : (qb >> 4);
    u32 sc = (u32)(blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
    sc |= ((u32)(ld_u16(blk + 2) >> (2 * ib)) & 0x3) << 4;
    float dl = d * (float)((i32)sc - 32);
    return dl * __ldg(&d_iq4_nl_values[q]);
}

/* ================================================================
 * Per-element dispatcher
 * ================================================================ */

__device__ static inline float dequant_one(u32 type, const u8 *data, u64 i) {
    switch (type) {
        case GGUF_TYPE_F32:     return dequant_f32(data, i);
        case GGUF_TYPE_F16:     return dequant_f16(data, i);
        case GGUF_TYPE_BF16:    return dequant_bf16(data, i);
        case GGUF_TYPE_F64:     return dequant_f64(data, i);
        case GGUF_TYPE_I8:      return dequant_i8(data, i);
        case GGUF_TYPE_I16:     return dequant_i16(data, i);
        case GGUF_TYPE_I32:     return dequant_i32(data, i);
        case GGUF_TYPE_I64:     return dequant_i64(data, i);
        case GGUF_TYPE_Q8_0:    return dequant_q8_0(data, i);
        case GGUF_TYPE_Q8_1:    return dequant_q8_1(data, i);
        case GGUF_TYPE_Q4_0:    return dequant_q4_0(data, i);
        case GGUF_TYPE_Q4_1:    return dequant_q4_1(data, i);
        case GGUF_TYPE_Q5_0:    return dequant_q5_0(data, i);
        case GGUF_TYPE_Q5_1:    return dequant_q5_1(data, i);
        case GGUF_TYPE_Q8_K:    return dequant_q8_k(data, i);
        case GGUF_TYPE_Q6_K:    return dequant_q6_k(data, i);
        case GGUF_TYPE_Q5_K:    return dequant_q5_k(data, i);
        case GGUF_TYPE_Q4_K:    return dequant_q4_k(data, i);
        case GGUF_TYPE_Q3_K:    return dequant_q3_k(data, i);
        case GGUF_TYPE_Q2_K:    return dequant_q2_k(data, i);
        case GGUF_TYPE_IQ2_XXS: return dequant_iq2_xxs(data, i);
        case GGUF_TYPE_IQ2_XS:  return dequant_iq2_xs(data, i);
        case GGUF_TYPE_IQ3_XXS: return dequant_iq3_xxs(data, i);
        case GGUF_TYPE_IQ1_S:   return dequant_iq1_s(data, i);
        case GGUF_TYPE_IQ4_NL:  return dequant_iq4_nl(data, i);
        case GGUF_TYPE_IQ1_M:   return dequant_iq1_m(data, i);
        case GGUF_TYPE_IQ3_S:   return dequant_iq3_s(data, i);
        case GGUF_TYPE_IQ2_S:   return dequant_iq2_s(data, i);
        case GGUF_TYPE_IQ4_XS:  return dequant_iq4_xs(data, i);
        default:                return 0.0f;
    }
}

/* Compile-time twin of dequant_one(): instantiated once per quant
 * type, so each matmul kernel instantiation gets a straight-line
 * per-element decode (no runtime switch in the inner loop). */
template<int TYPE>
__device__ static inline float dequant_one_t(const u8 *data, u64 i) {
    if constexpr (TYPE == GGUF_TYPE_F32)          return dequant_f32(data, i);
    else if constexpr (TYPE == GGUF_TYPE_F16)     return dequant_f16(data, i);
    else if constexpr (TYPE == GGUF_TYPE_BF16)    return dequant_bf16(data, i);
    else if constexpr (TYPE == GGUF_TYPE_F64)     return dequant_f64(data, i);
    else if constexpr (TYPE == GGUF_TYPE_I8)      return dequant_i8(data, i);
    else if constexpr (TYPE == GGUF_TYPE_I16)     return dequant_i16(data, i);
    else if constexpr (TYPE == GGUF_TYPE_I32)     return dequant_i32(data, i);
    else if constexpr (TYPE == GGUF_TYPE_I64)     return dequant_i64(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q8_0)    return dequant_q8_0(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q8_1)    return dequant_q8_1(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q4_0)    return dequant_q4_0(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q4_1)    return dequant_q4_1(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q5_0)    return dequant_q5_0(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q5_1)    return dequant_q5_1(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q8_K)    return dequant_q8_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q6_K)    return dequant_q6_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q5_K)    return dequant_q5_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q4_K)    return dequant_q4_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q3_K)    return dequant_q3_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_Q2_K)    return dequant_q2_k(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ2_XXS) return dequant_iq2_xxs(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ2_XS)  return dequant_iq2_xs(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ3_XXS) return dequant_iq3_xxs(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ1_S)   return dequant_iq1_s(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ4_NL)  return dequant_iq4_nl(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ1_M)   return dequant_iq1_m(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ3_S)   return dequant_iq3_s(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ2_S)   return dequant_iq2_s(data, i);
    else if constexpr (TYPE == GGUF_TYPE_IQ4_XS)  return dequant_iq4_xs(data, i);
    else return 0.0f;
}

/* ================================================================
 * Kernels
 * ================================================================ */

/* Dequantize elements [i0, i0+nb) into out.  data points at the start of
 * the block containing element `start_i` (start_i is block-aligned), so a
 * thread dequantizes relative element (i0 + j) - start_i. */
__global__ void dequant_range_kernel(u32 type, const u8 * __restrict__ data,
                                     u64 start_i, u64 i0, u64 nb,
                                     float * __restrict__ out) {
    u64 idx    = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 j = idx; j < nb; j += stride) {
        out[j] = dequant_one(type, data, (i0 + j) - start_i);
    }
}

/* Embedding-style gather dequant: one output element per thread,
 * out[idx] = dequant(w, ids[p]*base_mul + j*stride) with p = idx/count,
 * j = idx%count.  ids live in device memory (OP_INPUT leaves), so token
 * lookups never round-trip through the host. */
__global__ void dequant_gather_kernel(u32 type, const u8 * __restrict__ w,
                                      const u32 * __restrict__ ids, u32 n_ids,
                                      u32 count, u64 base_mul, u64 stride,
                                      float * __restrict__ out) {
    u64 idx     = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 gstride = (u64)gridDim.x * blockDim.x;
    for (; idx < (u64)n_ids * count; idx += gstride) {
        u32 p = (u32)(idx / count);
        u32 j = (u32)(idx % count);
        out[idx] = dequant_one(type, w, (u64)ids[p] * base_mul + (u64)j * stride);
    }
}

/* Fused dequant + dot: sum_{j=0}^{n-1} w[i0+j] * x[j], one partial sum per
 * block, host-side final reduction. */
__global__ void dequant_dot_kernel(u32 type, const u8 * __restrict__ data,
                                   u64 start_i, u64 i0, u64 n,
                                   const float * __restrict__ x,
                                   float * __restrict__ partial) {
    __shared__ float sh[256];
    int tid = threadIdx.x;
    u64 idx    = (u64)blockIdx.x * blockDim.x + tid;
    u64 stride = (u64)gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (u64 j = idx; j < n; j += stride) {
        sum += dequant_one(type, data, (i0 + j) - start_i) * x[j];
    }
    sh[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sh[0];
}

/* ================================================================
 * Persistent-weight matmul kernels
 *
 * w points at the device copy of the whole tensor; all indices are
 * FLAT element indices (i = r*cols + c / c*rows + r), identical to
 * the scalar reference gguf_dequant().  GGUF quantized tensors have
 * no per-row padding — block boundaries may fall mid-row — so the
 * dequant helpers must derive the block from the flat index, never
 * from a precomputed row pointer.
 * ================================================================ */

/* Non-transposed: y[b*rows + r] = sum_c w[r*cols + c] * x[b*cols + c].
 * One warp per output row; lanes stride c by 32 so each iteration
 * covers exactly one quant block (QK=32 types) — coalesced loads.
 * Grid = (ceil(rows/8), batch); r is warp-uniform so the bounds
 * check exits whole warps (shuffle mask stays full). */
template<int TYPE>
__global__ void matmul_kernel_nontrans(const u8 * __restrict__ w,
                                       const float * __restrict__ x,
                                       float * __restrict__ y,
                                       u64 rows, u64 cols, u64 batch) {
    u64 r = (u64)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float *xr = x + (u64)blockIdx.y * cols;
    float sum = 0.0f;
    for (u64 c = threadIdx.x & 31; c < cols; c += 32)
        sum += dequant_one_t<TYPE>(w, r * cols + c) * xr[c];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) y[(u64)blockIdx.y * rows + r] = sum;
}

/* Transposed: y[b*rows + idx] = sum_c w[c*rows + idx] * x[b*cols + c].
 * One thread per output element; 256 threads cover 256 outputs, so per
 * c the 32 lanes of a warp read the same quant block (QK=32 types:
 * block headers broadcast, elements gathered within the block). */
template<int TYPE>
__global__ void matmul_kernel_trans(const u8 * __restrict__ w,
                                    const float * __restrict__ x,
                                    float * __restrict__ y,
                                    u64 rows, u64 cols, u64 batch) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;
    const float *xr = x + (u64)blockIdx.y * cols;
    float sum = 0.0f;
    for (u64 c = 0; c < cols; c++)
        sum += dequant_one_t<TYPE>(w, c * rows + idx) * xr[c];
    y[(u64)blockIdx.y * rows + idx] = sum;
}

/* ---- Q8_0 int8 dot product -------------------------------------
 * Decode uses a bandwidth-bound GEMV.  The activation row is quantized
 * to q8 once per matmul into persistent device scratch, then several
 * warps cooperate on one output row.  Each lane owns four consecutive
 * weights, so one __dp4a does four MACs and a warp covers four
 * 32-element quant blocks (128 elements) per iteration.  Splitting K
 * across warps gives the memory pipeline more independent streams than
 * the one-warp-per-row kernel below.
 *
 * The older shared-memory kernel is kept as the small-batch / fallback
 * path: it quantizes the activation per CUDA block and runs one warp
 * per row.  It requires cols % 128 == 0 and cols + cols/8 bytes of
 * shared memory to fit the 48 KB budget.  __dp4a needs compute
 * capability 6.1+.
 */
#define GPU_DP4A_SMEM_MAX_BYTES (48u * 1024u)

/* ---- Q8_0 multi-warp GEMV (batch == 1) ------------------------- */

#define GPU_Q8_MMVQ_WARPS   4u
#define GPU_Q8_MMVQ_THREADS (GPU_Q8_MMVQ_WARPS * 32u)
#define GPU_Q8_BLOCK_BYTES  34u
#define GPU_Q8_BLOCK_ELEMS  32u

/* Quantize one f32 activation row to Q8_0.  One warp owns one 32-element
 * block; the warp-wide max is an all-reduce because every lane needs the
 * same scale to write its quantized byte. */
__global__ void quantize_q8_0_kernel(const float *__restrict__ x,
                                     i8 *__restrict__ qs,
                                     float *__restrict__ ds,
                                     u32 nblk) {
    const u32 lane = threadIdx.x & 31u;
    const u32 bi   = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (bi >= nblk) return;

    const float v = x[(u64)bi * GPU_Q8_BLOCK_ELEMS + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    qs[(u64)bi * GPU_Q8_BLOCK_ELEMS + lane] = (i8)__float2int_rn(v * id);
    if (lane == 0) ds[bi] = d;
}

/* Dot product of one Q8_0 weight block against the pre-quantized
 * activation block.  `eo` selects the lane's four elements. */
__device__ static inline float q8_0_mmvq_block(const u8 *__restrict__ w,
                                                const i8 *__restrict__ xq,
                                                const float *__restrict__ xd,
                                                u64 blk0, u32 b, u32 eo) {
    const u8 *blk = w + (blk0 + b) * GPU_Q8_BLOCK_BYTES;
    const int wq  = (int)ld_u32(blk + 2 + eo);
    const int xq4 = *(const int *)(xq + (u64)b * GPU_Q8_BLOCK_ELEMS + eo);
    const float d = f16_to_f32(ld_u16(blk)) * xd[b];
    return (float)__dp4a(wq, xq4, 0) * d;
}

/* batch == 1: four warps split K for one output row.  Each warp walks
 * every fourth group of four blocks; two accumulators hide the dp4a ->
 * float-FMA dependency chain. */
__global__ void matmul_kernel_q8_0_mmvq(const u8 *__restrict__ w,
                                        const i8 *__restrict__ xq,
                                        const float *__restrict__ xd,
                                        float *__restrict__ y,
                                        u64 rows, u64 cols) {
    __shared__ float warp_sum[GPU_Q8_MMVQ_WARPS];

    const u32 lane = threadIdx.x & 31u;
    const u32 warp = threadIdx.x >> 5;
    const u32 sub  = lane >> 3;           /* which of the four blocks  */
    const u32 eo   = 4u * (lane & 7u);    /* four-element lane offset  */
    const u32 nblk = (u32)(cols >> 5);
    const u32 step = GPU_Q8_MMVQ_WARPS * 4u;

    for (u64 r = blockIdx.x; r < rows; r += gridDim.x) {
        const u64 blk0 = (r * cols) >> 5;
        float sum0 = 0.0f, sum1 = 0.0f;

        u32 b = warp * 4u + sub;
        for (; b + step < nblk; b += 2u * step) {
            sum0 += q8_0_mmvq_block(w, xq, xd, blk0, b, eo);
            sum1 += q8_0_mmvq_block(w, xq, xd, blk0, b + step, eo);
        }
        for (; b < nblk; b += step)
            sum0 += q8_0_mmvq_block(w, xq, xd, blk0, b, eo);

        float sum = sum0 + sum1;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) warp_sum[warp] = sum;
        __syncthreads();

        if (threadIdx.x == 0) {
            float total = warp_sum[0];
            #pragma unroll
            for (u32 i = 1; i < GPU_Q8_MMVQ_WARPS; i++)
                total += warp_sum[i];
            y[r] = total;
        }
        __syncthreads();
    }
}

/* Persistent activation-quantization scratch for the decode and
 * prefill paths. */
static i8    *g_q8_x = NULL;
static float *g_q8_d = NULL;
static u64    g_q8_x_cap = 0;
static u64    g_q8_d_cap = 0;

static bool q8_0_scratch_reserve(u64 x_elems, u64 d_elems) {
    if (x_elems > g_q8_x_cap) {
        if (g_q8_x) CHECK(cudaFree(g_q8_x));
        CHECK(cudaMalloc((void **)&g_q8_x, x_elems * sizeof(i8)));
        g_q8_x_cap = x_elems;
    }
    if (d_elems > g_q8_d_cap) {
        if (g_q8_d) CHECK(cudaFree(g_q8_d));
        CHECK(cudaMalloc((void **)&g_q8_d, d_elems * sizeof(float)));
        g_q8_d_cap = d_elems;
    }
    return g_q8_x && g_q8_d;
}

static bool q8_0_mmvq_launch(const u8 *w, const float *x, float *y,
                             u64 rows, u64 cols, u64 batch, bool trans) {
    if (trans || batch != 1 || rows == 0 || cols == 0 || (cols % GPU_Q8_BLOCK_ELEMS) != 0)
        return false;

    const u64 nblk = cols / GPU_Q8_BLOCK_ELEMS;
    if (!q8_0_scratch_reserve(cols, nblk))
        return false;

    const unsigned nthreads = 256;
    const unsigned nblocks  = (unsigned)((nblk + 7) / 8); /* 8 warps/block */
    quantize_q8_0_kernel<<<nblocks, nthreads>>>(x, g_q8_x, g_q8_d, (u32)nblk);
    CHECK(cudaGetLastError());

    matmul_kernel_q8_0_mmvq<<<(unsigned)rows, GPU_Q8_MMVQ_THREADS>>>(
        w, g_q8_x, g_q8_d, y, rows, cols);
    CHECK(cudaGetLastError());
    return true;
}

__global__ void matmul_kernel_q8_0_dp4a(const u8 *__restrict__ w,
                                        const float *__restrict__ x,
                                        float *__restrict__ y,
                                        u64 rows, u64 cols, u64 batch) {
    extern __shared__ u8 smem_q8[];
    const u32 nblk = (u32)(cols / 32);
    u8    *sxq = smem_q8;                        /* nblk * 32 int8      */
    float *sxd = (float *)(smem_q8 + cols);      /* nblk activation d   */
    const float *xr = x + (u64)blockIdx.y * cols;

    /* Quantize the activation row: one thread per 32-element block. */
    for (u32 bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const float *xb = xr + (u64)bi * 32;
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(xb[k]));
        float d  = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        sxd[bi] = d;
        i8 *qb = (i8 *)(sxq + bi * 32);
        #pragma unroll
        for (int k = 0; k < 32; k++)
            qb[k] = (i8)__float2int_rn(xb[k] * id);
    }
    __syncthreads();

    const u32 lane = threadIdx.x & 31u;
    const u32 sub  = lane >> 3;           /* which of the four blocks  */
    const u32 eo   = 4u * (lane & 7u);    /* four-element lane offset  */
    u64 r = (u64)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const u64 blk0 = (r * cols) / 32;
    float sum = 0.0f;
    for (u64 b = 0; b < (u64)nblk; b += 4) {
        const u64 bb  = b + sub;
        const u8 *blk = w + (blk0 + bb) * 34;
        int wq = (int)ld_u32(blk + 2 + eo);
        int xq = *(const int *)(sxq + bb * 32 + eo);
        float d = f16_to_f32(ld_u16(blk));
        sum += (float)__dp4a(wq, xq, 0) * d * sxd[bb];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) y[(u64)blockIdx.y * rows + r] = sum;
    (void)batch;
}

/* ---- Q8_0 tiled prefill GEMM -----------------------------------
 * For batch >= 8, stage a weight tile and an activation tile in shared
 * memory and reuse each weight tile across 64 batch rows.  The old
 * per-batch-row GEMV rescanned the full weight matrix once per token,
 * so prefill traffic scaled with batch; this kernel reads each weight
 * tile once per 64-token batch tile instead. */
#define GPU_Q8_GEMM_BM 64
#define GPU_Q8_GEMM_BN 64
#define GPU_Q8_GEMM_THREADS 256
#define GPU_Q8_GEMM_STRIDE 36
#define GPU_Q8_GEMM_MIN_BATCH 8

__global__ void matmul_kernel_q8_0_gemm(const u8 *__restrict__ w,
                                        const i8 *__restrict__ xq,
                                        const float *__restrict__ xd,
                                        float *__restrict__ y,
                                        u64 rows, u64 cols, u64 batch) {
    __shared__ __align__(16) i8 sw[GPU_Q8_GEMM_BM][GPU_Q8_GEMM_STRIDE];
    __shared__ __align__(16) i8 sx[GPU_Q8_GEMM_BN][GPU_Q8_GEMM_STRIDE];
    __shared__ float swd[GPU_Q8_GEMM_BM];
    __shared__ float sxd[GPU_Q8_GEMM_BN];

    const u32 tid  = threadIdx.x;
    const u64 row0 = (u64)blockIdx.x * GPU_Q8_GEMM_BM;
    const u64 bat0 = (u64)blockIdx.y * GPU_Q8_GEMM_BN;
    const u64 nblk = cols / GPU_Q8_BLOCK_ELEMS;

    const u32 tm = tid >> 4;
    const u32 tn = tid & 15u;
    const u64 mbase = row0 + (u64)tm * 4u;
    const u64 nbase = bat0 + (u64)tn * 4u;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    const u32 wr = tid >> 2;
    const u32 wo = (tid & 3u) * 8u;
    const u64 wrow = row0 + wr;
    const u64 arow = bat0 + wr;

    for (u64 kb = 0; kb < nblk; kb++) {
        if (wrow < rows) {
            const u8 *blk = w + (wrow * nblk + kb) * GPU_Q8_BLOCK_BYTES;
            if (wo == 0) swd[wr] = f16_to_f32(ld_u16(blk));
            u32 *dst = (u32 *)(sw[wr]);
            dst[wo >> 2]      = ld_u32(blk + 2 + wo);
            dst[(wo >> 2) + 1] = ld_u32(blk + 2 + wo + 4);
        } else {
            if (wo == 0) swd[wr] = 0.0f;
            u32 *dst = (u32 *)(sw[wr]);
            dst[wo >> 2]       = 0;
            dst[(wo >> 2) + 1] = 0;
        }

        if (arow < batch) {
            const u8 *src = (const u8 *)(xq + arow * cols +
                                         kb * GPU_Q8_BLOCK_ELEMS);
            if (wo == 0) sxd[wr] = xd[arow * nblk + kb];
            u32 *dst = (u32 *)(sx[wr]);
            dst[wo >> 2]       = ld_u32(src + wo);
            dst[(wo >> 2) + 1] = ld_u32(src + wo + 4);
        } else {
            if (wo == 0) sxd[wr] = 0.0f;
            u32 *dst = (u32 *)(sx[wr]);
            dst[wo >> 2]       = 0;
            dst[(wo >> 2) + 1] = 0;
        }
        __syncthreads();

        int ia[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                ia[i][j] = 0;

        #pragma unroll
        for (u32 e = 0; e < GPU_Q8_BLOCK_ELEMS; e += 4) {
            int wv[4], xv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                wv[i] = *(const int *)(sw[tm * 4 + i] + e);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                xv[j] = *(const int *)(sx[tn * 4 + j] + e);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    ia[i][j] = __dp4a(wv[i], xv[j], ia[i][j]);
        }

        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] += (float)ia[i][j] *
                             swd[tm * 4 + i] * sxd[tn * 4 + j];

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u64 m = mbase + (u64)i;
            u64 n = nbase + (u64)j;
            if (m < rows && n < batch)
                y[n * rows + m] = acc[i][j];
        }
}

static bool q8_0_gemm_launch(const u8 *w, const float *x, float *y,
                             u64 rows, u64 cols, u64 batch, bool trans) {
    if (trans || batch < GPU_Q8_GEMM_MIN_BATCH || rows == 0 || cols == 0 ||
        (cols % GPU_Q8_BLOCK_ELEMS) != 0)
        return false;

    const u64 nblk = cols / GPU_Q8_BLOCK_ELEMS;
    const u64 nblk_total = batch * nblk;
    if (nblk_total > 0xFFFFFFFFull)
        return false;
    if (!q8_0_scratch_reserve(batch * cols, nblk_total))
        return false;

    const unsigned qthreads = 256;
    const unsigned qblocks  = (unsigned)((nblk_total + 7) / 8);
    quantize_q8_0_kernel<<<qblocks, qthreads>>>(x, g_q8_x, g_q8_d,
                                                (u32)nblk_total);
    CHECK(cudaGetLastError());

    dim3 grid((unsigned)((rows + GPU_Q8_GEMM_BM - 1) / GPU_Q8_GEMM_BM),
              (unsigned)((batch + GPU_Q8_GEMM_BN - 1) / GPU_Q8_GEMM_BN));
    matmul_kernel_q8_0_gemm<<<grid, GPU_Q8_GEMM_THREADS>>>(
        w, g_q8_x, g_q8_d, y, rows, cols, batch);
    CHECK(cudaGetLastError());
    return true;
}

/* ---- Q8_0 INT8 tensor-core GEMM --------------------------------
 * Each block computes a 64x64 output tile with 16 warps, one
 * 16x16 WMMA tile each.  The batch dimension is grid.x so the batch
 * tiles for one row tile run consecutively and share the same weight
 * stream through L2.  Two m16n16k16 s8 MMAs cover one Q8_0 block
 * (K = 32); the int32 result is rescaled by d_weight * d_activation
 * per block before it joins the float accumulator. */
#define GPU_Q8_TC_BM 64
#define GPU_Q8_TC_BN 64
#define GPU_Q8_TC_THREADS 512
#define GPU_Q8_TC_MIN_BATCH 16

__global__ void matmul_kernel_q8_0_tc(const u8 *__restrict__ w,
                                      const i8 *__restrict__ xq,
                                      const float *__restrict__ xd,
                                      float *__restrict__ y,
                                      u64 rows, u64 cols, u64 batch) {
    __shared__ __align__(16) i8 sA[GPU_Q8_TC_BM][32];
    __shared__ __align__(16) i8 sB[GPU_Q8_TC_BN][32];
    __shared__ float sdw[GPU_Q8_TC_BM];
    __shared__ float sdx[GPU_Q8_TC_BN];

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31;
    const u32 wm   = warp & 3;
    const u32 wn   = warp >> 2;
    const u64 row0 = (u64)blockIdx.y * GPU_Q8_TC_BM;
    const u64 bat0 = (u64)blockIdx.x * GPU_Q8_TC_BN;
    const u64 nblk = cols / 32;

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.0f;

    for (u64 kb = 0; kb < nblk; kb++) {
        {
            const u32 m = tid >> 3;
            const u32 q = tid & 7;
            const u64 r = row0 + m;
            u32 v = 0;
            if (r < rows) {
                const u8 *blk = w + (r * nblk + kb) * 34;
                v = ld_u32(blk + 2 + q * 4);
            }
            ((u32 *)sA[m])[q] = v;
        }
        {
            const u32 n = tid >> 3;
            const u32 q = tid & 7;
            const u64 bn = bat0 + n;
            u32 v = 0;
            if (bn < batch)
                v = *(const u32 *)(xq + bn * cols + kb * 32 + q * 4);
            ((u32 *)sB[n])[q] = v;
        }
        if (tid < GPU_Q8_TC_BM) {
            const u64 r = row0 + tid;
            sdw[tid] = (r < rows)
                     ? f16_to_f32(ld_u16(w + (r * nblk + kb) * 34))
                     : 0.0f;
        } else if (tid < GPU_Q8_TC_BM + GPU_Q8_TC_BN) {
            const u32 n = tid - GPU_Q8_TC_BM;
            const u64 bn = bat0 + n;
            sdx[n] = (bn < batch) ? xd[bn * nblk + kb] : 0.0f;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char,
                       wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char,
                       wmma::col_major> b0, b1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> cf;

        wmma::fill_fragment(cf, 0);
        wmma::load_matrix_sync(a0, &sA[wm * 16][0], 32);
        wmma::load_matrix_sync(a1, &sA[wm * 16][16], 32);
        wmma::load_matrix_sync(b0, &sB[wn * 16][0], 32);
        wmma::load_matrix_sync(b1, &sB[wn * 16][16], 32);
        wmma::mma_sync(cf, a0, b0, cf, false);
        wmma::mma_sync(cf, a1, b1, cf, false);

        const int grp = (int)(lane >> 2);
        const int tig = (int)(lane & 3);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int rm = grp + ((j & 2) ? 8 : 0);
            const int rn = tig * 2 + (j & 1) + ((j & 4) ? 8 : 0);
            acc[j] += (float)cf.x[j] * sdw[wm * 16 + rm] * sdx[wn * 16 + rn];
        }
        __syncthreads();
    }

    const int grp = (int)(lane >> 2);
    const int tig = (int)(lane & 3);
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int rm = grp + ((j & 2) ? 8 : 0);
        const int rn = tig * 2 + (j & 1) + ((j & 4) ? 8 : 0);
        const u64 gm = row0 + wm * 16 + (u64)rm;
        const u64 gn = bat0 + wn * 16 + (u64)rn;
        if (gm < rows && gn < batch)
            y[gn * rows + gm] = acc[j];
    }
}

static bool q8_0_tc_gemm_launch(const u8 *w, const float *x, float *y,
                                u64 rows, u64 cols, u64 batch, bool trans) {
    if (trans || batch < GPU_Q8_TC_MIN_BATCH || rows == 0 || cols == 0 ||
        (cols % GPU_Q8_BLOCK_ELEMS) != 0)
        return false;

    static int tc_ok = -1;
    if (tc_ok < 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
            tc_ok = (prop.major > 7 || (prop.major == 7 && prop.minor >= 5));
        else {
            (void)cudaGetLastError();
            tc_ok = 0;
        }
    }
    if (!tc_ok) return false;

    const u64 nblk = cols / GPU_Q8_BLOCK_ELEMS;
    const u64 nblk_total = batch * nblk;
    if (nblk_total > 0xFFFFFFFFull)
        return false;
    if (!q8_0_scratch_reserve(batch * cols, nblk_total))
        return false;

    const unsigned qthreads = 256;
    const unsigned qblocks  = (unsigned)((nblk_total + 7) / 8);
    quantize_q8_0_kernel<<<qblocks, qthreads>>>(x, g_q8_x, g_q8_d,
                                                (u32)nblk_total);
    CHECK(cudaGetLastError());

    dim3 grid((unsigned)((batch + GPU_Q8_TC_BN - 1) / GPU_Q8_TC_BN),
              (unsigned)((rows + GPU_Q8_TC_BM - 1) / GPU_Q8_TC_BM));
    matmul_kernel_q8_0_tc<<<grid, GPU_Q8_TC_THREADS>>>(
        w, g_q8_x, g_q8_d, y, rows, cols, batch);
    CHECK(cudaGetLastError());
    return true;
}

/* ---- Generic tiled GEMM ----------------------------------------
 * Type-generic prefill path for every quant format except the
 * specialised Q8_0 int8 kernel above.  A block stages a dequantised
 * weight tile and an activation tile in shared memory, then reuses
 * the weight tile across GPU_TILED_GEMM_BN batch rows.  Without this,
 * every non-Q8_0 matmul rescanned the full weight matrix once per
 * batch row during prefill. */
#define GPU_TILED_GEMM_BM 64
#define GPU_TILED_GEMM_BN 64
#define GPU_TILED_GEMM_BK 32
#define GPU_TILED_GEMM_LD (GPU_TILED_GEMM_BK + 1)
#define GPU_TILED_GEMM_THREADS 256
#define GPU_TILED_GEMM_MIN_BATCH 16

template<int TYPE>
__global__ void matmul_kernel_tiled(const u8 *__restrict__ w,
                                    const float *__restrict__ x,
                                    float *__restrict__ y,
                                    u64 rows, u64 cols, u64 batch,
                                    bool trans) {
    __shared__ __align__(16) float sw[GPU_TILED_GEMM_BM][GPU_TILED_GEMM_LD];
    __shared__ __align__(16) float sx[GPU_TILED_GEMM_BN][GPU_TILED_GEMM_LD];

    const u32 tid  = threadIdx.x;
    const u64 row0 = (u64)blockIdx.x * GPU_TILED_GEMM_BM;
    const u64 bat0 = (u64)blockIdx.y * GPU_TILED_GEMM_BN;

    const u32 tm = tid >> 4;
    const u32 tn = tid & 15u;
    const u64 mbase = row0 + (u64)tm * 4u;
    const u64 nbase = bat0 + (u64)tn * 4u;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (u64 k0 = 0; k0 < cols; k0 += GPU_TILED_GEMM_BK) {
        for (u32 t = tid; t < GPU_TILED_GEMM_BM * GPU_TILED_GEMM_BK;
             t += GPU_TILED_GEMM_THREADS) {
            const u32 m  = t / GPU_TILED_GEMM_BK;
            const u32 kk = t & (GPU_TILED_GEMM_BK - 1);
            const u64 r  = row0 + m;
            const u64 k  = k0 + kk;
            if (r < rows && k < cols) {
                const u64 idx = trans ? (k * rows + r) : (r * cols + k);
                sw[m][kk] = dequant_one_t<TYPE>(w, idx);
            } else {
                sw[m][kk] = 0.0f;
            }
        }

        for (u32 t = tid; t < GPU_TILED_GEMM_BN * GPU_TILED_GEMM_BK;
             t += GPU_TILED_GEMM_THREADS) {
            const u32 n  = t / GPU_TILED_GEMM_BK;
            const u32 kk = t & (GPU_TILED_GEMM_BK - 1);
            const u64 nb = bat0 + n;
            const u64 k  = k0 + kk;
            sx[n][kk] = (nb < batch && k < cols)
                      ? x[nb * cols + k] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < GPU_TILED_GEMM_BK; kk++) {
            float wv[4], xv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                wv[i] = sw[tm * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; j++)
                xv[j] = sx[tn * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = fmaf(wv[i], xv[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u64 m = mbase + (u64)i;
            u64 n = nbase + (u64)j;
            if (m < rows && n < batch)
                y[n * rows + m] = acc[i][j];
        }
}

template<int TYPE>
static bool tiled_gemm_launch(const u8 *w, const float *x, float *y,
                              u64 rows, u64 cols, u64 batch, bool trans) {
    if (batch < GPU_TILED_GEMM_MIN_BATCH || rows == 0 || cols == 0)
        return false;

    dim3 grid((unsigned)((rows + GPU_TILED_GEMM_BM - 1) / GPU_TILED_GEMM_BM),
              (unsigned)((batch + GPU_TILED_GEMM_BN - 1) / GPU_TILED_GEMM_BN));
    matmul_kernel_tiled<TYPE><<<grid, GPU_TILED_GEMM_THREADS>>>(
        w, x, y, rows, cols, batch, trans);
    CHECK(cudaGetLastError());
    return true;
}

/* ================================================================
 * Host-side plumbing
 * ================================================================ */

#define GPU_THREADS   256
#define GPU_MAX_BLOCKS 65535u

static int g_tables_loaded = 0;

int gpu_available(void) {
    static int cached = -1; /* memoized: checked on every matmul call */
    if (cached >= 0) return cached;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { cached = 0; return 0; }
    if (count <= 0) { cached = 0; return 0; }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { cached = 0; return 0; }
    cached = 1;
    return 1;
}

void gpu_mem_info(size_t *free_bytes, size_t *total_bytes) {
    if (free_bytes)  *free_bytes  = 0;
    if (total_bytes) *total_bytes = 0;
    if (!gpu_available()) return;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
        if (free_bytes)  *free_bytes  = f;
        if (total_bytes) *total_bytes = t;
    } else {
        (void)cudaGetLastError();
    }
}

static void gpu_load_tables(void) {
    if (g_tables_loaded) return;
    CHECK(cudaMemcpyToSymbol(d_iq2_xxs_grid,  iq2_xxs_grid,  IQ2_XXS_SIZE * sizeof(float), 0, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_iq2_xs_grid,   iq2_xs_grid,   IQ2_XS_SIZE  * sizeof(float), 0, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_iq3_xxs_grid,  iq3_xxs_grid,  IQ3_XXS_SIZE * sizeof(float), 0, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_iq1_s_grid,    iq1_s_grid,    IQ1_S_SIZE   * sizeof(float), 0, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_iq4_nl_values, iq4_nl_values, IQ4_NL_SIZE  * sizeof(float), 0, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_iq3_s_grid,    iq3_s_grid,    IQ3_S_SIZE   * sizeof(float), 0, cudaMemcpyHostToDevice));
    g_tables_loaded = 1;
}

/* Block geometry per GGUF type — must match the gguf_types[] table in core.c. */
static int gpu_geom(u32 type, u64 *block_elems, u64 *block_bytes) {
    switch (type) {
        case GGUF_TYPE_F32:     *block_elems = 1;   *block_bytes = 4;   return 0;
        case GGUF_TYPE_F16:     *block_elems = 1;   *block_bytes = 2;   return 0;
        case GGUF_TYPE_BF16:    *block_elems = 1;   *block_bytes = 2;   return 0;
        case GGUF_TYPE_F64:     *block_elems = 1;   *block_bytes = 8;   return 0;
        case GGUF_TYPE_I8:      *block_elems = 1;   *block_bytes = 1;   return 0;
        case GGUF_TYPE_I16:     *block_elems = 1;   *block_bytes = 2;   return 0;
        case GGUF_TYPE_I32:     *block_elems = 1;   *block_bytes = 4;   return 0;
        case GGUF_TYPE_I64:     *block_elems = 1;   *block_bytes = 8;   return 0;
        case GGUF_TYPE_Q4_0:    *block_elems = 32;  *block_bytes = 18;  return 0;
        case GGUF_TYPE_Q4_1:    *block_elems = 32;  *block_bytes = 20;  return 0;
        case GGUF_TYPE_Q5_0:    *block_elems = 32;  *block_bytes = 22;  return 0;
        case GGUF_TYPE_Q5_1:    *block_elems = 32;  *block_bytes = 24;  return 0;
        case GGUF_TYPE_Q8_0:    *block_elems = 32;  *block_bytes = 34;  return 0;
        case GGUF_TYPE_Q8_1:    *block_elems = 32;  *block_bytes = 40;  return 0;
        case GGUF_TYPE_Q2_K:    *block_elems = 256; *block_bytes = 84;  return 0;
        case GGUF_TYPE_Q3_K:    *block_elems = 256; *block_bytes = 110; return 0;
        case GGUF_TYPE_Q4_K:    *block_elems = 256; *block_bytes = 144; return 0;
        case GGUF_TYPE_Q5_K:    *block_elems = 256; *block_bytes = 176; return 0;
        case GGUF_TYPE_Q6_K:    *block_elems = 256; *block_bytes = 210; return 0;
        case GGUF_TYPE_Q8_K:    *block_elems = 256; *block_bytes = 292; return 0;
        case GGUF_TYPE_IQ2_XXS: *block_elems = 256; *block_bytes = 66;  return 0;
        case GGUF_TYPE_IQ2_XS:  *block_elems = 256; *block_bytes = 74;  return 0;
        case GGUF_TYPE_IQ3_XXS: *block_elems = 256; *block_bytes = 98;  return 0;
        case GGUF_TYPE_IQ1_S:   *block_elems = 256; *block_bytes = 110; return 0;
        case GGUF_TYPE_IQ4_NL:  *block_elems = 32;  *block_bytes = 18;  return 0;
        case GGUF_TYPE_IQ3_S:   *block_elems = 256; *block_bytes = 110; return 0;
        case GGUF_TYPE_IQ2_S:   *block_elems = 256; *block_bytes = 82;  return 0;
        case GGUF_TYPE_IQ4_XS:  *block_elems = 256; *block_bytes = 136; return 0;
        case GGUF_TYPE_IQ1_M:   *block_elems = 256; *block_bytes = 56;  return 0;
        default: return -1;
    }
}

static inline unsigned gpu_block_count(u64 n) {
    u64 want = (n + GPU_THREADS - 1) / GPU_THREADS;
    return (unsigned)(want < GPU_MAX_BLOCKS ? want : GPU_MAX_BLOCKS);
}

/* Scalar CPU fallbacks — used when CUDA is unavailable or a type is
 * unsupported, so callers never need a separate error path. */
static void scalar_dequant_range(TensorInfo *ti,
                                 u64 i0, u64 nb, float *out) {
    for (u64 j = 0; j < nb; j++)
        out[j] = gguf_dequant(ti, i0 + j);
}

static float scalar_dot(TensorInfo *ti,
                        u64 i, u64 n, const float *x) {
    double sum = 0.0;
    for (u64 j = 0; j < n; j++)
        sum += (double)gguf_dequant(ti, i + j) * (double)x[j];
    return (float)sum;
}

int gpu_dequant_batch(TensorInfo *ti, u64 i0, u64 nb, float *out) {
    if (!ti || !ti->data || !out || nb == 0) return 0;
    if (i0 + nb > ti->n_element) return -1;

    if (!gpu_available()) {
        scalar_dequant_range(ti, i0, nb, out);
        return 0;
    }
    gpu_load_tables();

    u64 be, bb;
    if (gpu_geom(ti->type, &be, &bb) != 0) {
        scalar_dequant_range(ti, i0, nb, out);
        return 0;
    }

    u64 start_i   = (i0 / be) * be;
    u64 end_i     = i0 + nb;
    u64 n_blocks  = (end_i - start_i + be - 1) / be;
    u64 bytes     = n_blocks * bb;
    const u8 *src = (const u8 *)ti->data + (start_i / be) * bb;
    /* Copy through the tensor's declared end, not just the decoded
     * blocks: some IQ decoders read a few bytes past the last block
     * (block-relative offsets spilling beyond the block end), so the
     * device buffer must include the tensor's tail to keep those reads
     * deterministic.  The unit-test tensors carry a padding tail inside
     * ti->bytes; production tensors have ti->bytes == n_blocks*bb, so
     * this is a no-op there. */
    bytes = ti->bytes - (start_i / be) * bb;

    u8  *d_data = NULL;
    float *d_out = NULL;
    CHECK(cudaMalloc(&d_data, bytes));
    CHECK(cudaMalloc(&d_out, nb * sizeof(float)));
    CHECK(cudaMemcpy(d_data, src, bytes, cudaMemcpyHostToDevice));

    unsigned blocks = gpu_block_count(nb);
    dequant_range_kernel<<<blocks, GPU_THREADS>>>(ti->type, d_data, start_i, i0, nb, d_out);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(out, d_out, nb * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_out);
    cudaFree(d_data);
    return 0;
}

int gpu_dequant_tensor(TensorInfo *ti, float *out) {
    return gpu_dequant_batch(ti, 0, ti->n_element, out);
}

float gpu_dot_batch(TensorInfo *ti, u64 i, u64 n, const float *x) {
    if (!ti || !ti->data || !x || n == 0) return 0.0f;
    if (i + n > ti->n_element) return 0.0f;

    if (!gpu_available())
        return scalar_dot(ti, i, n, x);
    gpu_load_tables();

    u64 be, bb;
    if (gpu_geom(ti->type, &be, &bb) != 0)
        return scalar_dot(ti, i, n, x);

    u64 start_i   = (i / be) * be;
    u64 end_i     = i + n;
    u64 n_blocks  = (end_i - start_i + be - 1) / be;
    u64 bytes     = n_blocks * bb;
    const u8 *src = (const u8 *)ti->data + (start_i / be) * bb;

    unsigned blocks = gpu_block_count(n);
    u8   *d_data    = NULL;
    float *d_x      = NULL;
    float *d_partial = NULL;
    CHECK(cudaMalloc(&d_data, bytes));
    CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CHECK(cudaMalloc(&d_partial, blocks * sizeof(float)));
    CHECK(cudaMemcpy(d_data, src, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice));

    dequant_dot_kernel<<<blocks, GPU_THREADS>>>(ti->type, d_data, start_i, i, n, d_x, d_partial);
    CHECK(cudaGetLastError());

    float *partial = (float *)malloc(blocks * sizeof(float));
    if (!partial) { cudaFree(d_partial); cudaFree(d_x); cudaFree(d_data); return 0.0f; }
    CHECK(cudaMemcpy(partial, d_partial, blocks * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_partial);
    cudaFree(d_x);
    cudaFree(d_data);

    double sum = 0.0;
    for (unsigned b = 0; b < blocks; b++)
        sum += (double)partial[b];
    free(partial);
    return (float)sum;
}

/* ================================================================
 * Persistent-weight matmul backend
 * ================================================================ */

/* Host-side dispatch: one kernel instantiation per quant type, so the
 * device-side switch is compiled away.  Table indexed by GGUF type
 * value; NULL slots (type 4/5 don't exist) mean "fall back to CPU". */
typedef void (*matmul_launch_fn)(const u8 *w, const float *x, float *y,
                                 u64 rows, u64 cols, u64 batch, bool trans);

template<int TYPE>
static void matmul_launch(const u8 *w, const float *x, float *y,
                          u64 rows, u64 cols, u64 batch, bool trans) {
    if constexpr (TYPE == GGUF_TYPE_Q8_0) {
        /* Decode: pre-quantize the activation once, then let four warps
         * cooperate on each output row.  This is the hot path for the
         * Qwen3.5 / Qwen2.5 Q8_0 models. */
        if (q8_0_mmvq_launch(w, x, y, rows, cols, batch, trans))
            return;

        if (q8_0_tc_gemm_launch(w, x, y, rows, cols, batch, trans))
            return;

        if (q8_0_gemm_launch(w, x, y, rows, cols, batch, trans))
            return;

        /* Small batches / fallback shapes: quantize the activation to q8
         * in shared memory and run the weight dot as packed int8 MACs.
         * cols % 128 keeps the four-block warp step in bounds. */
        const size_t q8_smem = (size_t)cols + (size_t)(cols / 32) * sizeof(float);
        if (!trans && cols % 128 == 0 && q8_smem <= GPU_DP4A_SMEM_MAX_BYTES) {
            dim3 grid((unsigned)((rows + 7) / 8), (unsigned)batch);
            matmul_kernel_q8_0_dp4a<<<grid, 256, q8_smem>>>(
                w, x, y, rows, cols, batch);
            CHECK(cudaGetLastError());
            return;
        }
    }

    if (tiled_gemm_launch<TYPE>(w, x, y, rows, cols, batch, trans))
        return;

    if constexpr (TYPE == GGUF_TYPE_IQ4_NL) {
        if (!trans && cols % 32 == 0) {
            u64 groups = (rows + 31) / 32;   /* 8 warps * 4 rows */
            dim3 grid((unsigned)(groups < GPU_MAX_BLOCKS ? groups : GPU_MAX_BLOCKS),
                      (unsigned)batch);
            gemv_iq4_nl_kernel<<<grid, 256>>>(w, x, y, rows, cols);
            CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (TYPE == GGUF_TYPE_Q4_K || TYPE == GGUF_TYPE_Q5_K ||
                  TYPE == GGUF_TYPE_Q6_K) {
        /* Quantise each activation row once, then run packed int8 MACs.
         * K-quant blocks are 256 elements, so cols must be block-aligned
         * or a block would straddle rows.  The transposed orientation
         * gathers columns, so it keeps the generic kernel. */
        if (!trans && cols % 256 == 0) {
            gpu_kquant_dp4a<TYPE>(w, x, y, rows, cols, batch);
            return;
        }
    }
    /* Fast path — one warp per output row, with each quant block's
     * header decoded once per lane instead of once per element.  Used
     * only when the activation row exceeds the shared-memory budget.
     * Only the non-transposed orientation has that layout, and it needs
     * cols % QK == 0 so no block straddles a row.  Everything else
     * falls through to the per-element kernels below.
     *
     * Q8_0 is excluded: its EPT is 1, so the per-lane header hoist buys
     * nothing, and the grid-stride loop plus BlkS plumbing make this
     * kernel measurably slower than the plain per-element kernel
     * (~80 GB/s vs ~185 GB/s on a RTX 3060). */
    if constexpr (QT<TYPE>::QK > 0 && TYPE != GGUF_TYPE_Q8_0) {
        if (!trans && cols % (u64)QT<TYPE>::QK == 0) {
            u64 want = (rows + 7) / 8;   /* 8 warps per block */
            dim3 grid((unsigned)(want < GPU_MAX_BLOCKS ? want : GPU_MAX_BLOCKS),
                      (unsigned)batch);
            gemv_block_kernel<TYPE><<<grid, 256>>>(w, x, y, rows, cols);
            CHECK(cudaGetLastError());
            return;
        }
    }
    dim3 block(256);
    dim3 grid(trans ? (unsigned)((rows + 255) / 256) : (unsigned)((rows + 7) / 8), (unsigned)batch);
    if (trans) matmul_kernel_trans<TYPE><<<grid, block>>>(w, x, y, rows, cols, batch);
    else matmul_kernel_nontrans<TYPE><<<grid, block>>>(w, x, y, rows, cols, batch);
    /* CHECK also clears the sticky error flag, so a failed launch
     * cannot poison a later cudaGetLastError(). */
    CHECK(cudaGetLastError());
}

#define GPU_TYPE_LIST(X) \
    X(F32) X(F16) X(Q4_0) X(Q4_1) \
    X(Q5_0) X(Q5_1) X(Q8_0) X(Q8_1) \
    X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) \
    X(Q6_K) X(Q8_K) X(IQ2_XXS) X(IQ2_XS) \
    X(IQ3_XXS) X(IQ1_S) X(IQ4_NL) X(IQ3_S) \
    X(IQ2_S) X(IQ4_XS) X(I8) X(I16) \
    X(I32) X(I64) X(F64) X(IQ1_M) \
    X(BF16)

/* Built at first use — GCC's C++ frontend rejects designated
 * initializers carrying template addresses, so a runtime fill. */
static matmul_launch_fn gpu_matmul_dispatch[31];

static void gpu_dispatch_init(void) {
    static int done = 0;
    if (done) return;
#define GPU_DISPATCH_X(T) gpu_matmul_dispatch[GGUF_TYPE_##T] = matmul_launch<GGUF_TYPE_##T>;
    GPU_TYPE_LIST(GPU_DISPATCH_X)
#undef GPU_DISPATCH_X
    done = 1;
}

/* Device weight cache: (ti->data, ti) identifies a tensor
 * unambiguously (ti->data is the resolved host buffer; ti the flat
 * tensor array element).  Uploaded lazily on first use; never
 * evicted — weights are read-only and the model is loaded once.  A
 * failed upload is fatal (CHECK) rather than a silent fallback to CPU.
 *
 * A content snapshot guards the pointer key: if a caller reuses a
 * freed (ti->data, ti) identity for a new tensor (the unit tests hit
 * this via malloc address reuse), the stale device copy is replaced
 * rather than served.  The engine never aliases identities, so the
 * snapshot always matches there and the replace path is never taken. */
#define GPU_CACHE_MAX 4096
static const u8   *g_cache_base[GPU_CACHE_MAX];
static TensorInfo *g_cache_ti[GPU_CACHE_MAX];
static u8         *g_cache_dev[GPU_CACHE_MAX];
static u64         g_cache_elems[GPU_CACHE_MAX];
static u64         g_cache_bytes[GPU_CACHE_MAX];
static u32         g_cache_type[GPU_CACHE_MAX];
static u64         g_cache_off[GPU_CACHE_MAX];
static int         g_cache_n = 0;

static u8 *gpu_cache_upload(TensorInfo *ti) {
    u8 *d = NULL;
    /* Upload failure (typically OOM on a partial-offload plan) is a
     * normal, recoverable condition: report NULL so the planner can
     * retry with fewer layers. */
    if (cudaMalloc(&d, ti->bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return NULL;
    }
    if (cudaMemcpy(d, ti->data, ti->bytes, cudaMemcpyHostToDevice)
        != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(d);
        return NULL;
    }
    return d;
}

static u8 *gpu_cache_get(TensorInfo *ti) {
    for (int i = 0; i < g_cache_n; i++) {
        if (g_cache_base[i] != (const u8 *)ti->data || g_cache_ti[i] != ti) continue;
        /* same identity, same content */ 
        if (g_cache_elems[i] == ti->n_element && g_cache_bytes[i] == ti->bytes &&
            g_cache_type[i] == ti->type && g_cache_off[i] == ti->offset) return g_cache_dev[i]; 
        /* Same pointers, different content: replace the dead copy. */
        cudaFree(g_cache_dev[i]);
        u8 *d = gpu_cache_upload(ti);
        if (!d) return NULL;
        g_cache_dev[i]   = d;
        g_cache_elems[i] = ti->n_element;
        g_cache_bytes[i] = ti->bytes;
        g_cache_type[i]  = ti->type;
        g_cache_off[i]   = ti->offset;
        return d;
    }
    if (g_cache_n >= GPU_CACHE_MAX || ti->bytes == 0) return NULL;
    u8 *d = gpu_cache_upload(ti);
    if (!d) return NULL;
    g_cache_base[g_cache_n]  = (const u8 *)ti->data;
    g_cache_ti[g_cache_n]    = ti;
    g_cache_dev[g_cache_n]   = d;
    g_cache_elems[g_cache_n] = ti->n_element;
    g_cache_bytes[g_cache_n] = ti->bytes;
    g_cache_type[g_cache_n]  = ti->type;
    g_cache_off[g_cache_n]   = ti->offset;
    g_cache_n++;
    return d;
}

static int gpu_matmul_prep(TensorInfo *ti, u8 **d_w_out) {
    if (!gpu_available()) return -1;
    gpu_load_tables();
    gpu_dispatch_init();
    if (ti->type >= 31 || !gpu_matmul_dispatch[ti->type]) return -1;
    u8 *d_w = gpu_cache_get(ti);
    if (!d_w) return -1;
    *d_w_out = d_w;
    return 0;
}

/* Persistent scratch for the decode hot path.
 *
 * gpu_matvec runs ~150-200 times per token with only a handful of
 * distinct shapes, and each cudaMalloc/cudaFree is a driver round trip:
 * measured 48 µs + 20 µs on the reference card, i.e. ~11 ms of every
 * token on a 248k-vocab model.  Growing two buffers once removes all of
 * it.  Buffers past GPU_SCRATCH_MAX_FLOATS are still allocated per call
 * so an unusually wide vocab cannot pin unbounded memory. */
#define GPU_SCRATCH_MAX_FLOATS (8u << 20)   /* 32 MB */

static float *g_sx = NULL; static u64 g_sx_n = 0;
static float *g_sy = NULL; static u64 g_sy_n = 0;

static float *gpu_scratch(float **buf, u64 *cap, u64 n) {
    if (n > GPU_SCRATCH_MAX_FLOATS) return NULL;
    if (n > *cap) {
        if (*buf) CHECK(cudaFree(*buf));
        CHECK(cudaMalloc(buf, n * sizeof(float)));
        *cap = n;
    }
    return *buf;
}

int gpu_matvec(TensorInfo *ti, const float *x, float *y,
               u64 rows, u64 cols, bool trans) {
    if (!ti || !ti->data || !x || !y || rows == 0 || cols == 0) return -1;
    if (rows * cols > ti->n_element) return -1; /* dim sanity (CPU checks dims) */

    u8 *d_w;
    if (gpu_matmul_prep(ti, &d_w) != 0) return -1;

    float *d_x = gpu_scratch(&g_sx, &g_sx_n, cols);
    float *d_y = gpu_scratch(&g_sy, &g_sy_n, rows);
    bool own = false;
    if (!d_x) { CHECK(cudaMalloc(&d_x, cols * sizeof(float))); own = true; }
    if (!d_y) { CHECK(cudaMalloc(&d_y, rows * sizeof(float))); own = true; }
    CHECK(cudaMemcpy(d_x, x, cols * sizeof(float), cudaMemcpyHostToDevice));
    gpu_matmul_dispatch[ti->type](d_w, d_x, d_y, rows, cols, 1, trans);
    CHECK(cudaMemcpy(y, d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    if (own) { if (d_x != g_sx) cudaFree(d_x); if (d_y != g_sy) cudaFree(d_y); }
    return 0;
}

int gpu_matmat(TensorInfo *ti, const float *X, float *Y,
               u64 batch, u64 rows, u64 cols, bool trans) {
    if (!ti || !ti->data || !X || !Y || batch == 0 || rows == 0 || cols == 0) return -1;
    if (rows * cols > ti->n_element) return -1;

    u8 *d_w;
    if (gpu_matmul_prep(ti, &d_w) != 0) return -1;

    float *d_x = NULL, *d_y = NULL;
    CHECK(cudaMalloc(&d_x, batch * cols * sizeof(float)));
    CHECK(cudaMalloc(&d_y, batch * rows * sizeof(float)));
    CHECK(cudaMemcpy(d_x, X, batch * cols * sizeof(float), cudaMemcpyHostToDevice));
    gpu_matmul_dispatch[ti->type](d_w, d_x, d_y, rows, cols, batch, trans);
    CHECK(cudaMemcpy(Y, d_y, batch * rows * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}

/* Device-time one matvec kernel (warmup + CUDA events, no H2D/D2H).
 * Returns average milliseconds per launch, or -1 on failure. */
double gpu_bench_matvec(TensorInfo *ti, u64 rows, u64 cols, bool trans,
                        int iters) {
    if (!ti || !ti->data || rows == 0 || cols == 0 || iters <= 0) return -1.0;
    if (rows * cols > ti->n_element || !gpu_available()) return -1.0;

    u8 *d_w;
    if (gpu_matmul_prep(ti, &d_w) != 0) return -1.0;

    float *d_x = NULL, *d_y = NULL;
    CHECK(cudaMalloc(&d_x, cols * sizeof(float)));
    CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
    float *h_x = (float *)malloc(cols * sizeof(float));
    if (!h_x) { cudaFree(d_x); cudaFree(d_y); return -1.0; }
    for (u64 i = 0; i < cols; i++)
        h_x[i] = (float)(i % 7) * 0.125f - 0.5f;
    CHECK(cudaMemcpy(d_x, h_x, cols * sizeof(float), cudaMemcpyHostToDevice));
    free(h_x);

    for (int i = 0; i < 5; i++)
        gpu_matmul_dispatch[ti->type](d_w, d_x, d_y, rows, cols, 1, trans);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; i++)
        gpu_matmul_dispatch[ti->type](d_w, d_x, d_y, rows, cols, 1, trans);
    CHECK(cudaEventRecord(e1));
    CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    cudaFree(d_x);
    cudaFree(d_y);
    return (double)ms / (double)iters;
}

/* ================================================================
 * Device-resident primitives (graph-op backend, see gpu.h)
 * ================================================================ */

u8 *gpu_weight_dev(TensorInfo *ti) {
    if (!ti || !ti->data || !gpu_available()) return NULL;
    return gpu_cache_get(ti);   /* NULL when the cache is full */
}

int gpu_dequant_dev(u32 type, const u8 *d_w, u64 i0, u64 nb, float *d_out) {
    if (!d_w || !d_out || nb == 0) return -1;
    if (!gpu_available()) return -1;
    gpu_load_tables();
    u64 be, bb;
    if (gpu_geom(type, &be, &bb) != 0) return -1;
    u64 start_i   = (i0 / be) * be;
    const u8 *src = d_w + (start_i / be) * bb;
    dequant_range_kernel<<<gpu_block_count(nb), GPU_THREADS>>>(type, src, start_i, i0, nb, d_out);
    CHECK(cudaGetLastError());
    return 0;
}

int gpu_dequant_gather_dev(u32 type, const u8 *d_w, const u32 *d_ids, u32 n_ids,
                           u32 count, u64 base_mul, u64 stride, float *d_out) {
    if (!d_w || !d_ids || !d_out || n_ids == 0 || count == 0) return -1;
    if (!gpu_available()) return -1;
    gpu_load_tables();
    dequant_gather_kernel<<<gpu_block_count((u64)n_ids * count), GPU_THREADS>>>(
        type, d_w, d_ids, n_ids, count, base_mul, stride, d_out);
    CHECK(cudaGetLastError());
    return 0;
}

int gpu_matmul_dev(TensorInfo *ti, const float *d_x, float *d_y,
                   u64 batch, u64 rows, u64 cols, bool trans) {
    if (!ti || !ti->data || !d_x || !d_y || batch == 0 || rows == 0 || cols == 0) return -1;
    if (rows * cols > ti->n_element) return -1;

    u8 *d_w;
    if (gpu_matmul_prep(ti, &d_w) != 0) return -1;
    gpu_matmul_dispatch[ti->type](d_w, d_x, d_y, rows, cols, batch, trans);
    return 0;
}

void gpu_shutdown(void) {
    for (int i = 0; i < g_cache_n; i++)
        if (g_cache_dev[i]) cudaFree(g_cache_dev[i]);
    g_cache_n = 0;
    if (g_sx) { cudaFree(g_sx); g_sx = NULL; g_sx_n = 0; }
    if (g_sy) { cudaFree(g_sy); g_sy = NULL; g_sy_n = 0; }
    if (g_q8_x) { cudaFree(g_q8_x); g_q8_x = NULL; }
    if (g_q8_d) { cudaFree(g_q8_d); g_q8_d = NULL; }
    g_q8_x_cap = 0;
    g_q8_d_cap = 0;
    kq_scratch_free();
}
