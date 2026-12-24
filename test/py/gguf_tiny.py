"""Minimal GGUF v3 writer and tiny synthetic model fixtures (stdlib only)."""
from __future__ import annotations

import math
import os
import random
import struct
from typing import Iterable, Sequence

GGUF_MAGIC = 0x46554747
ALIGN = 32

# GGUF value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)


def _bytes(s: str | bytes) -> bytes:
    return s.encode("utf-8") if isinstance(s, str) else bytes(s)


class GGUFWriter:
    def __init__(self, alignment: int = ALIGN):
        self.alignment = alignment
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, list[int], list[float]]] = []

    # ---- metadata helpers ----
    def _kv(self, key: str, vtype: int, payload: bytes) -> None:
        self.kvs.append((key, vtype, payload))

    def u32(self, key: str, value: int) -> None:
        self._kv(key, U32, struct.pack("<I", value & 0xFFFFFFFF))

    def i32(self, key: str, value: int) -> None:
        self._kv(key, I32, struct.pack("<i", value))

    def u64(self, key: str, value: int) -> None:
        self._kv(key, U64, struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))

    def f32(self, key: str, value: float) -> None:
        self._kv(key, F32, struct.pack("<f", float(value)))

    def string(self, key: str, value: str | bytes) -> None:
        b = _bytes(value)
        self._kv(key, STRING, struct.pack("<Q", len(b)) + b)

    def array(self, key: str, elem_type: int, items: Sequence) -> None:
        out = bytearray()
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == U32:
                out += struct.pack("<I", int(item) & 0xFFFFFFFF)
            elif elem_type == I32:
                out += struct.pack("<i", int(item))
            elif elem_type == U64:
                out += struct.pack("<Q", int(item) & 0xFFFFFFFFFFFFFFFF)
            elif elem_type == F32:
                out += struct.pack("<f", float(item))
            elif elem_type == STRING:
                b = _bytes(item)
                out += struct.pack("<Q", len(b)) + b
            elif elem_type == BOOL:
                out += struct.pack("<?", bool(item))
            else:
                raise ValueError(f"unsupported array element type {elem_type}")
        self._kv(key, ARRAY, bytes(out))

    def array_str(self, key: str, items: Sequence[str | bytes]) -> None:
        self.array(key, STRING, items)

    def array_u32(self, key: str, items: Sequence[int]) -> None:
        self.array(key, U32, items)

    def array_u64(self, key: str, items: Sequence[int]) -> None:
        self.array(key, U64, items)

    def array_f32(self, key: str, items: Sequence[float]) -> None:
        self.array(key, F32, items)

    # ---- tensor helpers ----
    def tensor(self, name: str, dims: Sequence[int], data: Sequence[float]) -> None:
        """Add an F32 tensor. `dims` are GGUF dimensions (fastest first)."""
        dims = [int(d) for d in dims]
        n = 1
        for d in dims:
            n *= d
        if len(data) != n:
            raise ValueError(f"{name}: expected {n} floats for dims {dims}, got {len(data)}")
        self.tensors.append((name, dims, [float(x) for x in data]))

    # ---- output ----
    def write(self, path: str | os.PathLike) -> str:
        path = os.fspath(path)
        hdr = bytearray()
        hdr += struct.pack("<I", GGUF_MAGIC)
        hdr += struct.pack("<I", 3)
        hdr += struct.pack("<Q", len(self.tensors))
        hdr += struct.pack("<Q", len(self.kvs))
        for key, vtype, payload in self.kvs:
            kb = _bytes(key)
            hdr += struct.pack("<Q", len(kb)) + kb
            hdr += struct.pack("<I", vtype)
            hdr += payload

        offsets = []
        cur = 0
        for name, dims, data in self.tensors:
            cur = (cur + self.alignment - 1) // self.alignment * self.alignment
            offsets.append(cur)
            nb = len(data) * 4
            cur += nb

        for (name, dims, _), off in zip(self.tensors, offsets):
            nb = _bytes(name)
            hdr += struct.pack("<Q", len(nb)) + nb
            hdr += struct.pack("<I", len(dims))
            for d in dims:
                hdr += struct.pack("<Q", d)
            hdr += struct.pack("<I", 0)  # GGUF_TYPE_F32
            hdr += struct.pack("<Q", off)

        # Data base is aligned after the header+metadata+tensor-info block.
        while len(hdr) % self.alignment:
            hdr += b"\0"

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(hdr)
            base = len(hdr)
            for (_, _, data), off in zip(self.tensors, offsets):
                pos = base + off
                if f.tell() < pos:
                    f.write(b"\0" * (pos - f.tell()))
                f.write(struct.pack(f"<{len(data)}f", *data))
        return path


class ModelBuilder:
    def __init__(self, arch: str, seed: int = 1234):
        self.arch = arch
        self.w = GGUFWriter()
        self.rng = random.Random(seed)
        self.w.string("general.architecture", arch)
        self.w.string("general.name", f"tiny-{arch}")
        self.w.u32("general.alignment", ALIGN)

    # deterministic bounded weights
    def vals(self, n: int, scale: float = 0.02) -> list[float]:
        return [(self.rng.random() * 2.0 - 1.0) * scale for _ in range(n)]

    def ones(self, n: int, value: float = 1.0) -> list[float]:
        return [value] * n

    def mat(self, name: str, in_dim: int, out_dim: int, scale: float = 0.02) -> None:
        # GGUF dims [in, out]; F32 data stored row-major [out][in].
        self.w.tensor(name, [in_dim, out_dim], self.vals(in_dim * out_dim, scale))

    def vec(self, name: str, n: int, value: float = 1.0) -> None:
        self.w.tensor(name, [n], self.ones(n, value))

    def add_tokenizer(self) -> None:
        # Standard GPT-2 bytes_to_unicode mapping, 256 byte tokens.
        bs = list(range(ord("!"), ord("~") + 1)) + \
             list(range(ord("¡"), ord("¬") + 1)) + \
             list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        byte_tokens = [chr(c).encode("utf-8") for c in cs]
        special = [
            "<s>", "</s>", "<|begin_of_text|>", "<|end_of_text|>",
            "<|im_start|>", "<|im_end|>", " thinking", "</think>",
            "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
            "<start_of_turn>", "<end_of_turn>",
            "<|message_user|>", "<|message_model|>", "<|message_system|>",
            "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
            "<|end_message|>",
        ]
        tokens = byte_tokens + [s.encode("utf-8") for s in special]
        self.w.string("tokenizer.ggml.model", "gpt2")
        self.w.array_str("tokenizer.ggml.tokens", tokens)
        self.w.array_str("tokenizer.ggml.merges", [])
        self.w.u32("tokenizer.ggml.bos_token_id", len(byte_tokens))
        self.w.u32("tokenizer.ggml.eos_token_id", len(byte_tokens) + 1)
        self.vocab_size = len(tokens)

    def common(self, n_layer: int, n_embd: int, n_head: int, n_kv_head: int,
               head_dim: int, rope_dim: int, ctx: int = 256,
               kv_head_dim: int | None = None) -> None:
        p = self.arch
        kvh = kv_head_dim if kv_head_dim is not None else head_dim
        self.w.u32(f"{p}.block_count", n_layer)
        self.w.u32(f"{p}.embedding_length", n_embd)
        self.w.u32(f"{p}.context_length", ctx)
        self.w.u32(f"{p}.attention.head_count", n_head)
        self.w.u32(f"{p}.attention.head_count_kv", n_kv_head)
        self.w.u32(f"{p}.attention.head_dim", head_dim)
        self.w.u32(f"{p}.attention.key_length", kvh)
        self.w.u32(f"{p}.rope.dimension_count", rope_dim)
        self.w.f32(f"{p}.rope.freq_base", 10000.0)
        self.w.f32(f"{p}.attention.layer_norm_rms_epsilon", 1e-5)

    def token_embd(self, n_embd: int, n_vocab: int) -> None:
        # GGUF dims [n_embd, n_vocab]; data [vocab][embd]
        self.w.tensor("token_embd.weight", [n_embd, n_vocab],
                      self.vals(n_embd * n_vocab, 0.05))


def _finish(b: ModelBuilder, path: str | os.PathLike) -> str:
    return b.w.write(path)


def make_llama(path: str, n_layer: int = 1, return_builder: bool = False):
    b = ModelBuilder("llama")
    b.common(n_layer, 64, 2, 1, 32, 32)
    b.add_tokenizer()
    b.token_embd(64, b.vocab_size)
    b.vec("output_norm.weight", 64)
    for l in range(n_layer):
        p = f"blk.{l}."
        b.vec(p + "attn_norm.weight", 64)
        b.mat(p + "attn_q.weight", 64, 64)
        b.mat(p + "attn_k.weight", 64, 32)
        b.mat(p + "attn_v.weight", 64, 32)
        b.mat(p + "attn_output.weight", 64, 64)
        b.vec(p + "ffn_norm.weight", 64)
        b.mat(p + "ffn_gate.weight", 64, 128)
        b.mat(p + "ffn_up.weight", 64, 128)
        b.mat(p + "ffn_down.weight", 128, 64)
    out = _finish(b, path)
    return (out, b) if return_builder else out


def make_qwen2(path: str, n_layer: int = 1) -> str:
    b = ModelBuilder("qwen2")
    b.common(n_layer, 64, 2, 1, 32, 32)
    b.add_tokenizer()
    b.token_embd(64, b.vocab_size)
    b.vec("output_norm.weight", 64)
    for l in range(n_layer):
        p = f"blk.{l}."
        b.vec(p + "attn_norm.weight", 64)
        b.mat(p + "attn_q.weight", 64, 64)
        b.mat(p + "attn_k.weight", 64, 32)
        b.mat(p + "attn_v.weight", 64, 32)
        b.mat(p + "attn_output.weight", 64, 64)
        b.vec(p + "ffn_norm.weight", 64)
        b.mat(p + "ffn_gate.weight", 64, 128)
        b.mat(p + "ffn_up.weight", 64, 128)
        b.mat(p + "ffn_down.weight", 128, 64)
    return _finish(b, path)


def make_qwen35(path: str, n_layer: int = 1) -> str:
    b = ModelBuilder("qwen35")
    b.common(n_layer, 64, 2, 1, 32, 32)
    b.add_tokenizer()
    b.token_embd(64, b.vocab_size)
    b.vec("output_norm.weight", 64)
    for l in range(n_layer):
        p = f"blk.{l}."
        b.vec(p + "attn_norm.weight", 64)
        # fused [Q | gate] per head -> 2 * q_dim = 2 * (2 * 32) = 128 out
        b.mat(p + "attn_q.weight", 64, 128)
        b.mat(p + "attn_k.weight", 64, 32)
        b.mat(p + "attn_v.weight", 64, 32)
        b.mat(p + "attn_output.weight", 64, 64)
        b.vec(p + "attn_q_norm.weight", 32)
        b.vec(p + "attn_k_norm.weight", 32)
        b.vec(p + "ffn_norm.weight", 64)
        b.mat(p + "ffn_gate.weight", 64, 128)
        b.mat(p + "ffn_up.weight", 64, 128)
        b.mat(p + "ffn_down.weight", 128, 64)
    return _finish(b, path)


def make_gemma3(path: str, n_layer: int = 1) -> str:
    b = ModelBuilder("gemma3")
    b.common(n_layer, 64, 2, 1, 32, 32)
    b.add_tokenizer()
    b.token_embd(64, b.vocab_size)
    b.vec("output_norm.weight", 64)
    for l in range(n_layer):
        p = f"blk.{l}."
        b.vec(p + "attn_norm.weight", 64)
        b.mat(p + "attn_q.weight", 64, 64)
        b.mat(p + "attn_k.weight", 64, 32)
        b.mat(p + "attn_v.weight", 64, 32)
        b.vec(p + "attn_q_norm.weight", 32)
        b.vec(p + "attn_k_norm.weight", 32)
        b.mat(p + "attn_output.weight", 64, 64)
        b.vec(p + "post_attention_norm.weight", 64)
        b.vec(p + "ffn_norm.weight", 64)
        b.vec(p + "post_ffw_norm.weight", 64)
        b.mat(p + "ffn_gate.weight", 64, 128)
        b.mat(p + "ffn_up.weight", 64, 128)
        b.mat(p + "ffn_down.weight", 128, 64)
    return _finish(b, path)


def make_falcon_h1(path: str, n_layer: int = 1) -> str:
    b = ModelBuilder("falcon-h1")
    n_embd, n_head, n_kv, hd = 64, 2, 1, 32
    d_inner, d_state, n_group, n_ssm_head, conv_k = 64, 8, 1, 2, 2
    conv_dim = d_inner + 2 * n_group * d_state
    proj_dim = d_inner + conv_dim + n_ssm_head
    b.common(n_layer, n_embd, n_head, n_kv, hd, hd)
    for k, v in [
        ("ssm.inner_size", d_inner),
        ("ssm.state_size", d_state),
        ("ssm.group_count", n_group),
        ("ssm.time_step_rank", n_ssm_head),
        ("ssm.conv_kernel", conv_k),
    ]:
        b.w.u32(f"falcon-h1.{k}", v)
    b.add_tokenizer()
    b.token_embd(n_embd, b.vocab_size)
    b.vec("output_norm.weight", n_embd)
    for l in range(n_layer):
        p = f"blk.{l}."
        b.vec(p + "attn_norm.weight", n_embd)
        b.mat(p + "attn_q.weight", n_embd, n_embd)
        b.mat(p + "attn_k.weight", n_embd, n_kv * hd)
        b.mat(p + "attn_v.weight", n_embd, n_kv * hd)
        b.mat(p + "attn_output.weight", n_embd, n_embd)
        b.vec(p + "ffn_norm.weight", n_embd)
        b.mat(p + "ffn_gate.weight", n_embd, 128)
        b.mat(p + "ffn_up.weight", n_embd, 128)
        b.mat(p + "ffn_down.weight", 128, n_embd)
        b.mat(p + "ssm_in.weight", n_embd, proj_dim)
        # conv1d weight: [conv_k, conv_dim], flat data [channel][k]
        cw = []
        for ch in range(conv_dim):
            for k in range(conv_k):
                cw.append(((ch + 1) * (k + 1) % 17 - 8) * 0.02)
        b.w.tensor(p + "ssm_conv1d.weight", [conv_k, conv_dim], cw)
        b.w.tensor(p + "ssm_a", [n_ssm_head], [-1.0] * n_ssm_head)
        b.w.tensor(p + "ssm_d", [n_ssm_head], [0.0] * n_ssm_head)
        b.w.tensor(p + "ssm_dt.bias", [n_ssm_head], [0.0] * n_ssm_head)
        b.vec(p + "ssm_norm.weight", d_inner)
        b.mat(p + "ssm_out.weight", d_inner, n_embd)
    return _finish(b, path)


def make_inkling2(path: str, n_layer: int = 1, arch: str = "inkling2") -> str:
    b = ModelBuilder(arch)
    ne, nh, nkv, hd = 32, 2, 1, 16
    qdim, kvdim = nh * hd, nkv * hd
    n_rel, n_conv = 8, 2
    n_exp, n_exp_used, n_ff = 2, 1, 16
    b.common(n_layer, ne, nh, nkv, hd, hd)
    for k, v in [
        ("shortconv.l_cache", n_conv),
        ("attention.relative_length", n_rel),
        ("attention.relative_extent", 8),
        ("attention.sliding_window", 0),
        ("attention.log_scale_floor", 64),
        ("attn_res.block_size", 0),
        ("expert_count", n_exp),
        ("expert_used_count", n_exp_used),
        ("expert_feed_forward_length", n_ff),
    ]:
        b.w.u32(f"{arch}.{k}", v)
    b.add_tokenizer()
    b.token_embd(ne, b.vocab_size)
    # required top-level tensors
    b.mat("output.weight", ne, b.vocab_size)
    b.vec("token_embd_norm.weight", ne)
    b.vec("output_norm.weight", ne)
    b.vec("output_res_query.weight", ne)
    conv_channels = 2 * kvdim + 2 * ne
    for l in range(n_layer):
        p = f"blk.{l}."
        b.mat(p + "attn_q.weight", ne, qdim)
        b.mat(p + "attn_k.weight", ne, kvdim)
        b.mat(p + "attn_v.weight", ne, kvdim)
        b.mat(p + "attn_output.weight", qdim, ne)
        b.mat(p + "attn_gate.weight", ne, qdim)
        b.mat(p + "attn_rel.weight", ne, nh * n_rel)
        # fused gate_up exps: [ne, 2*n_ff, n_exp]
        gu = b.vals(ne * (2 * n_ff) * n_exp, 0.02)
        b.w.tensor(p + "ffn_gate_up_exps.weight",
                   [ne, 2 * n_ff, n_exp], gu)
        dn = b.vals(n_ff * ne * n_exp, 0.02)
        b.w.tensor(p + "ffn_down_exps.weight", [n_ff, ne, n_exp], dn)
        b.mat(p + "ffn_gate_inp.weight", ne, n_exp)
        b.w.tensor(p + "exp_probs_b.bias", [n_exp], [0.0] * n_exp)
        b.w.tensor(p + "ffn_gate_up_exps.scale", [n_exp], [1.0] * n_exp)
        b.w.tensor(p + "ffn_down_exps.scale", [n_exp], [1.0] * n_exp)
        b.vec(p + "attn_q_clip.weight", qdim)
        b.vec(p + "attn_rel_clip.weight", nh * n_rel)
        b.w.tensor(p + "attn_rel_bias.weight",
                   [8, n_rel], b.vals(8 * n_rel, 0.02))
        b.mat(p + "attn_sink_proj.weight", ne, nh)
        # conv weights: flat [channel][k], GGUF dims [k, channels]
        for name, ch in [
            ("attn_k_conv", kvdim),
            ("attn_v_conv", kvdim),
            ("attn_post_conv", ne),
            ("ffn_post_conv", ne),
        ]:
            cw = [((c + 1) * (k + 1) % 13 - 6) * 0.02
                  for c in range(ch) for k in range(n_conv)]
            b.w.tensor(p + name + ".weight", [n_conv, ch], cw)
        b.mat(p + "attn_k_conv_proj.weight", ne, n_conv * nkv)
        b.mat(p + "attn_v_conv_proj.weight", ne, n_conv * nkv)
        b.vec(p + "attn_norm.weight", ne)
        b.vec(p + "attn_q_inp_norm.weight", ne)
        b.vec(p + "attn_k_inp_norm.weight", ne)
        b.vec(p + "attn_v_inp_norm.weight", ne)
        b.vec(p + "ffn_norm.weight", ne)
        b.vec(p + "ffn_res_query.weight", ne)
    return _finish(b, path)


def make_qwen4exp(path: str, n_layer: int = 2) -> str:
    b = ModelBuilder("qwen4exp", seed=4242)
    ne, nh, nkv, hd = 32, 2, 1, 16
    hc, lr = 2, 8
    hc_dim = hc * ne
    n_exp, n_exp_used, n_ff = 2, 1, 16
    n_ff_shexp = 16
    # SSM Gated DeltaNet
    ssm_hk = 8
    ssm_nk = 2
    ssm_nv = 2
    ssm_inner = 16
    ssm_hv = ssm_inner // ssm_nv
    ssm_key_dim = ssm_hk * ssm_nk
    ssm_fused = 2 * ssm_key_dim + ssm_inner
    conv_k = 2
    # PLE
    ple_nh, ple_hd = 1, 8
    ple_embd = ple_nh * ple_hd
    ple_conv_k, ple_dil = 2, 2
    # QSA
    idx_nh, idx_dim, qsa_ratio, qsa_topk = 1, 8, 2, 2

    b.common(n_layer, ne, nh, nkv, hd, 8)
    # HC / MoE / NextN
    b.w.u32("qwen4exp.hyper_connection.count", hc)
    b.w.u32("qwen4exp.hyper_connection.low_rank", lr)
    b.w.u32("qwen4exp.expert_count", n_exp)
    b.w.u32("qwen4exp.expert_used_count", n_exp_used)
    b.w.u32("qwen4exp.expert_feed_forward_length", n_ff)
    b.w.u32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp)
    b.w.u32("qwen4exp.nextn_predict_layers", 0)
    # SSM metadata
    for k, v in [
        ("ssm.state_size", ssm_hk),
        ("ssm.group_count", ssm_nk),
        ("ssm.conv_kernel", conv_k),
        ("ssm.time_step_rank", ssm_nv),
        ("ssm.inner_size", ssm_inner),
    ]:
        b.w.u32(f"qwen4exp.{k}", v)
    # PLE metadata
    b.w.array_u32("qwen4exp.ple.layers", [0])
    b.w.u32("qwen4exp.ple.ngram_size", 2)
    b.w.u32("qwen4exp.ple.heads_per_ngram", 1)
    b.w.u32("qwen4exp.embedding_length_per_layer_input", ple_hd)
    b.w.u32("qwen4exp.ple.conv_kernel", ple_conv_k)
    b.w.u32("qwen4exp.ple.eos_token_id", 257)
    b.w.u32("qwen4exp.ple.image_token_id", 258)
    b.w.array_u64("qwen4exp.ple.head_offsets", [0])
    b.w.array_u64("qwen4exp.ple.head_vocab_sizes", [16])
    b.w.array_u64("qwen4exp.ple.layer_multipliers", [1, 1])
    # QSA metadata
    b.w.u32("qwen4exp.attention.indexer.head_count", idx_nh)
    b.w.u32("qwen4exp.attention.indexer.key_length", idx_dim)
    b.w.u32("qwen4exp.attention.indexer.top_k", qsa_topk)
    b.w.u32("qwen4exp.full_attention_interval", 2)
    b.w.array_u32("qwen4exp.attention.recurrent_layers",
                  [1 if l == 0 else 0 for l in range(n_layer)])
    b.w.array_u32("qwen4exp.attention.compress_ratios",
                  [0 if l == 0 else qsa_ratio for l in range(n_layer)])
    b.add_tokenizer()
    # token embedding + PLE table
    b.token_embd(ne, b.vocab_size)
    # PLE table: [ple_head_dim, rows=16]
    b.w.tensor("per_layer_token_embd.weight", [ple_hd, 16],
               b.vals(ple_hd * 16, 0.05))
    # output HC head mixer (global)
    b.vec("output_hc_norm.weight", hc_dim)
    b.mat("output_hc_down.weight", hc_dim, lr)
    b.mat("output_hc_up.weight", lr, hc_dim)

    for l in range(n_layer):
        p = f"blk.{l}."
        # hyper-connection tensors
        b.vec(p + "hc_attn_norm.weight", hc_dim)
        b.mat(p + "hc_attn_down_inject.weight", hc_dim, lr + hc)
        b.mat(p + "hc_attn_up.weight", lr, hc_dim)
        b.vec(p + "hc_ffn_norm.weight", hc_dim)
        b.mat(p + "hc_ffn_down_inject.weight", hc_dim, lr + hc)
        b.mat(p + "hc_ffn_up.weight", lr, hc_dim)
        # MoE + shared expert
        b.mat(p + "ffn_gate_inp.weight", ne, n_exp)
        gu = b.vals(ne * n_ff * n_exp, 0.02)
        b.w.tensor(p + "ffn_gate_exps.weight", [ne, n_ff, n_exp], gu)
        b.w.tensor(p + "ffn_up_exps.weight", [ne, n_ff, n_exp],
                   b.vals(ne * n_ff * n_exp, 0.02))
        b.w.tensor(p + "ffn_down_exps.weight", [n_ff, ne, n_exp],
                   b.vals(n_ff * ne * n_exp, 0.02))
        b.mat(p + "ffn_gate_shexp.weight", ne, n_ff_shexp)
        b.mat(p + "ffn_up_shexp.weight", ne, n_ff_shexp)
        b.mat(p + "ffn_down_shexp.weight", n_ff_shexp, ne)
        b.w.tensor(p + "ffn_gate_inp_shexp.weight", [ne],
                   b.vals(ne, 0.02))
        if l == 0:
            # Gated DeltaNet layer + PLE
            b.mat(p + "attn_qkv_gate.weight", ne,
                  ssm_fused + ssm_inner)
            b.mat(p + "ssm_beta_alpha.weight", ne, 2 * ssm_nv)
            cw = [((c + 1) * (k + 1) % 11 - 5) * 0.02
                  for c in range(ssm_fused) for k in range(conv_k)]
            b.w.tensor(p + "ssm_conv1d.weight", [conv_k, ssm_fused], cw)
            b.w.tensor(p + "ssm_a", [ssm_nv], [-1.0] * ssm_nv)
            b.w.tensor(p + "ssm_dt.bias", [ssm_nv], [0.0] * ssm_nv)
            b.vec(p + "ssm_norm.weight", ssm_hv)
            b.mat(p + "ssm_out.weight", ssm_inner, ne)
            # PLE layer tensors
            b.mat(p + "ple_key.weight", ple_embd, hc_dim)
            b.mat(p + "ple_value.weight", ple_embd, ne)
            b.vec(p + "ple_norm_key.weight", hc_dim)
            b.vec(p + "ple_norm_query.weight", hc_dim)
            b.vec(p + "ple_norm_conv.weight", hc_dim)
            pcw = [((c + 1) * (k + 1) % 7 - 3) * 0.02
                   for c in range(hc_dim) for k in range(ple_conv_k)]
            b.w.tensor(p + "ple_conv1d.weight", [ple_conv_k, hc_dim], pcw)
        else:
            # Dense QSA attention layer
            b.vec(p + "attn_norm.weight", ne)
            b.mat(p + "attn_q.weight", ne, 2 * nh * hd)
            b.mat(p + "attn_k.weight", ne, nkv * hd)
            b.mat(p + "attn_v.weight", ne, nkv * hd)
            b.mat(p + "attn_output.weight", nh * hd, ne)
            b.vec(p + "attn_q_norm.weight", hd)
            b.vec(p + "attn_k_norm.weight", hd)
            b.mat(p + "indexer.q_proj.weight", ne, idx_nh * idx_dim)
            b.mat(p + "indexer.k_proj.weight", ne, idx_dim)
            b.vec(p + "indexer.q_norm.weight", idx_dim)
            b.vec(p + "indexer.k_norm.weight", idx_dim)
    return _finish(b, path)


def make_unknown_arch(path: str) -> str:
    b = ModelBuilder("gpt2")
    b.add_tokenizer()
    return _finish(b, path)


TINY_BUILDERS = {
    "llama": make_llama,
    "qwen2": make_qwen2,
    "qwen35": make_qwen35,
    "gemma3": make_gemma3,
    "falcon_h1": make_falcon_h1,
    "inkling2": make_inkling2,
    "inkling2_loop": lambda p: make_inkling2(p, arch="inkling2_loop"),
    "qwen4exp": make_qwen4exp,
}
