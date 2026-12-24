"""Tests for the llama architecture."""
from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pytest

import gguf_tiny
from logits_test_utils import (assert_cpu_gpu_logits_and_greedy,
                               assert_real_model_logits_vs_llama_cpp,
                               cosine, overlap, run_dump, topk_ids)
from model_test_utils import (smoke_real_arch, smoke_tiny_arch,
                              smoke_tiny_gpu_arch)

ARCH = "llama"
FIXTURE = "llama"


def _tensor(builder, name):
    for n, dims, data in builder.w.tensors:
        if n == name:
            return dims, data
    raise KeyError(name)


def _np(builder, name):
    import numpy as np
    dims, data = _tensor(builder, name)
    return np.array(data, dtype=np.float32), dims


def _rms(x, w):
    import numpy as np
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * w


def _silu(x):
    import numpy as np
    return np.where(x >= 0, x / (1.0 + np.exp(-x)),
                    x * np.exp(x) / (1.0 + np.exp(x)))


def _rope_norm(x, positions, theta):
    import numpy as np
    x = x.copy()
    nh, hd = x.shape[-2], x.shape[-1]
    for p_idx, pos in enumerate(positions):
        for h in range(nh):
            for i in range(0, hd, 2):
                t = 1.0 / (theta ** (float(i) / float(hd)))
                c, s = math.cos(pos * t), math.sin(pos * t)
                a, b = x[p_idx, h, i], x[p_idx, h, i + 1]
                x[p_idx, h, i] = a * c - b * s
                x[p_idx, h, i + 1] = a * s + b * c
    return x


def llama_reference_forward(builder, ids):
    import numpy as np
    ne, nh, nkv, hd = 64, 2, 1, 32
    n_vocab = builder.vocab_size
    emb = _np(builder, "token_embd.weight")[0].reshape(n_vocab, ne)
    x = emb[np.array(ids, dtype=np.int64)]

    for l in range(1):
        p = f"blk.{l}."
        w_norm, _ = _np(builder, p + "attn_norm.weight")
        wq, _ = _np(builder, p + "attn_q.weight")
        wk, _ = _np(builder, p + "attn_k.weight")
        wv, _ = _np(builder, p + "attn_v.weight")
        wo, _ = _np(builder, p + "attn_output.weight")
        wffn_norm, _ = _np(builder, p + "ffn_norm.weight")
        wg, _ = _np(builder, p + "ffn_gate.weight")
        wu, _ = _np(builder, p + "ffn_up.weight")
        wd, _ = _np(builder, p + "ffn_down.weight")

        # [out, in] flat data from GGUF raw dims [in, out] in gguf_tiny
        qmat = wq.reshape(ne, ne)
        kmat = wk.reshape(nkv * hd, ne)
        vmat = wv.reshape(nkv * hd, ne)
        omat = wo.reshape(ne, nh * hd)
        gmat = wg.reshape(128, ne)
        umat = wu.reshape(128, ne)
        dmat = wd.reshape(ne, 128)

        n = _rms(x, w_norm)
        q = (n @ qmat.T).reshape(-1, nh, hd)
        k = (n @ kmat.T).reshape(-1, nkv, hd)
        v = (n @ vmat.T).reshape(-1, nkv, hd)
        pos = list(range(len(ids)))
        q = _rope_norm(q, pos, 10000.0)
        k = _rope_norm(k, pos, 10000.0)

        gqa = nh // nkv
        attn = np.zeros((len(ids), nh * hd), dtype=np.float32)
        for i in range(len(ids)):
            for h in range(nh):
                kh = k[:i + 1, h // gqa]
                vh = v[:i + 1, h // gqa]
                scores = (kh @ q[i, h]) / math.sqrt(float(hd))
                scores = scores - scores.max()
                e = np.exp(scores)
                probs = e / e.sum()
                attn[i, h * hd:(h + 1) * hd] = probs @ vh
        x = x + (attn @ omat.T)

        hn = _rms(x, wffn_norm)
        h = _silu(hn @ gmat.T) * (hn @ umat.T)
        x = x + (h @ dmat.T)

    out_norm, _ = _np(builder, "output_norm.weight")
    fn = _rms(x, out_norm)
    logits = fn[-1] @ emb.T
    return {int(i): float(np.float32(logits[i])) for i in range(n_vocab)}


def test_tiny_llama_graph_and_forward(tmp_path, binaries):
    smoke_tiny_arch(tmp_path, binaries, FIXTURE, ARCH)


@pytest.mark.gpu
def test_tiny_llama_gpu_smoke(tmp_path, binaries):
    smoke_tiny_gpu_arch(tmp_path, binaries, FIXTURE, ARCH)


@pytest.mark.models
def test_real_llama_smoke(binaries):
    smoke_real_arch(ARCH, binaries)


@pytest.mark.gpu
def test_cpu_vs_gpu_logits_and_greedy(tmp_path):
    assert_cpu_gpu_logits_and_greedy(tmp_path, FIXTURE)


@pytest.mark.models
def test_real_llama_logits_vs_llama_cpp(tmp_path):
    assert_real_model_logits_vs_llama_cpp(tmp_path, ARCH)


def test_synthetic_llama_matches_numpy_reference(tmp_path):
    model, builder = gguf_tiny.make_llama(
        str(tmp_path / "llama_ref.gguf"), return_builder=True)
    ids = [1, 5, 42, 100, 255]
    prompt, gen, got = run_dump(model, ids, n_gen=0)
    assert prompt == ids
    assert gen == []
    ref = llama_reference_forward(builder, ids)
    assert set(got) == set(ref) and len(got) == builder.vocab_size

    max_abs = max(abs(got[k] - ref[k]) for k in ref)
    cos = cosine(got, ref)
    assert max_abs < 2e-4, f"max_abs_diff={max_abs}"
    assert cos > 0.99999, f"cosine={cos}"
    assert topk_ids(got, 1) == topk_ids(ref, 1)
    assert overlap(topk_ids(got, 10), topk_ids(ref, 10)) >= 0.9
