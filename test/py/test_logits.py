"""Numerical logits tests for src/test and model backends.

Three layers:
  1. tiny synthetic models against an independent NumPy reference
  2. optional real models against llama.cpp's llama-debug logits dump
  3. CPU vs GPU backend agreement on identical token sequences
"""
from __future__ import annotations

import glob
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_tiny

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
TESTBIN = SRC / "test"
SERVER = SRC / "server"

_LOCK = str(pathlib.Path(tempfile.gettempdir()) /
            f"tinyllama_logits_{os.getpid()}.lock")


def run(cmd, timeout=180):
    env = os.environ.copy()
    env.setdefault("TINY_LLAMA_LOCK", _LOCK)
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout,
                          env=env)


def parse_report(stdout: str):
    prompt, gen, logits = [], [], {}
    for line in stdout.splitlines():
        if line.startswith("prompt_tokens:"):
            prompt = [int(x) for x in line.split(":", 1)[1].split()]
        elif line.startswith("generated_tokens:"):
            gen = [int(x) for x in line.split(":", 1)[1].split()]
        elif line.startswith("logit "):
            _, _rank, tid, val = line.split()
            logits[int(tid)] = float(val)
    return prompt, gen, logits


def run_dump(model: str, ids, ngl: int = 0, n_gen: int = 0,
             ctx: int = 128, ub: int = 16, extra=()):
    cmd = [str(TESTBIN), "-m", model, "-ngl", str(ngl), "-c", str(ctx),
           "-ub", str(ub), "-n", str(n_gen), "--ids",
           " ".join(str(x) for x in ids), "--dump-tokens", "--dump-logits",
           "--logits-top", "0"]
    cmd.extend(extra)
    r = run(cmd)
    assert r.returncode == 0, (
        f"src/test failed rc={r.returncode}\nstdout:\n{r.stdout[-2000:]}\n"
        f"stderr:\n{r.stderr[-2000:]}")
    p, gen, logits = parse_report(r.stdout)
    return p, gen, logits


def cosine(a, b):
    va = [a[k] for k in sorted(a)]
    vb = [b[k] for k in sorted(b)]
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    return dot / (na * nb) if na and nb else 0.0


def topk_ids(logits, k):
    return [tid for tid, _ in sorted(logits.items(),
                                     key=lambda kv: (-kv[1], kv[0]))[:k]]


def overlap(a, b):
    return len(set(a) & set(b)) / float(max(len(a), len(b), 1))


# ---------------------------------------------------------------------------
# 1. Tiny synthetic llama vs independent NumPy reference
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 2. Optional real-model comparison against llama.cpp llama-debug
# ---------------------------------------------------------------------------

def _find_llama_debug():
    cand = os.environ.get("LLAMA_DEBUG_BIN") or shutil.which("llama-debug")
    if cand:
        return cand
    for p in [
        "/home/zc/Work/c++/llama.cpp/build/bin/llama-debug",
    ]:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _find_ref_model():
    val = os.environ.get("LOGITS_MODEL")
    if val:
        return val
    root = os.environ.get("MODEL_ROOT")
    if not root or not os.path.isdir(root):
        return None
    # Prefer a small supported model for a quick reference check.
    patterns = [
        "Qwen3.5-0.8B-BF16.gguf",
        "Llama-3.2-3B-Instruct-IQ4_NL.gguf",
        "qwen2.5-1.5b-instruct-q3_k_m.gguf",
    ]
    for pat in patterns:
        hits = glob.glob(os.path.join(root, "**", pat), recursive=True)
        if hits:
            return sorted(hits, key=os.path.getsize)[0]
    hits = glob.glob(os.path.join(root, "**", "*.gguf"), recursive=True)
    return sorted(hits, key=os.path.getsize)[0] if hits else None


@pytest.mark.models
def test_real_model_logits_vs_llama_cpp(tmp_path):
    debug = _find_llama_debug()
    model = _find_ref_model()
    if not debug or not model:
        pytest.skip("set LOGITS_MODEL (or MODEL_ROOT) and build llama-debug to run")
    out_dir = tmp_path / "llama_dump"
    cmd = [debug, "-m", model, "-p", "Hello", "-ngl", "0", "-c", "256",
           "-t", "4", "--save-logits", "--logits-output-dir", str(out_dir)]
    r = run(cmd, timeout=300)
    if r.returncode != 0:
        pytest.skip(f"llama-debug failed rc={r.returncode}: {r.stderr[-1000:]}")
    stem = pathlib.Path(model).stem
    logits_bin = out_dir / f"llamacpp-{stem}.bin"
    prompt_txt = out_dir / f"llamacpp-{stem}-prompt.txt"
    if not logits_bin.exists() or not prompt_txt.exists():
        pytest.skip("llama-debug did not produce expected logits files")

    txt = prompt_txt.read_text(encoding="utf-8", errors="replace")
    ids = None
    for line in txt.splitlines():
        if line.startswith("token ids:"):
            ids = [int(x) for x in line.split(":", 1)[1].replace(",", " ").split()]
            break
    if not ids:
        pytest.skip("could not parse llama-debug prompt token ids")

    raw = logits_bin.read_bytes()
    ref_vals = list(struct.unpack("<%df" % (len(raw) // 4), raw))
    ref = {i: float(v) for i, v in enumerate(ref_vals)}
    _, _, got = run_dump(model, ids, n_gen=0, ctx=256, ub=64)
    assert len(got) == len(ref)
    if set(got) != set(ref):
        pytest.skip("vocabulary size differs between implementations")

    top1_ref, top1_got = topk_ids(ref, 1), topk_ids(got, 1)
    top5_ref, top5_got = topk_ids(ref, 5), topk_ids(got, 5)
    top10_ref, top10_got = topk_ids(ref, 10), topk_ids(got, 10)
    cos = cosine(got, ref)
    max_abs = max(abs(got[k] - ref[k]) for k in ref)
    assert top1_ref == top1_got, f"top1 mismatch ref={top1_ref} got={top1_got}"
    assert overlap(top5_got, top5_ref) >= 0.8
    assert overlap(top10_got, top10_ref) >= 0.8
    assert cos > 0.995, f"cosine={cos:.6f} max_abs={max_abs:.6g}"


# ---------------------------------------------------------------------------
# 3. CPU vs GPU agreement on synthetic models
# ---------------------------------------------------------------------------

def _gpu_backend_for(model: str) -> bool:
    if not SERVER.exists():
        return False
    r = run([str(SERVER), "-m", model, "-ngl", "-1", "-c", "128",
             "-ub", "16", "-g"], timeout=120)
    if r.returncode != 0:
        return False
    return "cuda" in (r.stdout + r.stderr) or "metal" in (r.stdout + r.stderr)


@pytest.mark.gpu
@pytest.mark.parametrize("fixture", list(gguf_tiny.TINY_BUILDERS))
def test_cpu_vs_gpu_logits_and_greedy(tmp_path, fixture):
    make = gguf_tiny.TINY_BUILDERS[fixture]
    model = make(str(tmp_path / f"{fixture}.gguf"))
    if not _gpu_backend_for(model):
        pytest.skip("GPU backend/device unavailable for this architecture")

    ids = [1, 5, 42, 100]
    _, gen_cpu, logits_cpu = run_dump(model, ids, ngl=0, n_gen=4,
                                      ctx=128, ub=16,
                                      extra=("--ignore-eos",))
    _, gen_gpu, logits_gpu = run_dump(model, ids, ngl=-1, n_gen=4,
                                      ctx=128, ub=16,
                                      extra=("--ignore-eos",))
    assert gen_cpu == gen_gpu, f"{fixture}: greedy tokens differ"
    assert len(logits_cpu) == len(logits_gpu) and len(logits_cpu) > 0
    cos = cosine(logits_gpu, logits_cpu)
    max_abs = max(abs(logits_gpu[k] - logits_cpu[k]) for k in logits_cpu)
    assert cos > 0.9999, f"{fixture}: cosine={cos:.6f}"
    assert max_abs < 0.05, f"{fixture}: max_abs={max_abs:.6g}"
    assert topk_ids(logits_gpu, 1) == topk_ids(logits_cpu, 1)
    assert overlap(topk_ids(logits_gpu, 10), topk_ids(logits_cpu, 10)) >= 0.8
