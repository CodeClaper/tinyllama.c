"""Shared helpers for numerical logits tests."""
from __future__ import annotations

import glob
import math
import os
import pathlib
import shutil
import struct
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_tiny
from model_test_utils import (GRAPH_ARCHES, MODEL_ROOT, REAL_MODELS, SERVER,
                              TESTBIN, run)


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


def _gpu_backend_for(model: str) -> bool:
    if not SERVER.exists():
        return False
    r = run([str(SERVER), "-m", model, "-ngl", "-1", "-c", "128",
             "-ub", "16", "-g"], timeout=120)
    if r.returncode != 0:
        return False
    return "cuda" in (r.stdout + r.stderr) or "metal" in (r.stdout + r.stderr)


def assert_cpu_gpu_logits_and_greedy(tmp_path, fixture: str):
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


def assert_real_model_logits_vs_llama_cpp(tmp_path, arch: str):
    if not MODEL_ROOT:
        pytest.skip("set MODEL_ROOT to test real GGUF model files")
    if arch not in GRAPH_ARCHES:
        pytest.skip(f"{arch}: graph runtime not implemented yet (WIP)")
    if arch not in REAL_MODELS:
        pytest.skip(f"no local {arch} model under {MODEL_ROOT}")
    debug = _find_llama_debug()
    if not debug:
        pytest.skip("build llama-debug or set LLAMA_DEBUG_BIN to compare logits")
    model = REAL_MODELS[arch]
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
