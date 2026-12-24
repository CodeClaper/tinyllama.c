"""Integration tests for model architectures.

Two layers:
  * synthetic tiny GGUF fixtures generated locally (no external models needed)
  * optional real local models under MODEL_ROOT, skipped when unavailable
"""
from __future__ import annotations

import glob
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_tiny

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
CHAT = SRC / "chat"
SERVER = SRC / "server"
TESTBIN = SRC / "test"

SYNTH_ARCHES = [
    ("llama", "llama"),
    ("qwen2", "qwen2"),
    ("qwen35", "qwen35"),
    ("gemma3", "gemma3"),
    ("falcon_h1", "falcon-h1"),
    ("inkling2", "inkling2"),
    ("inkling2_loop", "inkling2_loop"),
    ("qwen4exp", "qwen4exp"),
]


@pytest.fixture(scope="session")
def binaries():
    if not (CHAT.exists() and SERVER.exists() and TESTBIN.exists()):
        subprocess.run(["make", "-C", str(SRC), "-j2", "chat", "server", "test"],
                       check=True, timeout=600)
    return CHAT, SERVER


_LOCK = str(pathlib.Path(tempfile.gettempdir()) / f"tinyllama_pytest_{os.getpid()}.lock")


def run(cmd: list[str], timeout: int = 120):
    env = os.environ.copy()
    env.setdefault("TINY_LLAMA_LOCK", _LOCK)
    return subprocess.run(cmd, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=timeout,
                         env=env)


def assert_smoke(model: str, arch: str, binaries, ngl: str = "0"):
    chat, server = binaries
    r = run([str(server), "-m", model, "-ngl", ngl, "-c", "256",
             "-ub", "16", "-g"], timeout=120)
    assert r.returncode == 0, (
        f"{arch}: graph build failed (rc={r.returncode})\n"
        f"stdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}")
    assert "Graph workflow" in r.stdout

    r = run([str(chat), "-m", model, "-ngl", ngl, "-c", "256",
             "-ub", "16", "-n", "2", "-T", "2", "-t", "0",
             "-i", "Hello"], timeout=180)
    assert r.returncode == 0, (
        f"{arch}: forward smoke failed (rc={r.returncode})\n"
        f"stdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}")
    assert "Forward pass failed" not in (r.stdout + r.stderr)


@pytest.mark.parametrize("fixture,arch", SYNTH_ARCHES,
                         ids=[a for a, _ in SYNTH_ARCHES])
def test_tiny_arch_graph_and_forward(tmp_path, binaries, fixture, arch):
    make = gguf_tiny.TINY_BUILDERS[fixture]
    model = make(str(tmp_path / f"{fixture}.gguf"))
    assert_smoke(model, arch, binaries)


@pytest.mark.gpu
@pytest.mark.parametrize("fixture,arch", SYNTH_ARCHES,
                         ids=[a for a, _ in SYNTH_ARCHES])
def test_tiny_gpu_smoke(tmp_path, binaries, fixture, arch):
    chat, server = binaries
    make = gguf_tiny.TINY_BUILDERS[fixture]
    model = make(str(tmp_path / f"{fixture}.gguf"))
    r = run([str(server), "-m", model, "-ngl", "-1", "-c", "256",
             "-ub", "16", "-g"], timeout=120)
    out = r.stdout + r.stderr
    if r.returncode != 0 or ("cuda" not in out and "metal" not in out):
        pytest.skip("GPU backend/device unavailable")
    assert_smoke(model, arch, binaries, ngl="-1")


def test_dump_tool_tokens_and_logits(tmp_path, binaries):
    make = gguf_tiny.TINY_BUILDERS["llama"]
    model = make(str(tmp_path / "llama.gguf"))
    r = run([str(TESTBIN), "-m", model, "-ngl", "0", "-c", "128",
             "-ub", "16", "-n", "2", "-i", "Hello", "--dump-tokens",
             "--dump-logits", "--logits-top", "4", "--dump-text"], timeout=120)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert any(line.startswith("prompt_tokens: ") for line in lines)
    assert any(line.startswith("generated_tokens: ") for line in lines)
    assert sum(1 for line in lines if line.startswith("logit ")) == 4
    assert any(line.startswith("text: ") for line in lines)


def test_unknown_architecture_rejected(tmp_path, binaries):
    _, server = binaries
    model = gguf_tiny.make_unknown_arch(str(tmp_path / "unknown.gguf"))
    r = run([str(server), "-m", model, "-i"], timeout=60)
    assert r.returncode != 0
    assert "Unknown architecture" in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# Optional real local models (MODEL_ROOT; skipped when unavailable)
# ---------------------------------------------------------------------------

MODEL_ROOT = os.environ.get("MODEL_ROOT")
REAL_ARCHES = [
    "llama", "qwen2", "qwen35", "qwen4exp", "falcon-h1",
    "gemma3", "inkling2", "inkling2_loop", "deepseek2", "falcon",
]
GRAPH_ARCHES = {"llama", "qwen2", "qwen35", "qwen4exp",
                "falcon-h1", "gemma3", "inkling2", "inkling2_loop"}


def _read_arch(path: str) -> str | None:
    """Read general.architecture from a GGUF header using only stdlib."""
    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n)

    def skip_val(f, t):
        if t in (0, 1, 7):
            f.read(1)
        elif t in (2, 3):
            f.read(2)
        elif t in (4, 5, 6):
            f.read(4)
        elif t in (10, 11, 12):
            f.read(8)
        elif t == 8:
            n = struct.unpack("<Q", f.read(8))[0]; f.read(n)
        elif t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n):
                skip_val(f, et)
        else:
            raise ValueError(t)

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)  # version
            f.read(8)  # n_tensor
            n_kv = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n_kv):
                k = read_str(f).decode("utf-8", "replace")
                t = struct.unpack("<I", f.read(4))[0]
                if k == "general.architecture":
                    return read_str(f).decode("utf-8", "replace")
                skip_val(f, t)
    except Exception:
        return None
    return None


def _discover_models(root: str | None) -> dict[str, str]:
    found: dict[str, str] = {}
    if not root or not os.path.isdir(root):
        return found
    for path in glob.glob(os.path.join(root, "**", "*.gguf"), recursive=True):
        base = os.path.basename(path)
        if "-0000" in base and "-of-" in base and "-00001-of-" not in base:
            continue  # skip secondary split shards
        arch = _read_arch(path)
        if arch not in GRAPH_ARCHES:
            continue
        if arch not in found or os.path.getsize(path) < os.path.getsize(found[arch]):
            found[arch] = path
    return found


REAL_MODELS = _discover_models(MODEL_ROOT)


@pytest.mark.models
@pytest.mark.parametrize("arch", REAL_ARCHES)
def test_real_model_smoke(arch, binaries):
    if not MODEL_ROOT:
        pytest.skip("set MODEL_ROOT to test real GGUF model files")
    if arch not in GRAPH_ARCHES:
        pytest.skip(f"{arch}: graph runtime not implemented yet (WIP)")
    if arch not in REAL_MODELS:
        pytest.skip(f"no local {arch} model under {MODEL_ROOT}")
    assert_smoke(REAL_MODELS[arch], arch, binaries)
