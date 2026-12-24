"""Shared helpers for per-architecture model tests."""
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

_LOCK = str(pathlib.Path(tempfile.gettempdir()) / f"tinyllama_pytest_{os.getpid()}.lock")

MODEL_ROOT = os.environ.get("MODEL_ROOT")
GRAPH_ARCHES = {"llama", "qwen2", "qwen35", "qwen4exp",
                "falcon-h1", "gemma3", "inkling2", "inkling2_loop"}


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


def smoke_tiny_arch(tmp_path, binaries, fixture: str, arch: str):
    make = gguf_tiny.TINY_BUILDERS[fixture]
    model = make(str(tmp_path / f"{fixture}.gguf"))
    assert_smoke(model, arch, binaries)


def smoke_tiny_gpu_arch(tmp_path, binaries, fixture: str, arch: str):
    _, server = binaries
    make = gguf_tiny.TINY_BUILDERS[fixture]
    model = make(str(tmp_path / f"{fixture}.gguf"))
    r = run([str(server), "-m", model, "-ngl", "-1", "-c", "256",
             "-ub", "16", "-g"], timeout=120)
    out = r.stdout + r.stderr
    if r.returncode != 0 or ("cuda" not in out and "metal" not in out):
        pytest.skip("GPU backend/device unavailable")
    assert_smoke(model, arch, binaries, ngl="-1")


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
            n = struct.unpack("<Q", f.read(8))[0]
            f.read(n)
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
            f.read(4)
            f.read(8)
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
            continue
        arch = _read_arch(path)
        if arch not in GRAPH_ARCHES:
            continue
        if arch not in found or os.path.getsize(path) < os.path.getsize(found[arch]):
            found[arch] = path
    return found


REAL_MODELS = _discover_models(MODEL_ROOT)


def smoke_real_arch(arch: str, binaries):
    if not MODEL_ROOT:
        pytest.skip("set MODEL_ROOT to test real GGUF model files")
    if arch not in GRAPH_ARCHES:
        pytest.skip(f"{arch}: graph runtime not implemented yet (WIP)")
    if arch not in REAL_MODELS:
        pytest.skip(f"no local {arch} model under {MODEL_ROOT}")
    assert_smoke(REAL_MODELS[arch], arch, binaries)
