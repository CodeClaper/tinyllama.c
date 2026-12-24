from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_tiny
from model_test_utils import TESTBIN, run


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
