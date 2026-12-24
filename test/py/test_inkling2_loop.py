"""Tests for the inkling2_loop architecture."""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pytest

from logits_test_utils import (assert_cpu_gpu_logits_and_greedy,
                               assert_real_model_logits_vs_llama_cpp)
from model_test_utils import (smoke_real_arch, smoke_tiny_arch,
                              smoke_tiny_gpu_arch)

ARCH = "inkling2_loop"
FIXTURE = "inkling2_loop"


def test_tiny_inkling2_loop_graph_and_forward(tmp_path, binaries):
    smoke_tiny_arch(tmp_path, binaries, FIXTURE, ARCH)


@pytest.mark.gpu
def test_tiny_inkling2_loop_gpu_smoke(tmp_path, binaries):
    smoke_tiny_gpu_arch(tmp_path, binaries, FIXTURE, ARCH)


@pytest.mark.models
def test_real_inkling2_loop_smoke(binaries):
    smoke_real_arch(ARCH, binaries)


@pytest.mark.gpu
def test_cpu_vs_gpu_logits_and_greedy(tmp_path):
    assert_cpu_gpu_logits_and_greedy(tmp_path, FIXTURE)


@pytest.mark.models
def test_real_inkling2_loop_logits_vs_llama_cpp(tmp_path):
    assert_real_model_logits_vs_llama_cpp(tmp_path, ARCH)
