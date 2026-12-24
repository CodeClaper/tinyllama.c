from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model_test_utils import CHAT, SERVER, TESTBIN


@pytest.fixture(scope="session")
def binaries():
    if not (CHAT.exists() and SERVER.exists() and TESTBIN.exists()):
        subprocess.run(["make", "-C", str(SERVER.parent), "-j2", "chat", "server", "test"],
                       check=True, timeout=600)
    return CHAT, SERVER
