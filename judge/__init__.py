"""Hidden judge for the fused linear cross-entropy environment.

Never visible to the agent. Layout assumptions (override with env vars):
  JUDGE_TESTS_DIR  directory holding common.py / reference.py (default: <repo>/env/workspace/tests, else /workspace/tests)
  JUDGE_DATA_DIR   precomputed float64 references (default: <repo>/judge/data)
  JUDGE_SEED_SALT  secret salt from which hidden seeds are derived
"""
import os
import sys

JUDGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(JUDGE_DIR)


def _first_existing(*candidates):
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return candidates[-1]


TESTS_DIR = _first_existing(os.environ.get("JUDGE_TESTS_DIR"),
                            os.path.join(REPO_DIR, "env", "workspace", "tests"),
                            "/workspace/tests")
DATA_DIR = os.environ.get("JUDGE_DATA_DIR") or os.path.join(JUDGE_DIR, "data")
DEFAULT_SALT = "CHANGE-ME-public-demo-salt"

if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)


def get_salt() -> str:
    return os.environ.get("JUDGE_SEED_SALT", DEFAULT_SALT)


def salt_is_default() -> bool:
    return get_salt() == DEFAULT_SALT
