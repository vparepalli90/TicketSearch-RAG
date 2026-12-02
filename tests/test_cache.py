"""Unit tests for the hybrid cache. No API key needed: run `pytest -q`."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant.cache import HybridCache, identifiers, lexical_similarity  # noqa: E402


@pytest.fixture
def cache(tmp_path):
    c = HybridCache(tmp_path / "c.sqlite", scope="model|v1")
    c.store("How do I fix intermittent 502 errors?", "Lower keep-alive [TICK-004]",
            [{"ticket_id": "TICK-004"}], tokens=900, embedding=np.array([1.0, 0.0, 0.0]))
    return c


def test_exact_hit_ignores_case_and_punctuation(cache):
    hit = cache.lookup_text("how do i fix INTERMITTENT 502 errors")
    assert hit and hit.layer == "exact" and hit.tokens_saved == 900


def test_lexical_hit_on_reordered_words(cache):
    hit = cache.lookup_text("intermittent 502 errors - how to fix?")
    assert hit and hit.layer == "lexical"


def test_identifier_guard_blocks_different_codes(cache):
    assert cache.lookup_text("How do I fix intermittent 504 errors?") is None
    assert cache.lookup_semantic("fix 504 errors", np.array([1.0, 0.0, 0.0])) is None


def test_semantic_hit_above_threshold(cache):
    hit = cache.lookup_semantic("gateway failures 502 at peak", np.array([0.99, 0.05, 0.0]))
    assert hit and hit.layer == "semantic"


def test_semantic_miss_below_threshold(cache):
    assert cache.lookup_semantic("502 something else", np.array([0.5, 0.86, 0.0])) is None


def test_filter_scope_is_respected(cache):
    assert cache.lookup_text("How do I fix intermittent 502 errors?", filter_key="Database") is None


def test_new_data_version_invalidates(tmp_path, cache):
    fresh = HybridCache(cache.db_path, scope="model|v2")
    assert fresh.lookup_text("How do I fix intermittent 502 errors?") is None
    assert fresh.stats().entries == 0


def test_stats_and_clear(cache):
    cache.lookup_text("How do I fix intermittent 502 errors?")
    cache.record_miss()
    s = cache.stats()
    assert s.lookups == 2 and s.hits["exact"] == 1 and s.tokens_saved == 900
    cache.clear()
    assert cache.stats().entries == 0


def test_helpers():
    assert identifiers("TICK-003 failed with 1205") == {"tick-003", "1205"}
    assert lexical_similarity("ETL job timing out", "timing out ETL job") == 1.0
