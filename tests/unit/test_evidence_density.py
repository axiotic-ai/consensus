"""Tests for inject_evidence_density."""

from consensus.diffusion.state_io import inject_evidence_density


def test_basic_density():
    claim = {
        "sources": [
            {"source_id": "expert_1", "quote": "hello world"},
            {"source_id": "expert_1", "quote": "one two three"},
            {"source_id": "expert_2", "quote": "four"},
        ]
    }
    inject_evidence_density(claim)
    assert claim["evidence_density"] == {
        "expert_1": {"passage_count": 2, "word_count": 5},
        "expert_2": {"passage_count": 1, "word_count": 1},
    }


def test_empty_sources():
    claim = {"sources": []}
    inject_evidence_density(claim)
    assert "evidence_density" not in claim


def test_no_sources_key():
    claim = {}
    inject_evidence_density(claim)
    assert "evidence_density" not in claim


def test_system_sources_filtered():
    claim = {
        "sources": [
            {"source_id": "system", "quote": "ignored"},
            {"source_id": "system_resolution", "quote": "also ignored"},
            {"source_id": "expert_1", "quote": "kept"},
        ]
    }
    inject_evidence_density(claim)
    assert claim["evidence_density"] == {
        "expert_1": {"passage_count": 1, "word_count": 1},
    }


def test_no_quote():
    claim = {"sources": [{"source_id": "expert_1"}]}
    inject_evidence_density(claim)
    assert claim["evidence_density"]["expert_1"]["word_count"] == 0
