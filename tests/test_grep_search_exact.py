import json
from types import SimpleNamespace

import pytest
from leann.api import LeannSearcher, PassageManager
from leann.metadata_filter import MetadataFilterEngine


@pytest.fixture
def searcher(tmp_path):
    shard = tmp_path / "passages.jsonl"
    passages = [
        {"id": "regex", "text": "release v1x2"},
        {"id": "metadata", "text": "Release schedule", "metadata": {"filename": "release v1.2"}},
        {"id": "once", "text": "Release V1.2"},
        {"id": "twice", "text": "release v1.2 replaces RELEASE V1.2"},
        {"id": "escaped", "text": 'flag "--café"'},
    ]
    shard.write_text("".join(json.dumps(passage) + "\n" for passage in passages), encoding="utf-8")
    searcher = LeannSearcher.__new__(LeannSearcher)
    searcher.passage_manager = SimpleNamespace(passage_files={"test": str(shard)})
    return searcher


def test_grep_search_matches_only_literal_passage_text(searcher):
    results = searcher.search("release v1.2", use_grep=True)

    assert [(result.id, result.score) for result in results] == [("twice", 2.0), ("once", 1.0)]


def test_grep_search_matches_decoded_json_text(searcher):
    results = searcher.search('"--café"', use_grep=True)

    assert [(result.id, result.score) for result in results] == [("escaped", 1.0)]


@pytest.fixture
def filtered_searcher(tmp_path):
    shard = tmp_path / "passages.jsonl"
    passages = [
        {"id": "drop-high", "text": "harbor harbor harbor", "metadata": {"lane": "drop"}},
        {"id": "keep-low", "text": "harbor", "metadata": {"lane": "keep"}},
        {"id": "keep-miss", "text": "unrelated", "metadata": {"lane": "keep"}},
    ]
    shard.write_text("".join(json.dumps(passage) + "\n" for passage in passages), encoding="utf-8")
    searcher = LeannSearcher.__new__(LeannSearcher)
    manager = SimpleNamespace(
        passage_files={"test": str(shard)},
        filter_engine=MetadataFilterEngine(),
    )
    manager.filter_search_results = PassageManager.filter_search_results.__get__(manager)
    searcher.passage_manager = manager
    return searcher


def test_grep_search_applies_metadata_filters_before_top_k(filtered_searcher):
    results = filtered_searcher.search(
        "harbor",
        use_grep=True,
        top_k=1,
        metadata_filters={"lane": {"==": "keep"}},
    )

    assert [(result.id, result.score) for result in results] == [("keep-low", 1.0)]
