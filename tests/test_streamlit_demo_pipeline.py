from apps.streamlit_demo.guided_pipeline import source_level_metrics


def test_source_level_metrics_collapse_duplicate_passages_before_ranking():
    metrics = source_level_metrics(
        ["intro.md", "intro.md", "retrieval.py"],
        {"retrieval.py"},
    )

    assert metrics == {
        "retrieved_sources": ["intro.md", "retrieval.py"],
        "recall": 1.0,
        "precision": 0.5,
        "reciprocal_rank": 0.5,
    }


def test_source_level_metrics_return_zero_when_no_results_match():
    metrics = source_level_metrics(["intro.md"], {"retrieval.py"})

    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0
