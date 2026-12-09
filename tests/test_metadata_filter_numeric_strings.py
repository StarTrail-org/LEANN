"""Regression tests for comparisons of metadata stored as strings."""

from leann.metadata_filter import MetadataFilterEngine


def test_numeric_strings_compare_by_value():
    results = [
        {"id": "ten", "metadata": {"chapter": "10"}},
        {"id": "two", "metadata": {"chapter": "2"}},
        {"id": "negative", "metadata": {"chapter": "-3"}},
    ]

    matched = MetadataFilterEngine().apply_filters(results, {"chapter": {">": "2"}})

    assert [result["id"] for result in matched] == ["ten"]


def test_non_numeric_strings_keep_lexical_comparison():
    results = [
        {"id": "early", "metadata": {"date": "2024-01-01"}},
        {"id": "late", "metadata": {"date": "2025-01-01"}},
    ]

    matched = MetadataFilterEngine().apply_filters(results, {"date": {">": "2024-12-31"}})

    assert [result["id"] for result in matched] == ["late"]


def test_large_integers_keep_their_order_across_string_and_integer_metadata():
    lower = 1_767_225_600_000_000_000
    higher = lower + 1
    results = [
        {"id": "integer", "metadata": {"timestamp": lower}},
        {"id": "string", "metadata": {"timestamp": str(higher)}},
    ]
    engine = MetadataFilterEngine()

    above_lower = engine.apply_filters(results, {"timestamp": {">": lower}})
    below_higher = engine.apply_filters(results, {"timestamp": {"<": str(higher)}})

    assert [result["id"] for result in above_lower] == ["string"]
    assert [result["id"] for result in below_higher] == ["integer"]
