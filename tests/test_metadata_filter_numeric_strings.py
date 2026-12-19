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


def test_numeric_strings_equal_their_numeric_value():
    results = [{"id": "ten", "metadata": {"chapter": "10"}}]
    engine = MetadataFilterEngine()

    # A value that satisfies >= 10 and <= 10 must also satisfy == 10.
    assert [r["id"] for r in engine.apply_filters(results, {"chapter": {">=": 10}})] == ["ten"]
    assert [r["id"] for r in engine.apply_filters(results, {"chapter": {"<=": 10}})] == ["ten"]
    assert [r["id"] for r in engine.apply_filters(results, {"chapter": {"==": 10}})] == ["ten"]
    assert engine.apply_filters(results, {"chapter": {"!=": 10}}) == []
    assert [r["id"] for r in engine.apply_filters(results, {"chapter": {"==": "10.0"}})] == ["ten"]


def test_numeric_string_equality_is_symmetric():
    engine = MetadataFilterEngine()

    assert engine.apply_filters(
        [{"id": "int", "metadata": {"chapter": 10}}], {"chapter": {"==": "10"}}
    )
    assert engine.apply_filters(
        [{"id": "float", "metadata": {"score": "2.50"}}], {"score": {"==": 2.5}}
    )
    assert engine.apply_filters(
        [{"id": "exp", "metadata": {"count": "1e3"}}], {"count": {"==": 1000}}
    )


def test_numeric_string_membership():
    engine = MetadataFilterEngine()
    results = [
        {"id": "scalar", "metadata": {"chapter": "10"}},
        {"id": "list", "metadata": {"chapters": ["10", "x"]}},
        {"id": "other", "metadata": {"chapter": "11"}},
    ]

    matched = engine.apply_filters(results, {"chapter": {"in": [10]}})
    assert [r["id"] for r in matched] == ["scalar"]

    matched = engine.apply_filters(results, {"chapters": {"in": [10]}})
    assert [r["id"] for r in matched] == ["list"]

    matched = engine.apply_filters(results, {"chapter": {"not_in": [10]}})
    assert [r["id"] for r in matched] == ["other"]


def test_numeric_string_equality_keeps_large_integer_precision():
    lower = 1_767_225_600_000_000_000
    higher = lower + 1
    results = [{"id": "string", "metadata": {"timestamp": str(higher)}}]
    engine = MetadataFilterEngine()

    assert engine.apply_filters(results, {"timestamp": {"==": higher}})
    assert engine.apply_filters(results, {"timestamp": {"==": lower}}) == []


def test_non_numeric_strings_keep_exact_equality():
    engine = MetadataFilterEngine()
    results = [
        {"id": "date", "metadata": {"date": "2024-01-01"}},
        {"id": "word", "metadata": {"chapter": "ten"}},
    ]

    assert engine.apply_filters(results, {"date": {"==": "2024-1-1"}}) == []
    assert engine.apply_filters(results, {"chapter": {"==": 10}}) == []
    assert [r["id"] for r in engine.apply_filters(results, {"date": {"==": "2024-01-01"}})] == [
        "date"
    ]


def test_booleans_are_not_read_as_numeric_strings():
    engine = MetadataFilterEngine()
    results = [{"id": "doc", "metadata": {"is_published": True}}]

    assert [r["id"] for r in engine.apply_filters(results, {"is_published": {"==": True}})] == [
        "doc"
    ]
    assert engine.apply_filters(results, {"is_published": {"==": "1"}}) == []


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
