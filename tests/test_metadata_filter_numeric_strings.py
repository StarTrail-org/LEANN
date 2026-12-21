"""Regression tests for comparisons of metadata stored as strings."""

from decimal import Decimal

from leann.metadata_filter import MetadataFilterEngine


def _matches(metadata, spec):
    results = [{"id": "doc", "metadata": metadata}]
    return bool(MetadataFilterEngine().apply_filters(results, spec))


def test_float_equality_agrees_with_ordering_against_ints():
    # 1e30 is exactly 1000000000000000019884624838656 as a float, so it
    # is greater than 10**30: == must be false while > is true.
    assert _matches({"score": 1e30}, {"score": {">": 10**30}})
    assert not _matches({"score": 1e30}, {"score": {"==": 10**30}})
    assert _matches({"score": 1e30}, {"score": {"!=": 10**30}})

    # 1e23 is exactly 99999999999999991611392 as a float, below 10**23.
    assert _matches({"score": 1e23}, {"score": {"<": 10**23}})
    assert not _matches({"score": 1e23}, {"score": {"==": 10**23}})

    # Symmetric: integer metadata against a float filter.
    assert _matches({"count": 10**30}, {"count": {"<": 1e30}})
    assert not _matches({"count": 10**30}, {"count": {"==": 1e30}})


def test_float_equality_against_ints_in_membership():
    assert not _matches({"score": 1e30}, {"score": {"in": [10**30]}})
    assert _matches({"score": 1e30}, {"score": {"not_in": [10**30]}})
    assert _matches({"score": 2.0}, {"score": {"in": [2]}})


def test_non_finite_string_readings_keep_exact_equality():
    # Ordering compares "inf" and "Infinity" lexicographically, so
    # equality must not call them equal.
    assert _matches({"label": "Infinity"}, {"label": {"<": "inf"}})
    assert not _matches({"label": "Infinity"}, {"label": {"==": "inf"}})
    assert _matches({"label": "inf"}, {"label": {"==": "inf"}})


def test_decimal_metadata_agrees_with_ordering():
    assert _matches({"score": Decimal("0.1")}, {"score": {"==": 0.1}})
    assert _matches(
        {"timestamp": Decimal("9007199254740993")},
        {"timestamp": {"==": 9007199254740992}},
    )
    assert not _matches(
        {"timestamp": Decimal("9007199254740992")},
        {"timestamp": {"==": 9007199254740993}},
    )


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
