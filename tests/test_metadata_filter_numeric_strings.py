"""Regression tests for comparisons of metadata stored as strings."""

import random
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


def test_membership_agrees_with_equality_for_every_value_of_a_list():
    values = [
        *(0, -0.0, 1, 1.0, 10, 0.1, 1e30, 10**30, 2**53, 2**53 + 1, float(2**53)),
        *("0", "1", "1.0", " 1 ", "1_0", "1__0", "1e1", "0.1", "1e30", "1e999", str(2**53 + 1)),
        *("0.1000000000000000055511151231257827021181583404541015625", "\u0661", "", "a", "A"),
        *("inf", "Infinity", "-inf", "nan", "NaN", float("inf"), float("-inf"), float("nan")),
        *(True, False, "True", Decimal("0.1"), Decimal("1.0"), Decimal("1e999"), Decimal("NaN")),
        *("2024-01-01", "2024-1-1", [1, "2"], ["1", 2.0], (1.0, 2), [1], [], None),
    ]
    equal = MetadataFilterEngine()._values_equal

    def check(field, candidates):
        items = field if isinstance(field, (list, tuple)) else [field]
        expected = any(equal(item, candidate) for item in items for candidate in candidates)
        assert _matches({"v": field}, {"v": {"in": candidates}}) == expected, (field, candidates)
        assert _matches({"v": field}, {"v": {"not_in": candidates}}) != expected

    fields = [value for value in values if value is not None]
    for field in [*fields, [[1, 2]], ["a", None]]:
        for candidate in values:
            check(field, [candidate])
    rng = random.Random(0)
    for _ in range(2000):
        field = rng.choice(fields) if rng.random() < 0.5 else rng.sample(values, 3)
        check(field, rng.sample(values, 4))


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


def test_strings_with_underscores_are_not_read_as_numbers():
    # Decimal() and float() skip underscores, so "1_12", "11_2" and "112" all read as 112.
    engine = MetadataFilterEngine()
    results = [
        {"id": section, "metadata": {"section": section}}
        for section in ("1_12", "11_2", "112", "2_1")
    ]

    def matching(spec):
        return [r["id"] for r in engine.apply_filters(results, {"section": spec})]

    assert matching({"==": "1_12"}) == ["1_12"]
    assert matching({"!=": "1_12"}) == ["11_2", "112", "2_1"]
    assert matching({"in": ["1_12"]}) == ["1_12"]
    assert matching({"not_in": ["1_12"]}) == ["11_2", "112", "2_1"]
    # Numeric strings still equal numbers.
    assert matching({"==": 112}) == ["112"]


def test_strings_with_underscores_keep_lexical_ordering():
    assert _matches({"section": "11_2"}, {"section": {"<": "2_1"}})
    assert not _matches({"section": "11_2"}, {"section": {">": "2_1"}})
    # Against a number, like any other string that is not a number.
    assert _matches({"section": "1_12"}, {"section": {"<": 50}})
    assert _matches({"section": "1_12"}, {"section": {"<": 50.5}})
