"""
Metadata filtering engine for LEANN search results.

This module provides generic metadata filtering capabilities that can be applied
to search results from any LEANN backend. The filtering supports various
operators for different data types including numbers, strings, booleans, and lists.
"""

import logging
import math
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# Type alias for filter specifications
FilterValue = Union[str, int, float, bool, list]
FilterSpec = dict[str, FilterValue]
MetadataFilters = dict[str, FilterSpec]


class MetadataFilterEngine:
    """
    Engine for evaluating metadata filters against search results.

    Supports various operators for filtering based on metadata fields:
    - Comparison: ==, !=, <, <=, >, >=
    - Membership: in, not_in
    - String operations: contains, starts_with, ends_with
    - Boolean operations: is_true, is_false
    """

    def __init__(self):
        """Initialize the filter engine with supported operators."""
        self.operators = {
            "==": self._equals,
            "!=": self._not_equals,
            "<": self._less_than,
            "<=": self._less_than_or_equal,
            ">": self._greater_than,
            ">=": self._greater_than_or_equal,
            "in": self._in,
            "not_in": self._not_in,
            "contains": self._contains,
            "starts_with": self._starts_with,
            "ends_with": self._ends_with,
            "is_true": self._is_true,
            "is_false": self._is_false,
        }
        self._warned: set[str] = set()

    def warn_once(self, message: str) -> None:
        """Warn about a faulty filter or passage once, not again for every passage or search."""
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)

    def apply_filters(
        self, search_results: list[dict[str, Any]], metadata_filters: Optional[MetadataFilters]
    ) -> list[dict[str, Any]]:
        """
        Apply metadata filters to a list of search results.

        Args:
            search_results: List of result dictionaries, each containing 'metadata' field
            metadata_filters: Dictionary of filter specifications
                Format: {"field_name": {"operator": value}}

        Returns:
            Filtered list of search results
        """
        if not metadata_filters:
            return search_results

        logger.debug(f"Applying filters: {metadata_filters}")
        logger.debug(f"Input results count: {len(search_results)}")

        filters = self.prepare(metadata_filters)
        filtered_results = []
        for result in search_results:
            if self._evaluate_filters(result, filters):
                filtered_results.append(result)

        logger.debug(f"Filtered results count: {len(filtered_results)}")
        return filtered_results

    def prepare(self, filters: MetadataFilters) -> MetadataFilters:
        """Return the same filters, with lists that are quick to search for a value many times."""
        return {
            field: {
                operator: _ValueList(value)
                if operator in ("in", "not_in") and isinstance(value, (list, tuple, set))
                else value
                for operator, value in spec.items()
            }
            if isinstance(spec, dict)
            else spec
            for field, spec in filters.items()
        }

    def _evaluate_filters(self, result: dict[str, Any], filters: MetadataFilters) -> bool:
        """
        Evaluate all filters against a single search result.

        All filters must pass (AND logic) for the result to be included.

        Args:
            result: Full search result dictionary (including metadata, text, etc.)
            filters: Filter specifications to evaluate

        Returns:
            True if all filters pass, False otherwise
        """
        for field_name, filter_spec in filters.items():
            if not self._evaluate_field_filter(result, field_name, filter_spec):
                return False
        return True

    def _evaluate_field_filter(
        self, result: dict[str, Any], field_name: str, filter_spec: FilterSpec
    ) -> bool:
        """
        Evaluate a single field filter against a search result.

        Args:
            result: Full search result dictionary
            field_name: Name of the field to filter on
            filter_spec: Filter specification for this field

        Returns:
            True if the filter passes, False otherwise
        """
        # First check top-level fields, then check metadata
        field_value = result.get(field_name)
        if field_value is None:
            # Try to get from metadata if not found at top level
            metadata = result.get("metadata", {})
            field_value = metadata.get(field_name)

        # Handle missing fields - they fail all filters except existence checks
        if field_value is None:
            logger.debug(f"Field '{field_name}' not found in result or metadata")
            return False

        # A per-field spec must be an operator dict, e.g. {"<=": 5}. Anything
        # else (a bare value such as {"chapter": 5} from --metadata-filters)
        # has no .items() and used to crash the search with AttributeError.
        # Treat it as "does not match", like an unknown operator below.
        if not isinstance(filter_spec, dict):
            self.warn_once(f"Invalid filter spec for field '{field_name}': {filter_spec!r}")
            return False

        # Evaluate each operator in the filter spec
        for operator, expected_value in filter_spec.items():
            if operator not in self.operators:
                self.warn_once(f"Unsupported operator: {operator}")
                return False

            try:
                if not self.operators[operator](field_value, expected_value):
                    logger.debug(
                        "Filter failed: %s %s %s (actual: %s)",
                        field_name,
                        operator,
                        expected_value,
                        field_value,
                    )
                    return False
            except Exception as e:
                self.warn_once(
                    f"Error evaluating filter {field_name} {operator} {expected_value}: {e}"
                )
                return False

        return True

    # Comparison operators
    def _equals(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value equals expected value."""
        return self._values_equal(field_value, expected_value)

    def _not_equals(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value does not equal expected value."""
        return not self._values_equal(field_value, expected_value)

    def _less_than(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is less than expected value."""
        return self._numeric_compare(field_value, expected_value, lambda a, b: a < b)

    def _less_than_or_equal(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is less than or equal to expected value."""
        return self._numeric_compare(field_value, expected_value, lambda a, b: a <= b)

    def _greater_than(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is greater than expected value."""
        return self._numeric_compare(field_value, expected_value, lambda a, b: a > b)

    def _greater_than_or_equal(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is greater than or equal to expected value."""
        return self._numeric_compare(field_value, expected_value, lambda a, b: a >= b)

    # Membership operators
    def _in(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is in the expected list/collection."""
        if not isinstance(expected_value, (list, tuple, set)):
            raise ValueError("'in' operator requires a list, tuple, or set")
        candidates = (
            expected_value if isinstance(expected_value, _ValueList) else _ValueList(expected_value)
        )
        items = field_value if isinstance(field_value, (list, tuple, set)) else [field_value]
        return any(
            self._values_equal(item, candidate)
            for item in items
            for candidate in candidates.that_may_equal(item)
        )

    def _not_in(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is not in the expected list/collection."""
        if not isinstance(expected_value, (list, tuple, set)):
            raise ValueError("'not_in' operator requires a list, tuple, or set")
        return not self._in(field_value, expected_value)

    # String operators
    def _contains(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value contains the expected substring."""
        field_str = str(field_value)
        expected_str = str(expected_value)
        return expected_str in field_str

    def _starts_with(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value starts with the expected prefix."""
        field_str = str(field_value)
        expected_str = str(expected_value)
        return field_str.startswith(expected_str)

    def _ends_with(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value ends with the expected suffix."""
        field_str = str(field_value)
        expected_str = str(expected_value)
        return field_str.endswith(expected_str)

    # Boolean operators
    def _is_true(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is truthy."""
        return bool(field_value)

    def _is_false(self, field_value: Any, expected_value: Any) -> bool:
        """Check if field value is falsy."""
        return not bool(field_value)

    # Helper methods
    def _numeric_compare(self, field_value: Any, expected_value: Any, compare_func) -> bool:
        """
        Helper for numeric comparisons with type coercion.

        Args:
            field_value: Value from metadata
            expected_value: Value to compare against
            compare_func: Comparison function to apply

        Returns:
            Result of comparison
        """
        try:
            if self._has_underscore(field_value) or self._has_underscore(expected_value):
                return compare_func(str(field_value), str(expected_value))

            both_strings = isinstance(field_value, str) and isinstance(expected_value, str)
            mixed_integer = (isinstance(field_value, str) and isinstance(expected_value, int)) or (
                isinstance(field_value, int) and isinstance(expected_value, str)
            )
            if both_strings or mixed_integer:
                try:
                    field_decimal = Decimal(field_value)
                    expected_decimal = Decimal(expected_value)
                    if field_decimal.is_finite() and expected_decimal.is_finite():
                        return compare_func(field_decimal, expected_decimal)
                except InvalidOperation:
                    pass
                if both_strings:
                    return compare_func(field_value, expected_value)

            # Numeric comparison - attempt to convert to float
            field_num = (
                float(field_value) if not isinstance(field_value, (int, float)) else field_value
            )
            expected_num = (
                float(expected_value)
                if not isinstance(expected_value, (int, float))
                else expected_value
            )

            return compare_func(field_num, expected_num)
        except (ValueError, TypeError):
            # Fall back to string comparison if numeric conversion fails
            return compare_func(str(field_value), str(expected_value))

    def _values_equal(self, field_value: Any, expected_value: Any) -> bool:
        """
        Equality consistent with the ordering operators.

        Metadata values often arrive as strings (JSONL/frontmatter) while
        filters arrive as JSON numbers, and the ordering operators already
        compare such values numerically (see _numeric_compare). Plain
        Python equality would call "10" >= 10 and "10" <= 10 true while
        "10" == 10 is false, so equality and membership apply the same
        numeric reading: values that are numerically equal as Decimals
        count as equal. Exact Python equality still wins first, booleans
        are never read as numeric strings, and non-numeric strings keep
        exact comparison ("2024-01-01" != "2024-1-1").
        """
        try:
            if bool(field_value == expected_value):
                return True
        except (TypeError, ValueError):
            pass

        if isinstance(field_value, bool) or isinstance(expected_value, bool):
            return False

        if isinstance(field_value, (list, tuple)) and isinstance(expected_value, (list, tuple)):
            return len(field_value) == len(expected_value) and all(
                self._values_equal(item, candidate)
                for item, candidate in zip(field_value, expected_value, strict=True)
            )

        field_decimal = self._as_decimal(field_value)
        expected_decimal = self._as_decimal(expected_value)
        if field_decimal is None or expected_decimal is None:
            return False

        if isinstance(field_value, str) and isinstance(expected_value, str):
            # Ordering falls back to lexicographic comparison when a
            # string's Decimal reading is not finite ("inf" vs
            # "Infinity"), so equality stays exact for those readings;
            # identical strings already matched above.
            return (
                field_decimal.is_finite()
                and expected_decimal.is_finite()
                and field_decimal == expected_decimal
            )

        if not (field_decimal.is_finite() and expected_decimal.is_finite()):
            return field_decimal == expected_decimal

        if field_decimal == expected_decimal:
            return True

        # Pairs the ordering operators route through float() (anything
        # involving a float or a Decimal) also accept equality under
        # that same reading, e.g. "0.1" against the float 0.1, whose
        # exact binary value is not the Decimal 0.1. The conversion
        # mirrors _numeric_compare (int/float values pass through, so
        # int/float comparison stays exact). Finite values only, so
        # "1e999" does not collapse into infinity.
        if isinstance(field_value, (float, Decimal)) or isinstance(
            expected_value, (float, Decimal)
        ):
            try:
                field_num = (
                    field_value if isinstance(field_value, (int, float)) else float(field_value)
                )
                expected_num = (
                    expected_value
                    if isinstance(expected_value, (int, float))
                    else float(expected_value)
                )
            except (OverflowError, ValueError, TypeError):
                return False
            return (
                math.isfinite(field_num)
                and math.isfinite(expected_num)
                and field_num == expected_num
            )
        return False

    @staticmethod
    def _as_decimal(value: Any) -> Optional[Decimal]:
        """Return the Decimal reading of a numeric value, or None if not numeric."""
        if isinstance(value, bool):
            return None
        if isinstance(value, Decimal):
            return value
        if isinstance(value, int):
            return Decimal(value)
        if isinstance(value, float):
            # Exact binary value, not Decimal(str(value)): the str
            # reading rounds 1e30 to 10**30, which would call
            # 1e30 == 10**30 while the ordering operators (exact
            # int/float comparison) say 1e30 > 10**30.
            return Decimal(value)
        if isinstance(value, str):
            if MetadataFilterEngine._has_underscore(value):
                return None
            try:
                return Decimal(value)
            except InvalidOperation:
                return None
        return None

    @staticmethod
    def _has_underscore(value: Any) -> bool:
        """
        Whether a value is a string with an underscore, which is never read as a number.

        Decimal() and float() skip underscores, so the distinct labels "1_12" and
        "11_2" would both read as 112.
        """
        return isinstance(value, str) and "_" in value


class _ValueList(list):
    """
    The values of an `in` or `not_in` filter, grouped by what they may equal.

    Comparing a field with every value takes microseconds for each of them, which adds up when a
    long list is checked on every passage of an index. Two texts or numbers that
    MetadataFilterEngine._values_equal() calls equal have the same key here, so it needs to
    compare only the values that share the field's key.
    """

    def __init__(self, values: Iterable[Any]):
        super().__init__(values)
        self._by_key: dict[Any, list[Any]] = {}
        self._without_key: list[Any] = []
        for value in self:
            if isinstance(value, (str, int, float)):
                self._by_key.setdefault(self._key(value), []).append(value)
            else:
                self._without_key.append(value)

    def that_may_equal(self, value: Any) -> list[Any]:
        """Return every value of the list that may equal the given one."""
        if not isinstance(value, (str, int, float)):
            return self
        return self._by_key.get(self._key(value), []) + self._without_key

    @staticmethod
    def _key(value: Any) -> Any:
        """Return the nearest float for a number, also one written as text, or the value itself."""
        number = MetadataFilterEngine._as_decimal(value)
        return value if number is None or number.is_nan() else float(number)
