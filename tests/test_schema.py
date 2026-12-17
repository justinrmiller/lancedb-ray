"""Unit tests for the column-adding helpers behind ``schema_mode="merge"``.

No Ray here: these drive :func:`evolve_table` against a stand-in table, which
is the only way to reach the race it handles -- another writer adding the same
column between this one reading the schema and adding it -- deterministically.
"""

from __future__ import annotations

from typing import Any, Optional

import lancedb
import pyarrow as pa
import pytest
from lancedb_ray._schema import (
    diff_schema,
    evolve_table,
    new_columns_error,
    validate_schema_mode,
)

from conftest import make_table

BASE = pa.schema([pa.field("id", pa.int64()), pa.field("label", pa.string())])


def with_fields(*fields: pa.Field) -> pa.Schema:
    return pa.schema(list(BASE) + list(fields))


class TestDiffSchema:
    def test_reports_input_columns_the_table_lacks_in_input_order(self) -> None:
        incoming = pa.schema(
            [
                pa.field("zeta", pa.int32()),
                pa.field("id", pa.int64()),
                pa.field("alpha", pa.float64()),
            ]
        )
        assert diff_schema(BASE, incoming).new_names == ["zeta", "alpha"]

    def test_nothing_new_is_falsy(self) -> None:
        assert not diff_schema(BASE, BASE)

    def test_a_subset_of_the_table_has_nothing_new(self) -> None:
        assert not diff_schema(BASE, pa.schema([pa.field("id", pa.int64())]))

    def test_a_shared_column_of_another_type_is_not_new(self) -> None:
        """Left to the backend, which casts compatible types on the way in."""
        incoming = pa.schema([pa.field("id", pa.int32())])
        assert not diff_schema(BASE, incoming)


class TestValidateSchemaMode:
    @pytest.mark.parametrize("mode", ["error", "merge"])
    def test_accepts_the_two_modes(self, mode: str) -> None:
        validate_schema_mode(mode)

    def test_rejects_anything_else(self) -> None:
        with pytest.raises(ValueError, match="schema_mode must be"):
            validate_schema_mode("evolve")


def test_the_error_names_the_columns_and_the_fix() -> None:
    diff = diff_schema(BASE, with_fields(pa.field("score", pa.float64())))
    message = str(new_columns_error("items", diff))
    assert "['score']" in message
    assert "'items'" in message
    assert "schema_mode='merge'" in message


class StandInTable:
    """Just enough of a LanceDB table for :func:`evolve_table`."""

    def __init__(
        self,
        schema: pa.Schema,
        *,
        fails_with: Optional[Exception] = None,
        concurrent_schema: Optional[pa.Schema] = None,
        failures: Optional[int] = None,
    ) -> None:
        self.schema = schema
        self.added: list[pa.Schema] = []
        self._fails_with = fails_with
        self._concurrent_schema = concurrent_schema
        # How many adds fail before they start working; None means all of them.
        self._failures = failures

    def add_columns(self, transforms: Any) -> None:
        self.added.append(transforms)
        failing = self._failures is None or len(self.added) <= self._failures
        if self._fails_with is not None and failing:
            if self._concurrent_schema is not None:
                self.schema = self._concurrent_schema
            raise self._fails_with
        self.schema = pa.schema(list(self.schema) + list(transforms))


class TestEvolveTable:
    def test_adds_new_columns_as_nullable(self) -> None:
        table = StandInTable(BASE)
        incoming = with_fields(pa.field("score", pa.float64(), nullable=False))

        added = evolve_table(lambda: table, incoming, table_name="items")

        assert added == ["score"]
        (schema,) = table.added
        assert schema.field("score").nullable
        assert schema.field("score").type == pa.float64()

    @pytest.mark.parametrize(
        "inferred",
        [
            pa.null(),
            pa.list_(pa.null()),
            pa.struct([("x", pa.null())]),
            pa.map_(pa.string(), pa.null()),
            pa.dictionary(pa.int8(), pa.null()),
        ],
        ids=["null", "list", "struct", "map", "dictionary"],
    )
    def test_a_column_with_no_type_is_refused(self, inferred: pa.DataType) -> None:
        """All-null values infer ``null``, all-empty lists ``list<null>``."""
        table = StandInTable(BASE)

        with pytest.raises(ValueError, match=r"\['score'\].*schema="):
            evolve_table(
                lambda: table,
                with_fields(pa.field("score", inferred)),
                table_name="items",
            )

        assert table.added == []

    @pytest.mark.parametrize(
        "data_type",
        [
            pa.list_(pa.struct([("name", pa.string())])),
            pa.dictionary(pa.int8(), pa.string()),
        ],
        ids=["list-of-struct", "dictionary"],
    )
    def test_a_null_free_nested_type_is_added(self, data_type: pa.DataType) -> None:
        table = StandInTable(BASE)
        tags = pa.field("tags", data_type)

        assert evolve_table(lambda: table, with_fields(tags), table_name="items") == [
            "tags"
        ]

    def test_nothing_new_adds_nothing(self) -> None:
        table = StandInTable(BASE)
        assert evolve_table(lambda: table, BASE, table_name="items") == []
        assert table.added == []

    def test_columns_another_writer_added_first_are_accepted(self) -> None:
        """The add fails because the column is there now, with our type."""
        evolved = with_fields(pa.field("score", pa.float64()))
        table = StandInTable(
            BASE,
            fails_with=ValueError("Column score already exists in the dataset"),
            concurrent_schema=evolved,
        )

        assert evolve_table(lambda: table, evolved, table_name="items") == []

    def test_a_concurrent_column_of_another_type_names_it(self) -> None:
        table = StandInTable(
            BASE,
            fails_with=ValueError("Column score already exists in the dataset"),
            concurrent_schema=with_fields(pa.field("score", pa.string())),
        )

        with pytest.raises(ValueError, match=r"score \(table has string.*schema="):
            evolve_table(
                lambda: table,
                with_fields(pa.field("score", pa.float64())),
                table_name="items",
            )

    def test_columns_another_writer_added_only_some_of_are_finished(self) -> None:
        """The other writer added ``score``; this one still adds ``rank``."""
        wanted = with_fields(
            pa.field("score", pa.float64()), pa.field("rank", pa.int32())
        )
        table = StandInTable(
            BASE,
            fails_with=ValueError("Column score already exists in the dataset"),
            concurrent_schema=with_fields(pa.field("score", pa.float64())),
            failures=1,
        )

        added = evolve_table(lambda: table, wanted, table_name="items")

        assert added == ["rank"]
        assert table.schema.names == wanted.names
        assert [schema.names for schema in table.added] == [
            ["score", "rank"],
            ["rank"],
        ]

    def test_a_failure_that_is_not_a_race_is_raised_as_is(self) -> None:
        failure = PermissionError("denied")
        table = StandInTable(BASE, fails_with=failure)

        with pytest.raises(PermissionError, match="denied"):
            evolve_table(
                lambda: table,
                with_fields(pa.field("score", pa.float64())),
                table_name="items",
            )

    def test_against_a_real_table_the_existing_rows_read_null(
        self, db_dir: str
    ) -> None:
        db = lancedb.connect(db_dir)
        db.create_table("items", make_table(3))

        evolve_table(
            lambda: db.open_table("items"),
            make_table(0).schema.append(pa.field("score", pa.float64())),
            table_name="items",
        )

        rows = db.open_table("items").to_arrow()
        assert rows.column("score").to_pylist() == [None, None, None]
