# SPDX-License-Identifier: Apache-2.0
"""Adding a write's new columns to an existing table.

With ``schema_mode="merge"``, an append or upsert whose input carries columns
the table lacks adds them to the table first, as nullable columns that read as
null for every existing row. Only top-level columns are added. A column both
schemas share is left to the backend exactly as it is in ``"error"`` mode,
because LanceDB already casts compatible types on the way in -- a
``list<float>`` vector into a ``fixed_size_list`` column, say -- and refusing
any type difference up front would reject writes that work today.

The columns go in *before* the data is written, not at commit. Lance binds
field IDs when it writes a fragment, so a fragment cannot carry a column the
dataset does not know about yet. (Ray's Iceberg sink evolves at the start of a
write for the same reason; its Delta sink can wait for the commit only because
Delta writes plain Parquet.) Two consequences follow, and the README states
both:

* adding columns is a commit of its own, so the table gains one more version
  than the write alone would give it;
* if the write then fails, the new columns stay, all null. A retry finds them
  already there and adds nothing, so retries converge.

The fragment path adds them on the driver, from the input's schema, before any
fragment is written. The table API path adds them in the write tasks, from the
rows each task is about to write: the schema Ray reports to the driver is the
one entering the write operator, which predates any ``map_batches`` Ray fused
into it. Several tasks may then try to add the same columns at once, which
:func:`evolve_table` accepts.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Optional

import pyarrow as pa

logger = logging.getLogger(__name__)

__all__ = [
    "SchemaDiff",
    "SchemaMode",
    "diff_schema",
    "evolve_table",
    "new_columns_error",
    "validate_schema_mode",
    "with_declared_types",
]

SchemaMode = Literal["error", "merge"]

SCHEMA_MODES = ("error", "merge")


def validate_schema_mode(schema_mode: str) -> None:
    if schema_mode not in SCHEMA_MODES:
        raise ValueError(f"schema_mode must be 'error' or 'merge', got {schema_mode!r}")


@dataclass(frozen=True)
class SchemaDiff:
    """Top-level columns an input has that a table does not."""

    new_fields: tuple[pa.Field, ...]

    @property
    def new_names(self) -> list[str]:
        return [field.name for field in self.new_fields]

    def __bool__(self) -> bool:
        return bool(self.new_fields)


def diff_schema(table_schema: pa.Schema, input_schema: pa.Schema) -> SchemaDiff:
    """The input's columns that ``table_schema`` lacks, in input order."""
    existing = set(table_schema.names)
    return SchemaDiff(
        tuple(field for field in input_schema if field.name not in existing)
    )


def new_columns_error(table: str, diff: SchemaDiff) -> ValueError:
    """The error for an input with columns the table lacks, in ``error`` mode."""
    return ValueError(
        f"The input has column(s) {diff.new_names} that table {table!r} does "
        "not. Pass schema_mode='merge' to add them to the table (existing rows "
        "read them as null), or drop them from the input."
    )


def with_declared_types(schema: pa.Schema, declared: Optional[pa.Schema]) -> pa.Schema:
    """Take each field's type from ``declared`` where it lists the field.

    The columns come from ``schema`` -- what the rows carry -- and only their
    types from ``declared``. A caller's ``schema=`` can then choose the type a
    new column gets (``float32`` for rows that carry ``float64``, say) without
    listing every column, and a column it lists that the rows lack is not added.
    """
    if declared is None:
        return schema
    return pa.schema(
        [
            declared.field(field.name) if field.name in declared.names else field
            for field in schema
        ]
    )


def _holds_null_type(data_type: pa.DataType) -> bool:
    """Whether ``data_type`` is ``null`` or has ``null`` anywhere inside it."""
    if pa.types.is_null(data_type):
        return True
    if pa.types.is_dictionary(data_type):
        # A dictionary reports no child fields; its values type is separate.
        return _holds_null_type(data_type.value_type)
    return any(
        _holds_null_type(data_type.field(i).type) for i in range(data_type.num_fields)
    )


def evolve_table(
    open_table: Callable[[], Any], input_schema: pa.Schema, *, table_name: str
) -> list[str]:
    """Add the input's new columns to the table, returning the names added.

    ``open_table`` must return a fresh handle each call: if another writer adds
    the same columns between this function reading the schema and adding them,
    the add fails, and the only way to tell that race from a genuine failure is
    to read the schema again. A column that arrived that way is accepted when
    its type matches, and is an error when it does not -- the write would fail
    on the cast anyway, and this names the column. If the other writer added
    only some of them, the rest are added in another round.

    New columns are added as nullable whatever the input says, because every
    row already in the table holds null for them. A new column whose type is,
    or contains, Arrow's ``null`` (inferred from values that were all null or
    all empty lists) is refused.
    """
    table = open_table()
    diff = diff_schema(table.schema, input_schema)
    if not diff:
        return []

    untyped = [field for field in diff.new_fields if _holds_null_type(field.type)]
    if untyped:
        # Arrow infers ``null`` for a column whose values are all null, and
        # ``list<null>`` for one whose lists are all empty. Added with such a
        # type, the column could never hold a value, and a rerun would find it
        # present and leave it so.
        inferred = ", ".join(f"{field.name}: {field.type}" for field in untyped)
        raise ValueError(
            f"Column(s) {[field.name for field in untyped]} are new to table "
            f"{table_name!r}, but there is no type to add them with: Arrow "
            f"inferred {inferred} from values that were all null or empty. "
            "Pass schema=... listing their types."
        )

    fields = [field.with_nullable(True) for field in diff.new_fields]
    try:
        table.add_columns(pa.schema(fields))
    except Exception as error:
        current = open_table().schema
        arrived = [field for field in fields if field.name in current.names]
        if not arrived:
            # Nothing changed underneath this write, so the failure is its own.
            raise
        mismatched = [
            f"{field.name} (table has {current.field(field.name).type}, "
            f"input has {field.type})"
            for field in arrived
            if not current.field(field.name).type.equals(field.type)
        ]
        if mismatched:
            raise ValueError(
                f"Column(s) were added to table {table_name!r} by another writer "
                f"while this write was adding them, with different types: "
                f"{', '.join(mismatched)}. If the other writer was another task "
                "of this write, the rows' inferred types differ between tasks; "
                "pass schema=... listing the new columns' types."
            ) from error
        logger.info(
            "Column(s) %s were added to %s by another writer; continuing.",
            [field.name for field in arrived],
            table_name,
        )
        if len(arrived) < len(fields):
            # The other writer added only some of them, and this add failed on
            # those. The rest still need adding; each round has fewer left, so
            # this ends.
            return evolve_table(open_table, input_schema, table_name=table_name)
        return []

    logger.info(
        "Added column(s) %s to %s for schema_mode='merge'.",
        diff.new_names,
        table_name,
    )
    return diff.new_names
