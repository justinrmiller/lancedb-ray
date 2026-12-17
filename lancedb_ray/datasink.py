# SPDX-License-Identifier: Apache-2.0
"""Ray Data sink for LanceDB tables.

This sink drives writes through LanceDB's public table API (``add`` and
``merge_insert``), which is the only option for Cloud/Enterprise and the right
option locally whenever row-level upsert semantics are needed.

Local append-style writes take a different and much faster route -- workers
write Lance fragments in parallel and the driver commits them as a single
atomic transaction. That path lives in :func:`lancedb_ray.io.write_lancedb`,
which delegates to ``lance-ray``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

import pyarrow as pa
import pyarrow.compute as pc
from ray.data.block import Block, BlockAccessor
from ray.data.datasource import Datasink
from ray.data.datasource.datasink import WriteResult

from ._plan import rows_within_byte_budget, split_arrow_table
from ._retry import (
    RetryPolicy,
    call_with_retry,
    is_arrow_alignment_error,
    is_commit_conflict,
    is_definitely_not_applied,
    is_transient,
)
from ._schema import (
    SchemaMode,
    diff_schema,
    evolve_table,
    new_columns_error,
    validate_schema_mode,
    with_declared_types,
)
from .connection import LanceDBConnectionSpec, connect, list_table_names

if TYPE_CHECKING:
    from ray.data._internal.execution.interfaces import TaskContext

logger = logging.getLogger(__name__)

__all__ = ["LanceDBDatasink", "WriteMode", "WriteStats", "validate_write_args"]

WriteMode = Literal["create", "append", "overwrite", "upsert"]
OnBatchError = Literal["raise", "skip"]

TransformFn = Callable[[pa.Table], pa.Table]

WRITE_MODES = ("create", "append", "overwrite", "upsert")


def validate_write_args(
    mode: str, on: Optional[Union[str, list[str]]]
) -> Optional[list[str]]:
    """Validate mode/key combinations and normalise ``on`` to a list.

    Shared by the datasink and by the fragment write path, which never builds a
    datasink and so needs the same checks applied independently.
    """
    if mode not in WRITE_MODES:
        raise ValueError(f"mode must be one of {WRITE_MODES}, got {mode!r}")
    if mode == "upsert" and not on:
        raise ValueError("mode='upsert' requires 'on' (the key column(s) to match)")
    if on is not None and mode != "upsert":
        raise ValueError(f"'on' is only meaningful for mode='upsert', not {mode!r}")
    if on is None:
        return None
    return [on] if isinstance(on, str) else list(on)


class WriteStats:
    """Per-task tally of what a write actually accomplished."""

    def __init__(
        self, num_rows: int = 0, num_batches: int = 0, num_skipped_rows: int = 0
    ) -> None:
        self.num_rows = num_rows
        self.num_batches = num_batches
        self.num_skipped_rows = num_skipped_rows

    def __repr__(self) -> str:
        return (
            f"WriteStats(num_rows={self.num_rows}, num_batches={self.num_batches}, "
            f"num_skipped_rows={self.num_skipped_rows})"
        )


def _idempotent_retry_predicate(error: BaseException) -> bool:
    """Retry freely: merge-insert is keyed, so re-applying it changes nothing."""
    return is_transient(error) or is_commit_conflict(error)


def _append_retry_predicate(error: BaseException) -> bool:
    """Retry an append only when the write provably did not land.

    ``add`` is not idempotent. A read timeout or a dropped connection is
    ambiguous -- the service may have committed and only the response was lost
    -- so re-sending duplicates every row in the batch, silently. Appends
    therefore retry only on failures that prove nothing was applied, such as a
    refused connection or a rate-limit rejection. Ray does not paper over this
    either: ``retried_map_errors`` is false by default, so a raised error is
    surfaced rather than replayed.
    """
    return is_definitely_not_applied(error) or is_commit_conflict(error)


def _realign(batches: list[pa.RecordBatch], schema: pa.Schema) -> list[pa.RecordBatch]:
    """Copy batches into freshly allocated, correctly aligned buffers.

    Ray blocks are zero-copy views into its object store. A view can start at
    an offset that is fine for Python but violates the alignment arrow-rs
    demands when importing through the C data interface -- decimal128 wants 16
    bytes, and the import panics rather than degrading. ``take`` runs in
    Arrow's own kernels and allocates fresh output, which an IPC round-trip
    does not: reading an IPC stream back is itself zero-copy over the buffer.

    Realigning one batch at a time rather than taking over a single combined
    table matters at the sizes a write task reaches. ``take`` across a table's
    chunks concatenates them, and a 32-bit-offset ``string`` or ``binary``
    column whose combined data passes 2GB overflows those offsets -- a task
    holding ``rows_per_transaction`` rows of image bytes gets there easily. Per
    batch, the concatenation never happens, and peak extra memory is one batch
    rather than the whole task.
    """
    realigned: list[pa.RecordBatch] = []
    for batch in batches:
        indices = pa.array(range(batch.num_rows), pa.int64())
        taken = pc.take(batch, indices)
        # Rebuild against the declared schema: the batches came from separate
        # blocks, and ``RecordBatchReader.from_batches`` requires every batch to
        # match the one schema it advertises.
        realigned.append(pa.RecordBatch.from_arrays(taken.columns, schema=schema))
    return realigned


def _slice_to_ceilings(
    batch: pa.RecordBatch, max_rows: Optional[int], max_bytes: Optional[int]
) -> Iterator[pa.RecordBatch]:
    """Cut one batch into pieces that respect both ceilings.

    A single incoming batch can exceed either limit on its own, so the limits
    have to bound the slices themselves and not merely how many of them
    accumulate before a flush.
    """
    limit = batch.num_rows
    if max_rows is not None:
        limit = min(limit, max_rows)
    if max_bytes is not None:
        limit = min(
            limit, rows_within_byte_budget(batch.num_rows, batch.nbytes, max_bytes)
        )

    if limit >= batch.num_rows:
        yield batch
        return

    for piece in split_arrow_table(batch.num_rows, limit):
        yield batch.slice(piece.start, piece.num_rows)


def _align_to_schema(block: pa.Table, schema: pa.Schema) -> pa.Table:
    """Reorder a block's columns to match ``schema``.

    A task hands every block to LanceDB through one ``RecordBatchReader``, which
    carries a single schema. Ray does not promise that blocks in a dataset share
    a column *order* -- ``from_arrow`` with differently-ordered tables, or a
    ``map_batches`` returning dicts built in varying order, both produce it. If
    a block's fields are in a different order than the declared schema, its
    buffers are read against the wrong fields, which surfaces as an opaque Arrow
    C data interface error rather than anything mentioning columns.

    Raises:
        ValueError: If the block is missing a column the schema has, or has one
            the schema lacks. Either is a genuine mismatch rather than an
            ordering difference. An extra column in particular cannot just be
            selected away: its values would be lost without a word, and the
            check on new columns, which sees only the first block's schema,
            would never learn of it.
    """
    if block.schema.names == schema.names:
        return block

    missing = [name for name in schema.names if name not in block.schema.names]
    extra = [name for name in block.schema.names if name not in schema.names]
    if missing or extra:
        problems = []
        if missing:
            problems.append(f"is missing column(s) {missing}")
        if extra:
            problems.append(f"has column(s) {extra} the first lacks")
        raise ValueError(
            f"A block {' and '.join(problems)}, against the first block's "
            f"schema {schema.names}. All blocks in a write must share a schema."
        )
    return block.select(list(schema.names))


def _unify_block_types(
    schema: pa.Schema, batches: list[pa.RecordBatch]
) -> tuple[pa.Schema, list[pa.RecordBatch]]:
    """Give one task's batches a single schema when their types differ.

    :func:`_align_to_schema` makes every block carry the first block's columns
    in its order, but not its types. A column all null in the first block is
    typed ``null`` there and ``double`` in the next, say, and a reader declared
    with the first block's schema then refuses the second. That happens inside
    the write, where ``on_batch_error="skip"`` would drop the whole task's rows
    for it. So the types are widened to what every batch can be cast to
    instead, the way Arrow promotes them when concatenating.

    Raises:
        ValueError: If a column's types cannot be reconciled (``string`` in one
            block, ``double`` in another).
    """
    if all(batch.schema.equals(schema) for batch in batches):
        return schema, batches
    try:
        unified = pa.unify_schemas(
            [schema, *(batch.schema for batch in batches)],
            promote_options="permissive",
        )
        return unified, [batch.cast(unified) for batch in batches]
    except (pa.ArrowException, TypeError, ValueError) as error:
        raise ValueError(
            f"The blocks of one write carry a column under different types that "
            f"cannot be reconciled ({error}). All blocks in a write must share "
            "a schema."
        ) from error


class LanceDBDatasink(Datasink[WriteStats]):
    """Write a Ray :class:`~ray.data.Dataset` into a LanceDB table.

    Args:
        spec: How workers should connect to the database.
        table_name: Destination table.
        mode: ``create`` (must not exist), ``append``, ``overwrite`` (replace
            existing data), or ``upsert`` (merge on ``on``).
        on: Key column(s) to match on. Required when ``mode="upsert"``.
        schema: Arrow schema for table creation. Defaults to the schema Ray
            reports for the first input bundle.
        rows_per_transaction: Rows Ray bundles into each write task, which is
            what sets the transaction size and the task's peak memory.
        max_rows_per_request: Ceiling on rows in a single request; larger
            accumulations are split.
        max_bytes_per_request: Ceiling on the size of a single request's
            payload. A row ceiling is a poor proxy for size -- a row holding a
            1536-dimension embedding is 6KB and one holding a JPEG is unbounded
            -- so a wide enough schema makes ``max_rows_per_request``
            meaningless as a bound. Whichever ceiling a request meets first
            closes it. Neither lowers the task's peak memory, which is fixed by
            how many rows Ray bundles into the task.
        transform_fn: Optional per-batch transform applied before writing,
            for enrichment such as computing embeddings.
        when_matched_update_all: For upserts, update rows that matched.
        when_not_matched_insert_all: For upserts, insert rows that did not match.
        when_not_matched_by_source_delete: For upserts, delete target rows with
            no match in the source. ``True`` deletes all such rows; a string
            restricts the deletion to rows satisfying that predicate.
        on_batch_error: ``raise`` (default) fails the job; ``skip`` logs and
            drops the batch. The default is deliberate -- silently dropping
            batches lets a write report success while having lost data.
        write_parallelism: How many parts the client uploads concurrently
            within one transaction.
        retry_policy: Retry behaviour for failed batches.
        schema_mode: What an append or upsert into an existing table does with
            columns the rows have and the table lacks. ``error`` (default)
            fails the write with an error that names them. ``merge`` adds them
            to the table, as nullable columns that read as null for existing
            rows, before any rows are written. Either way the check is made on
            the rows as they reach LanceDB, after ``transform_fn``. A column's
            type comes from ``schema`` when it lists the column, else from the
            rows.
    """

    def __init__(
        self,
        spec: LanceDBConnectionSpec,
        table_name: str,
        *,
        mode: WriteMode = "append",
        on: Optional[Union[str, list[str]]] = None,
        schema: Optional[pa.Schema] = None,
        rows_per_transaction: int = 256 * 1024,
        max_rows_per_request: Optional[int] = None,
        max_bytes_per_request: Optional[int] = None,
        write_parallelism: Optional[int] = None,
        transform_fn: Optional[TransformFn] = None,
        when_matched_update_all: bool = True,
        when_not_matched_insert_all: bool = True,
        when_not_matched_by_source_delete: Union[bool, str] = False,
        on_batch_error: OnBatchError = "raise",
        retry_policy: Optional[RetryPolicy] = None,
        schema_mode: SchemaMode = "error",
    ) -> None:
        normalized_on = validate_write_args(mode, on)
        validate_schema_mode(schema_mode)
        if rows_per_transaction <= 0:
            raise ValueError(
                f"rows_per_transaction must be positive, got {rows_per_transaction}"
            )
        if max_rows_per_request is not None and max_rows_per_request <= 0:
            raise ValueError(
                f"max_rows_per_request must be positive, got {max_rows_per_request}"
            )
        if max_bytes_per_request is not None and max_bytes_per_request <= 0:
            raise ValueError(
                f"max_bytes_per_request must be positive, got {max_bytes_per_request}"
            )
        if on_batch_error not in ("raise", "skip"):
            raise ValueError(
                f"on_batch_error must be 'raise' or 'skip', got {on_batch_error!r}"
            )

        self._spec = spec
        self._table_name = table_name
        self._mode: WriteMode = mode
        self._on = normalized_on
        self._schema = schema
        self._rows_per_transaction = rows_per_transaction
        self._max_rows_per_request = max_rows_per_request
        self._max_bytes_per_request = max_bytes_per_request
        self._write_parallelism = write_parallelism
        self._transform_fn = transform_fn
        self._when_matched_update_all = when_matched_update_all
        self._when_not_matched_insert_all = when_not_matched_insert_all
        self._when_not_matched_by_source_delete = when_not_matched_by_source_delete
        self._on_batch_error: OnBatchError = on_batch_error
        self._schema_mode: SchemaMode = schema_mode
        # The existing table's schema, taken on the driver in on_write_start
        # for an append or upsert. None when this write creates the table.
        self._table_schema: Optional[pa.Schema] = None
        if retry_policy is not None:
            self._retry_policy = retry_policy
        elif mode == "upsert":
            self._retry_policy = RetryPolicy(predicate=_idempotent_retry_predicate)
        else:
            self._retry_policy = RetryPolicy(predicate=_append_retry_predicate)

    def get_name(self) -> str:
        return f"LanceDB({self._table_name})"

    @property
    def supports_distributed_writes(self) -> bool:
        return True

    @property
    def min_rows_per_write(self) -> Optional[int]:
        """Rows Ray should bundle into each write task.

        This is what sets the transaction size: a task issues one LanceDB write
        for everything it receives, so bundling more rows per task means fewer,
        larger transactions and fewer fragments.
        """
        return self._rows_per_transaction

    def on_write_start(self, schema: Optional[pa.Schema] = None) -> None:
        """Create or reset the destination table, once, on the driver.

        Doing this here rather than in the write tasks is what keeps workers
        from racing to create the same table.
        """
        db = connect(self._spec)
        effective_schema = self._schema or schema

        existing = set(list_table_names(db))
        if self._mode == "create" and self._table_name in existing:
            raise ValueError(
                f"Table {self._table_name!r} already exists. Use mode='append', "
                "mode='overwrite' or mode='upsert'."
            )

        if self._mode in ("create", "overwrite"):
            if effective_schema is None:
                raise ValueError(
                    f"mode={self._mode!r} needs a schema to create the table, but "
                    "none was supplied and Ray reported none for the input data. "
                    "Pass schema=... explicitly."
                )
            db.create_table(
                self._table_name,
                schema=effective_schema,
                mode="overwrite" if self._mode == "overwrite" else "create",
            )
        elif self._table_name not in existing:
            # append/upsert into a table that does not exist yet: create it so
            # the write tasks have a target, rather than failing N times.
            if effective_schema is None:
                raise ValueError(
                    f"Table {self._table_name!r} does not exist and no schema is "
                    "available to create it. Pass schema=... explicitly."
                )
            db.create_table(
                self._table_name, schema=effective_schema, mode="create", exist_ok=True
            )
        else:
            # Snapshot the schema for the write tasks, which compare their rows
            # against it. The check cannot be made here: Ray reports the schema
            # of the first bundle entering the write operator, and when it fuses
            # an upstream map_batches into that operator, that bundle predates
            # the map. A map that adds a column would go unseen, and one that
            # drops a column would be refused though the write would succeed.
            self._table_schema = db.open_table(self._table_name).schema

    def _reconcile_columns(self, table: Any, schema: pa.Schema) -> Any:
        """Handle columns this task's rows have and the table lacked.

        Left alone, such a column fails the write with a backend error ("field
        'x' does not exist in table schema"). ``error`` mode raises one that
        names the columns and the way out instead. ``merge`` mode adds them,
        then returns a fresh handle so the write sees the new schema.

        Every task that finds new columns tries to add them, so all but the
        first find them already added; :func:`evolve_table` re-reads the table
        and accepts that. The snapshot is compared first, so a write that adds
        no columns costs nothing extra; the table itself is read only when the
        snapshot shows new columns.
        """
        if self._table_schema is None:
            return table
        if not diff_schema(self._table_schema, schema):
            return table
        if self._schema_mode == "error":
            # The snapshot predates the write. Another writer may have added
            # the columns since, and then the rows fit the table as it is now.
            diff = diff_schema(table.schema, schema)
            if not diff:
                return table
            raise new_columns_error(self._table_name, diff)

        def open_table() -> Any:
            return connect(self._spec).open_table(self._table_name)

        evolve_table(
            open_table,
            with_declared_types(schema, self._schema),
            table_name=self._table_name,
        )
        return open_table()

    def write(self, blocks: Iterable[Block], ctx: TaskContext) -> WriteStats:
        """Write one task's blocks as a single LanceDB transaction by default.

        Each transaction produces a new table version and at least one fragment,
        so issuing one per incoming batch would leave a table with thousands of
        tiny fragments and, against Cloud/Enterprise, invite rate limiting. The
        rows are instead handed to LanceDB as one ``RecordBatchReader``: the
        client streams that to the service as multiple parts under a single
        upload, committing once.

        Setting ``max_rows_per_request`` or ``max_bytes_per_request`` trades
        that away: the task then commits one transaction per chunk, so a
        failure partway leaves the earlier chunks committed.

        Blocks are retained as Arrow batches rather than concatenated so the
        reader can be rebuilt for a retry (a reader is single-use) without
        paying for a copy. Peak memory is therefore one task's worth of rows,
        which is what ``rows_per_transaction`` controls.
        """
        table = connect(self._spec).open_table(self._table_name)
        stats = WriteStats()

        schema: Optional[pa.Schema] = None
        batches: list[pa.RecordBatch] = []
        num_rows = 0

        for block in blocks:
            arrow_block = BlockAccessor.for_block(block).to_arrow()
            if self._transform_fn is not None:
                arrow_block = self._transform_fn(arrow_block)
            if arrow_block.num_rows == 0:
                continue
            if schema is None:
                schema = arrow_block.schema
            else:
                arrow_block = _align_to_schema(arrow_block, schema)
            batches.extend(arrow_block.to_batches())
            num_rows += arrow_block.num_rows

        if not batches or schema is None:
            return stats

        schema, batches = _unify_block_types(schema, batches)
        table = self._reconcile_columns(table, schema)

        if self._max_rows_per_request is not None or (
            self._max_bytes_per_request is not None
        ):
            # Opt-in: trade extra transactions for a lower memory ceiling.
            self._write_in_chunks(table, schema, batches, stats)
        else:
            self._write_once(table, schema, batches, num_rows, stats)

        return stats

    def _write_once(
        self,
        table: Any,
        schema: pa.Schema,
        batches: list[pa.RecordBatch],
        num_rows: int,
        stats: WriteStats,
    ) -> None:
        """Issue exactly one write for the whole task."""

        def attempt(payload: list[pa.RecordBatch]) -> None:
            call_with_retry(
                # Rebuild the reader per attempt: a RecordBatchReader is
                # exhausted once consumed, so a retry needs a fresh one.
                lambda: self._write_reader(
                    table, pa.RecordBatchReader.from_batches(schema, iter(payload))
                ),
                self._retry_policy,
                description=f"write to {self._table_name}",
            )

        try:
            try:
                attempt(batches)
            except Exception as error:
                if not is_arrow_alignment_error(error):
                    raise
                # The FFI import refused the buffers before writing anything,
                # so re-sending a realigned copy cannot duplicate rows.
                logger.debug(
                    "Realigning %d batches for %s after an Arrow alignment rejection.",
                    len(batches),
                    self._table_name,
                )
                attempt(_realign(batches, schema))
        except Exception as error:  # noqa: BLE001 - policy decides
            if self._on_batch_error == "raise":
                raise
            logger.error(
                "Dropping %d rows destined for %s after retries: %s",
                num_rows,
                self._table_name,
                error,
            )
            stats.num_skipped_rows += num_rows
            return

        stats.num_rows += num_rows
        stats.num_batches += 1

    def _write_in_chunks(
        self,
        table: Any,
        schema: pa.Schema,
        batches: list[pa.RecordBatch],
        stats: WriteStats,
    ) -> None:
        """Write in bounded pieces when a memory ceiling was requested.

        Either ceiling may be set, or both. Rows are the cheaper knob to reason
        about; bytes are the one that actually corresponds to what the worker
        has to hold. A chunk closes as soon as it meets either.
        """
        max_rows = self._max_rows_per_request
        max_bytes = self._max_bytes_per_request
        assert max_rows is not None or max_bytes is not None

        chunk: list[pa.RecordBatch] = []
        chunk_rows = 0
        chunk_bytes = 0

        def flush() -> None:
            nonlocal chunk, chunk_rows, chunk_bytes
            if not chunk:
                return
            self._write_once(table, schema, chunk, chunk_rows, stats)
            chunk, chunk_rows, chunk_bytes = [], 0, 0

        for batch in batches:
            for piece in _slice_to_ceilings(batch, max_rows, max_bytes):
                # Close the chunk *before* the piece that would overflow it,
                # not after. Flushing on "already over" lets a chunk reach
                # nearly twice the ceiling, which defeats the point of asking
                # for one -- the caller set it because that is the memory they
                # have. Each piece already fits a chunk on its own, so this
                # always terminates.
                overflows = (
                    max_rows is not None and chunk_rows + piece.num_rows > max_rows
                ) or (max_bytes is not None and chunk_bytes + piece.nbytes > max_bytes)
                if chunk and overflows:
                    flush()
                chunk.append(piece)
                chunk_rows += piece.num_rows
                chunk_bytes += piece.nbytes
        flush()

    def _write_reader(self, table: Any, reader: pa.RecordBatchReader) -> None:
        """Issue a single ``add`` or ``merge_insert`` for a stream of rows."""
        if self._mode != "upsert":
            add_kwargs: dict[str, Any] = {}
            if self._write_parallelism is not None:
                # Controls how many parts the client uploads concurrently
                # within this one transaction.
                add_kwargs["write_parallelism"] = self._write_parallelism
            table.add(reader, **add_kwargs)
            return

        assert self._on is not None  # guaranteed by __init__ validation
        builder = table.merge_insert(self._on)
        if self._when_matched_update_all:
            builder = builder.when_matched_update_all()
        if self._when_not_matched_insert_all:
            builder = builder.when_not_matched_insert_all()
        delete_cond = self._when_not_matched_by_source_delete
        if delete_cond is not False:
            builder = builder.when_not_matched_by_source_delete(
                None if delete_cond is True else delete_cond
            )
        builder.execute(reader)

    def on_write_complete(self, write_result: WriteResult[WriteStats]) -> None:
        total_rows = sum(s.num_rows for s in write_result.write_returns)
        total_skipped = sum(s.num_skipped_rows for s in write_result.write_returns)
        if total_skipped:
            logger.warning(
                "Wrote %d rows to %s; %d rows were dropped because "
                "on_batch_error='skip'.",
                total_rows,
                self._table_name,
                total_skipped,
            )
        else:
            logger.info("Wrote %d rows to %s.", total_rows, self._table_name)
