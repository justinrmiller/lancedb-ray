"""Writes and reads against S3-compatible object storage.

Run against a Floci emulator that testcontainers starts for the session (see
``tests/_floci.py``), so they exercise Lance's real ``object_store`` client --
multipart uploads, prefix listing, and a commit that crosses a network --
rather than the local filesystem the rest of the suite uses. They skip without
a container runtime; ``make test-s3`` runs only these.

The assertions mirror what the local suite already checks, on the cases where
object storage takes a genuinely different code path: the fragment write and
its single commit, the probes that decide what an empty overwrite means, the
table API path that upserts go through, and adding the columns
``schema_mode="merge"`` brings, which is a commit of its own.
"""

from __future__ import annotations

from typing import Any

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import ray
from lancedb_ray import read_lancedb, write_lancedb

from conftest import Backend, make_table, sorted_ids

pytestmark = pytest.mark.object_storage


def dataset_of(table: pa.Table, blocks: int = 1) -> ray.data.Dataset:
    ds = ray.data.from_arrow(table)
    return ds.repartition(blocks) if blocks > 1 else ds


def lance_dataset(s3: Backend, name: str = "items") -> Any:
    """The Lance dataset behind a table, opened straight from the bucket."""
    return lance.dataset(  # type: ignore[no-untyped-call]
        f"{s3.uri}/{name}.lance", storage_options=s3.kwargs["storage_options"]
    )


def version_count(s3: Backend, name: str = "items") -> int:
    return len(lance_dataset(s3, name).versions())


class TestFragmentWrites:
    def test_a_create_lands_as_one_version_across_several_fragments(
        self, s3_backend: Backend
    ) -> None:
        """Workers upload independently and the driver commits once.

        Over a network this is what keeps a reader from ever seeing a
        partially uploaded table.
        """
        write_lancedb(
            dataset_of(make_table(400), blocks=4),
            "items",
            uri=s3_backend.uri,
            mode="create",
            max_rows_per_file=100,
            min_rows_per_file=10,
            **s3_backend.kwargs,
        )

        assert s3_backend.count("items") == 400
        assert version_count(s3_backend) == 1
        assert len(lance_dataset(s3_backend).get_fragments()) > 1

    def test_an_append_adds_exactly_one_version(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(100))
        before = version_count(s3_backend)

        write_lancedb(
            dataset_of(make_table(200, start=100), blocks=4),
            "items",
            uri=s3_backend.uri,
            mode="append",
            **s3_backend.kwargs,
        )

        assert version_count(s3_backend) == before + 1
        assert sorted_ids(
            read_lancedb("items", uri=s3_backend.uri, **s3_backend.kwargs)
        ) == list(range(300))

    def test_an_append_creates_a_missing_table(self, s3_backend: Backend) -> None:
        write_lancedb(
            dataset_of(make_table(50)),
            "items",
            uri=s3_backend.uri,
            mode="append",
            **s3_backend.kwargs,
        )

        assert s3_backend.count("items") == 50


class TestOverwrite:
    def test_an_overwrite_replaces_the_rows(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(100))

        write_lancedb(
            dataset_of(make_table(30, start=1000)),
            "items",
            uri=s3_backend.uri,
            mode="overwrite",
            **s3_backend.kwargs,
        )

        rows = s3_backend.rows("items")
        assert sorted(rows.column("id").to_pylist()) == list(range(1000, 1030))

    def test_an_empty_overwrite_empties_the_table(self, s3_backend: Backend) -> None:
        """The version probes that tell "nothing committed" apart run on S3 too.

        An empty input commits nothing, so the overwrite has to notice the
        unchanged version and empty the table itself. Those probes open the
        dataset through the object store, which is what this checks.
        """
        original = make_table(100)
        s3_backend.create("items", original)

        write_lancedb(
            dataset_of(make_table(0)),
            "items",
            uri=s3_backend.uri,
            mode="overwrite",
            **s3_backend.kwargs,
        )

        table = s3_backend.open("items")
        assert table.count_rows() == 0
        assert set(table.schema.names) == set(original.schema.names)


class TestUpsert:
    def test_an_upsert_updates_matches_and_inserts_the_rest(
        self, s3_backend: Backend
    ) -> None:
        s3_backend.create("items", make_table(100))

        write_lancedb(
            dataset_of(make_table(100, start=50, label="new"), blocks=4),
            "items",
            uri=s3_backend.uri,
            mode="upsert",
            on="id",
            **s3_backend.kwargs,
        )

        rows = s3_backend.rows("items").to_pylist()
        labels = {row["id"]: row["label"] for row in rows}
        assert len(rows) == 150
        assert labels[10] == "row-10"
        assert labels[75] == "new-75"
        assert labels[149] == "new-149"


def with_score(table: pa.Table) -> pa.Table:
    """``table`` plus a ``score`` column of ``id / 2``."""
    scores = pc.divide(pc.cast(table.column("id"), pa.float64()), 2.0)
    return table.append_column("score", scores)


class TestSchemaEvolution:
    def test_a_fragment_append_adds_the_column_then_the_rows(
        self, s3_backend: Backend
    ) -> None:
        """Two versions: the metadata-only column add, then the append."""
        s3_backend.create("items", make_table(100))
        before = version_count(s3_backend)

        write_lancedb(
            dataset_of(with_score(make_table(200, start=1000)), blocks=4),
            "items",
            uri=s3_backend.uri,
            mode="append",
            schema_mode="merge",
            **s3_backend.kwargs,
        )

        assert version_count(s3_backend) == before + 2
        rows = s3_backend.rows("items")
        scores = dict(
            zip(rows["id"].to_pylist(), rows["score"].to_pylist(), strict=True)
        )
        assert len(scores) == 300
        assert scores[0] is None
        assert scores[1001] == 500.5

    def test_an_upsert_adds_the_column(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(100))

        write_lancedb(
            dataset_of(with_score(make_table(100, start=50, label="new"))),
            "items",
            uri=s3_backend.uri,
            mode="upsert",
            on="id",
            schema_mode="merge",
            **s3_backend.kwargs,
        )

        rows = {row["id"]: row for row in s3_backend.rows("items").to_pylist()}
        assert len(rows) == 150
        assert rows[10]["score"] is None and rows[10]["label"] == "row-10"
        assert rows[60]["score"] == 30.0 and rows[60]["label"] == "new-60"

    def test_error_mode_leaves_the_table_as_it_was(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(100))
        before = version_count(s3_backend)

        with pytest.raises(ValueError, match=r"\['score'\]"):
            write_lancedb(
                dataset_of(with_score(make_table(50, start=1000)), blocks=2),
                "items",
                uri=s3_backend.uri,
                mode="append",
                **s3_backend.kwargs,
            )

        assert version_count(s3_backend) == before
        assert "score" not in s3_backend.open("items").schema.names
        assert s3_backend.count("items") == 100


class TestReads:
    def test_projection_and_filter_push_down(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(500))

        ds = read_lancedb(
            "items",
            uri=s3_backend.uri,
            columns=["id", "label"],
            filter="id < 25",
            **s3_backend.kwargs,
        )

        assert ds.schema().names == ["id", "label"]
        assert sorted_ids(ds) == list(range(25))

    def test_a_pinned_version_ignores_a_later_append(self, s3_backend: Backend) -> None:
        s3_backend.create("items", make_table(40))
        pinned = s3_backend.open("items").version
        s3_backend.open("items").add(make_table(10, start=40))

        ds = read_lancedb(
            "items", uri=s3_backend.uri, version=pinned, **s3_backend.kwargs
        )

        assert sorted_ids(ds) == list(range(40))
