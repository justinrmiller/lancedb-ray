"""``schema_mode``: what an append or upsert does with columns the table lacks.

Most tests run three ways -- the local fragment path, the local table API path
and the fake Cloud/Enterprise backend -- because the three reach the table
differently and each has its own reason to get this wrong: the fragment path
binds Lance field IDs at write time and checks column order, the API path
checks columns inside the write tasks, after Ray has fused any upstream map
into them, and the remote backend can only add columns through its HTTP API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import ray
from lancedb_ray import write_lancedb
from lancedb_ray.connection import LanceDBConnectionSpec
from lancedb_ray.io import _conform_to_table, _explain_new_columns

from _fakes import fake_uri
from conftest import Backend, make_table


@dataclass
class Target:
    """A backend plus the write path to reach it by."""

    backend: Backend
    write_kwargs: dict[str, Any]

    @property
    def uri(self) -> str:
        return self.backend.uri

    def version(self, name: str = "items") -> int:
        return int(self.backend.open(name).version)

    def schema(self, name: str = "items") -> pa.Schema:
        return self.backend.open(name).schema

    def rows_by_id(self, name: str = "items") -> dict[int, dict[str, Any]]:
        return {row["id"]: row for row in self.backend.rows(name).to_pylist()}


@pytest.fixture(params=["local-fragment", "local-api", "remote"])
def target(request: pytest.FixtureRequest, db_dir: str) -> Target:
    kind, _, strategy = str(request.param).partition("-")
    if kind == "remote":
        backend = Backend("remote", fake_uri(db_dir), {"api_key": "fake-api-key"})
        return Target(backend, dict(backend.kwargs))
    backend = Backend("local", db_dir, {})
    return Target(backend, {"local_write_strategy": strategy})


def dataset_of(table: pa.Table) -> ray.data.Dataset:
    return ray.data.from_arrow(table)


def with_score(table: pa.Table, *, nullable: bool = True) -> pa.Table:
    """``table`` plus a ``score`` column of ``id / 2``."""
    scores = pc.divide(pc.cast(table.column("id"), pa.float64()), 2.0)
    return table.append_column(pa.field("score", pa.float64(), nullable), scores)


class TestAppend:
    def test_merge_adds_the_column_and_existing_rows_read_null(
        self, target: Target
    ) -> None:
        target.backend.create("items", make_table(10))

        write_lancedb(
            dataset_of(with_score(make_table(5, start=100))),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert "score" in target.schema().names
        rows = target.rows_by_id()
        assert len(rows) == 15
        assert all(rows[i]["score"] is None for i in range(10))
        assert [rows[i]["score"] for i in range(100, 105)] == [
            i / 2 for i in range(100, 105)
        ]

    def test_error_mode_refuses_and_leaves_the_table_alone(
        self, target: Target
    ) -> None:
        target.backend.create("items", make_table(10))
        version, schema = target.version(), target.schema()

        with pytest.raises(ValueError, match=r"\['score'\].*schema_mode='merge'"):
            write_lancedb(
                dataset_of(with_score(make_table(5, start=100))),
                "items",
                uri=target.uri,
                mode="append",
                **target.write_kwargs,
            )

        assert target.version() == version
        assert target.schema() == schema
        assert target.backend.count("items") == 10

    def test_merge_with_nothing_new_costs_no_extra_version(
        self, target: Target
    ) -> None:
        """Same input, same versions, whichever mode it was written in."""
        target.backend.create("items", make_table(10))

        def versions_added(schema_mode: str, start: int) -> int:
            before = target.version()
            write_lancedb(
                dataset_of(make_table(5, start=start)),
                "items",
                uri=target.uri,
                mode="append",
                schema_mode=schema_mode,  # type: ignore[arg-type]
                **target.write_kwargs,
            )
            return target.version() - before

        assert versions_added("merge", 100) == versions_added("error", 200)
        assert target.backend.count("items") == 20

    def test_input_columns_in_another_order(self, target: Target) -> None:
        """New column in the middle, existing ones reversed.

        The fragment path writes blocks as they come and Lance refuses an
        append whose column order differs from the dataset's, so this is the
        case that needs the blocks lined up with the table.
        """
        target.backend.create("items", make_table(4))
        incoming = with_score(make_table(3, start=100))
        reordered = incoming.select(["score", "label", "vector", "id"])

        write_lancedb(
            dataset_of(reordered),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        rows = target.rows_by_id()
        assert rows[101]["label"] == "row-101"
        assert rows[101]["score"] == 50.5
        assert rows[0]["score"] is None

    def test_a_non_nullable_input_column_lands_nullable(self, target: Target) -> None:
        """Existing rows have no value for it, so it cannot be anything else."""
        target.backend.create("items", make_table(4))

        write_lancedb(
            dataset_of(with_score(make_table(3, start=100), nullable=False)),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.schema().field("score").nullable
        assert target.backend.count("items") == 7

    def test_a_rerun_finds_the_columns_and_adds_nothing(self, target: Target) -> None:
        """What a retry after a failed write looks like: columns there, rows not."""
        target.backend.create("items", make_table(4))
        for start in (100, 200):
            write_lancedb(
                dataset_of(with_score(make_table(3, start=start))),
                "items",
                uri=target.uri,
                mode="append",
                schema_mode="merge",
                **target.write_kwargs,
            )

        assert target.schema().names.count("score") == 1
        assert target.backend.count("items") == 10

    def test_the_callers_schema_sets_a_new_columns_type(self, target: Target) -> None:
        target.backend.create("items", make_table(4))
        incoming = make_table(3, start=100).append_column(
            "score", pa.array([1.0, 2.0, 3.0], pa.float32())
        )
        declared = incoming.schema.set(
            incoming.schema.get_field_index("score"), pa.field("score", pa.float64())
        )

        write_lancedb(
            dataset_of(incoming),
            "items",
            uri=target.uri,
            mode="append",
            schema=declared,
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.schema().field("score").type == pa.float64()
        assert target.rows_by_id()[102]["score"] == 3.0

    def test_a_column_the_callers_schema_omits_is_still_added(
        self, target: Target
    ) -> None:
        """The rows decide which columns are added; ``schema=`` only sets types."""
        target.backend.create("items", make_table(4))

        write_lancedb(
            dataset_of(with_score(make_table(3, start=100))),
            "items",
            uri=target.uri,
            mode="append",
            schema=make_table(1).schema,
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.rows_by_id()[102]["score"] == 51.0
        assert target.rows_by_id()[0]["score"] is None

    def test_a_column_the_callers_schema_lists_and_the_rows_lack_is_not_added(
        self, target: Target
    ) -> None:
        target.backend.create("items", make_table(4))
        declared = with_score(make_table(1)).schema

        write_lancedb(
            dataset_of(make_table(3, start=100)),
            "items",
            uri=target.uri,
            mode="append",
            schema=declared,
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert "score" not in target.schema().names
        assert target.backend.count("items") == 7

    def test_error_mode_names_a_column_the_callers_schema_omits(
        self, target: Target
    ) -> None:
        """The diagnosis is made on the rows, not on ``schema=``."""
        target.backend.create("items", make_table(4))

        with pytest.raises(Exception, match=r"\['score'\].*schema_mode='merge'"):
            write_lancedb(
                dataset_of(with_score(make_table(3, start=100))),
                "items",
                uri=target.uri,
                mode="append",
                schema=make_table(1).schema,
                **target.write_kwargs,
            )

        assert "score" not in target.schema().names


def _ray_handles_this_pandas() -> bool:
    """Whether Ray's ``from_pandas`` runs against the installed pandas.

    Older Ray (2.53 among them) names ``pandas.errors.SettingWithCopyWarning``
    unconditionally, and pandas 3 removed it. Later Ray looks it up through a
    guard instead.
    """
    import pandas as pd

    if hasattr(pd.errors, "SettingWithCopyWarning"):
        return True
    try:
        from ray.data.util.expression_utils import (  # noqa: F401
            _get_setting_with_copy_warning,
        )
    except ImportError:
        return False
    return True


class TestInputsWithoutAnArrowSchema:
    def test_an_empty_input_writes_nothing_as_in_error_mode(
        self, target: Target
    ) -> None:
        """Ray reports no schema for it; there is no column to add either."""
        target.backend.create("items", make_table(4))
        version = target.version()

        write_lancedb(
            ray.data.from_items([]),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.backend.count("items") == 4
        assert target.schema().names == make_table(1).schema.names
        assert target.version() - version <= 1

    @pytest.mark.skipif(
        not _ray_handles_this_pandas(),
        reason="this Ray's from_pandas does not run on pandas 3",
    )
    def test_pandas_blocks(self, target: Target) -> None:
        """Ray reports pandas blocks' schema in pandas terms, with Arrow types."""
        target.backend.create("items", make_table(4))
        frame = make_table(3, start=100).to_pandas().assign(score=[50.0, 50.5, 51.0])

        write_lancedb(
            ray.data.from_pandas(frame),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        rows = target.rows_by_id()
        assert rows[101]["score"] == 50.5
        assert rows[0]["score"] is None


class TestColumnsWithoutAType:
    """A new column whose values are all null: Arrow infers type ``null``."""

    @staticmethod
    def null_scores(n: int, start: int) -> pa.Table:
        return make_table(n, start=start).append_column("score", pa.nulls(n))

    def test_is_refused_and_the_table_left_alone(self, target: Target) -> None:
        target.backend.create("items", make_table(4))
        version = target.version()

        with pytest.raises(Exception, match=r"\['score'\].*no type"):
            write_lancedb(
                dataset_of(self.null_scores(3, 100)),
                "items",
                uri=target.uri,
                mode="append",
                schema_mode="merge",
                **target.write_kwargs,
            )

        assert "score" not in target.schema().names
        assert target.version() == version
        assert target.backend.count("items") == 4

    def test_a_list_column_of_empty_lists_is_refused(self, target: Target) -> None:
        """Arrow infers ``list<null>``, which could never hold an element."""
        target.backend.create("items", make_table(4))
        incoming = make_table(2, start=100).append_column(
            "tags", pa.array([[], []], pa.list_(pa.null()))
        )

        with pytest.raises(Exception, match=r"\['tags'\].*no type"):
            write_lancedb(
                dataset_of(incoming),
                "items",
                uri=target.uri,
                mode="append",
                schema_mode="merge",
                **target.write_kwargs,
            )

        assert "tags" not in target.schema().names

    def test_takes_the_type_schema_gives_it(self, target: Target) -> None:
        target.backend.create("items", make_table(4))
        declared = with_score(make_table(1)).schema

        write_lancedb(
            dataset_of(self.null_scores(3, 100)),
            "items",
            uri=target.uri,
            mode="append",
            schema=declared,
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.schema().field("score").type == pa.float64()
        assert target.rows_by_id()[101]["score"] is None
        assert target.backend.count("items") == 7


class TestFragmentHelpers:
    """The driver-side pieces of the fragment path, called directly."""

    def test_the_callers_schema_stays_when_nothing_was_lined_up(
        self, db_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ray reported no schema, so no block was conformed to the table."""
        import lance_ray
        from lancedb_ray import io

        Backend("local", db_dir, {}).create("items", make_table(4))
        passed: list[Any] = []
        monkeypatch.setattr(io, "_arrow_schema", lambda ds: None)
        monkeypatch.setattr(
            lance_ray,
            "write_lance",
            lambda ds, **kwargs: passed.append(kwargs["schema"]),
        )
        declared = make_table(1).schema

        write_lancedb(
            dataset_of(make_table(2, start=100)),
            "items",
            uri=db_dir,
            mode="append",
            schema=declared,
            schema_mode="merge",
            local_write_strategy="fragment",
        )

        assert passed == [declared]

    def test_blocks_take_the_tables_order_and_types(self) -> None:
        target = pa.schema([("id", pa.int64()), ("score", pa.float64())])
        block = pa.table(
            {"score": pa.array([1.5], pa.float32()), "id": pa.array([7], pa.int32())}
        )

        assert _conform_to_table(block, target=target, table="items").schema == target

    def test_a_column_the_block_lacks_is_not_invented(self) -> None:
        target = pa.schema([("id", pa.int64()), ("score", pa.float64())])
        block = pa.table({"id": pa.array([7], pa.int64())})

        assert _conform_to_table(block, target=target, table="items").column_names == [
            "id"
        ]

    def test_a_column_the_table_lacks_is_refused_rather_than_dropped(self) -> None:
        """A block carrying a column the pre-write schema did not show."""
        target = pa.schema([("id", pa.int64())])
        block = pa.table({"id": pa.array([7], pa.int64()), "score": [1.5]})

        with pytest.raises(ValueError, match=r"\['score'\].*'items'"):
            _conform_to_table(block, target=target, table="items")

    @pytest.fixture
    def spec(self, db_dir: str) -> LanceDBConnectionSpec:
        Backend("local", db_dir, {}).create("items", make_table(4))
        return LanceDBConnectionSpec.create(db_dir)

    def explain(
        self, spec: LanceDBConnectionSpec, table: pa.Table, error: Exception
    ) -> None:
        _explain_new_columns(dataset_of(table), spec, "items", error=error)

    def test_new_columns_are_named(self, spec: LanceDBConnectionSpec) -> None:
        with pytest.raises(ValueError, match=r"\['score'\]"):
            self.explain(spec, with_score(make_table(2)), OSError("append failed"))

    def test_lance_rays_own_argument_errors_are_left_alone(
        self, spec: LanceDBConnectionSpec
    ) -> None:
        self.explain(spec, with_score(make_table(2)), ValueError("bad file size"))

    def test_a_failure_with_no_new_columns_is_left_alone(
        self, spec: LanceDBConnectionSpec
    ) -> None:
        self.explain(spec, make_table(2), OSError("disk full"))

    def test_an_unreadable_table_is_left_alone(self, db_dir: str) -> None:
        missing = LanceDBConnectionSpec.create(db_dir)
        self.explain(missing, with_score(make_table(2)), OSError("gone"))


class TestFragmentPathVersions:
    def test_adding_a_column_is_one_more_version_than_the_append(
        self, db_dir: str
    ) -> None:
        """The column add commits on its own, before the append's single commit."""
        Backend("local", db_dir, {}).create("items", make_table(10))
        dataset = lance.dataset(f"{db_dir}/items.lance")  # type: ignore[no-untyped-call]
        before = len(dataset.versions())

        write_lancedb(
            ray.data.from_arrow(with_score(make_table(40, start=100))).repartition(4),
            "items",
            uri=db_dir,
            mode="append",
            schema_mode="merge",
        )

        dataset = lance.dataset(f"{db_dir}/items.lance")  # type: ignore[no-untyped-call]
        assert len(dataset.versions()) == before + 2


class TestUpsert:
    def test_merge_updates_matches_inserts_the_rest_and_leaves_others_null(
        self, backend: Backend
    ) -> None:
        backend.create("items", make_table(10))

        write_lancedb(
            dataset_of(with_score(make_table(10, start=5, label="new"))),
            "items",
            uri=backend.uri,
            mode="upsert",
            on="id",
            schema_mode="merge",
            **backend.kwargs,
        )

        rows = {row["id"]: row for row in backend.rows("items").to_pylist()}
        assert len(rows) == 15
        assert rows[2]["score"] is None and rows[2]["label"] == "row-2"
        assert rows[7]["score"] == 3.5 and rows[7]["label"] == "new-7"
        assert rows[14]["score"] == 7.0

    def test_error_mode_refuses(self, backend: Backend) -> None:
        backend.create("items", make_table(10))

        with pytest.raises(ValueError, match=r"\['score'\]"):
            write_lancedb(
                dataset_of(with_score(make_table(5, start=5))),
                "items",
                uri=backend.uri,
                mode="upsert",
                on="id",
                **backend.kwargs,
            )

        assert "score" not in backend.open("items").schema.names


def add_score(batch: pa.Table) -> pa.Table:
    return with_score(batch)


def drop_scratch(batch: pa.Table) -> pa.Table:
    return batch.drop_columns(["scratch"])


class TestTransforms:
    """A transform computing a new column is the backfill this mode is for."""

    def test_a_transform_that_adds_a_column(self, target: Target) -> None:
        target.backend.create("items", make_table(4))

        write_lancedb(
            dataset_of(make_table(3, start=100)),
            "items",
            uri=target.uri,
            mode="append",
            transform_fn=add_score,
            schema_mode="merge",
            **target.write_kwargs,
        )

        rows = target.rows_by_id()
        assert rows[100]["score"] == 50.0
        assert rows[1]["score"] is None

    def test_a_transform_that_adds_a_column_under_upsert(
        self, backend: Backend
    ) -> None:
        """The sink applies the transform after the key shuffle; its columns count."""
        backend.create("items", make_table(10))

        write_lancedb(
            dataset_of(make_table(10, start=5, label="new")),
            "items",
            uri=backend.uri,
            mode="upsert",
            on="id",
            transform_fn=add_score,
            schema_mode="merge",
            **backend.kwargs,
        )

        rows = {row["id"]: row for row in backend.rows("items").to_pylist()}
        assert len(rows) == 15
        assert rows[9]["score"] == 4.5 and rows[9]["label"] == "new-9"
        assert rows[0]["score"] is None

    def test_error_mode_lets_a_transform_drop_an_input_only_column(
        self, target: Target
    ) -> None:
        """The check must not judge the transform's input as if it were its output."""
        target.backend.create("items", make_table(4))
        incoming = make_table(3, start=100).append_column(
            "scratch", pa.array(["a", "b", "c"])
        )

        write_lancedb(
            dataset_of(incoming),
            "items",
            uri=target.uri,
            mode="append",
            transform_fn=drop_scratch,
            **target.write_kwargs,
        )

        assert target.backend.count("items") == 7
        assert "scratch" not in target.schema().names


class TestUpstreamMaps:
    """A caller's own ``map_batches`` ahead of the write.

    Ray fuses such a map into the write operator, and the schema it then hands
    ``on_write_start`` is the map's input. A check made against that schema
    would miss what the map adds and refuse what it drops.
    """

    def test_merge_sees_a_column_the_map_adds(self, target: Target) -> None:
        target.backend.create("items", make_table(4))

        write_lancedb(
            dataset_of(make_table(3, start=100)).map_batches(
                add_score, batch_format="pyarrow"
            ),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        rows = target.rows_by_id()
        assert rows[100]["score"] == 50.0
        assert rows[1]["score"] is None

    def test_error_mode_names_a_column_the_map_adds(self, target: Target) -> None:
        target.backend.create("items", make_table(4))

        with pytest.raises(ValueError, match=r"\['score'\].*schema_mode='merge'"):
            write_lancedb(
                dataset_of(make_table(3, start=100)).map_batches(
                    add_score, batch_format="pyarrow"
                ),
                "items",
                uri=target.uri,
                mode="append",
                **target.write_kwargs,
            )

        assert target.backend.count("items") == 4

    def test_error_mode_accepts_a_column_the_map_drops(self, target: Target) -> None:
        target.backend.create("items", make_table(4))
        incoming = make_table(3, start=100).append_column(
            "scratch", pa.array(["a", "b", "c"])
        )

        write_lancedb(
            dataset_of(incoming).map_batches(drop_scratch, batch_format="pyarrow"),
            "items",
            uri=target.uri,
            mode="append",
            **target.write_kwargs,
        )

        assert target.backend.count("items") == 7
        assert "scratch" not in target.schema().names


class TestModesWithoutAnExistingTable:
    def test_overwrite_reshapes_the_table_either_way(
        self, target: Target, request: pytest.FixtureRequest
    ) -> None:
        if target.write_kwargs.get("local_write_strategy") == "fragment":
            request.applymarker(
                pytest.mark.xfail(
                    strict=True,
                    reason=(
                        "A fragment-path overwrite cannot change the table's "
                        "columns: lance-ray appends to the existing dataset. "
                        "Fails the same way on main, without schema_mode."
                    ),
                )
            )
        target.backend.create("items", make_table(10))

        write_lancedb(
            dataset_of(with_score(make_table(3, start=100))),
            "items",
            uri=target.uri,
            mode="overwrite",
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.backend.count("items") == 3
        assert "score" in target.schema().names

    def test_an_append_that_creates_the_table_is_unaffected(
        self, target: Target
    ) -> None:
        write_lancedb(
            dataset_of(with_score(make_table(3))),
            "items",
            uri=target.uri,
            mode="append",
            schema_mode="merge",
            **target.write_kwargs,
        )

        assert target.backend.count("items") == 3


def test_an_unknown_schema_mode_is_refused(db_dir: str) -> None:
    with pytest.raises(ValueError, match="schema_mode must be"):
        write_lancedb(
            dataset_of(make_table(3)),
            "items",
            uri=db_dir,
            schema_mode="evolve",  # type: ignore[arg-type]
        )
