import time
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl
from fsspec import AbstractFileSystem
from upath import UPath

from checkmaite.core.analytics_store._schema import BaseRecord, RecordBatch
from checkmaite.core.analytics_store._storage._base import StorageWriteReceipt

_RUNS_BASE_KEY = ["run_uid", "capability_table", "entity_type", "entity_id"]
_RUNS_EVENT_KEY = [*_RUNS_BASE_KEY, "run_event_id"]
_RUN_VERSIONS_KEY = ["run_uid", "kind", "name"]
_CLASS_LABELS_KEY = ["run_uid", "source", "entity_id", "class_index"]
# The key of a table whose record class does not declare another: rows are kept per run.
_RUN_KEY = ("run_uid",)
# Object stores whose new objects become visible only once their upload completes, so a table
# file can be written directly under its final key. Matches the remote protocols in
# ``checkmaite.jobs._store.REMOTE_ARTIFACT_STORE_PROTOCOLS``; core does not import the jobs layer.
_OBJECT_STORE_PROTOCOLS = frozenset({"s3", "s3a", "gs", "gcs", "abfs", "az"})


def _is_object_store(fs: AbstractFileSystem) -> bool:
    """Whether ``fs`` is an S3, GCS or Azure filesystem, from the protocols its class registers."""
    protocols = {fs.protocol} if isinstance(fs.protocol, str) else set(fs.protocol)
    return not protocols.isdisjoint(_OBJECT_STORE_PROTOCOLS)


def _existing_keys(existing_lf: pl.LazyFrame, keys: list[str], batch: pl.DataFrame) -> pl.DataFrame:
    """Distinct stored values of ``keys``, cast to the batch's types so they can be joined.

    A key column that held only nulls in the stored files, such as ``run_event_id``
    before any job wrote one, reads with the null type, which cannot be joined
    with the batch's string column. Only the batch's runs are read: every key
    starts with ``run_uid``, and filtering on it lets the scan skip other runs'
    files.
    """
    stored = _rows_of_batch_runs(existing_lf, batch).select(keys).unique().collect()
    return stored.cast({key: batch.schema[key] for key in keys})


def _rows_of_batch_runs(existing_lf: pl.LazyFrame, batch: pl.DataFrame) -> pl.LazyFrame:
    """The stored rows whose ``run_uid`` is one of the batch's."""
    return existing_lf.filter(pl.col("run_uid").is_in(batch.get_column("run_uid").unique().to_list()))


# The columns of a dataset table row that name its datum.
_DATUM_IDENTITY = ["dataset_id", "datum_index", "datum_id_scheme", "datum_id"]


def _check_datum_identity(table_name: str, identities: pl.DataFrame) -> None:
    """Raise if ``identities``, distinct rows of :data:`_DATUM_IDENTITY`, give one datum two IDs of one scheme.

    Within one ``dataset_id`` a ``datum_index`` must always name the same
    datum, so a dataset table keeps the first rows written for it. A subset
    or reordering of a dataset written under the dataset's ``id``, such as a
    DataEval ``View``, breaks that, and its rows would silently join another
    datum's. Index IDs are positions, so they cannot tell; other schemes can.
    """
    conflicts = (
        identities.filter(pl.col("datum_id_scheme") != "index")
        .group_by("dataset_id", "datum_index", "datum_id_scheme")
        .agg(pl.col("datum_id").unique().sort())
        .filter(pl.col("datum_id").list.len() > 1)
        .sort("dataset_id", "datum_index")
    )
    if conflicts.height:
        first = conflicts.row(0, named=True)
        raise ValueError(
            f"Dataset table {table_name!r} would name datum {first['datum_index']} of dataset "
            f"{first['dataset_id']!r} with different {first['datum_id_scheme']} IDs {first['datum_id']} "
            f"({conflicts.height} datum(s) in all). Within one dataset id, a datum index must always name the same "
            f"datum: a subset or reordering of a dataset, such as a DataEval View, is a different dataset and needs "
            f"its own id."
        )


class ParquetBackend:
    """Parquet-based storage backend for the analytics store.

    Uses Polars for reading, writing, and querying Parquet files.
    Data is written as plain Parquet files in a flat directory per table::

        {base_path}/
            dataeval_cleaning/
                {timestamp}.parquet
            maite_evaluation/
                {timestamp}.parquet
            runs/
                {timestamp}.parquet
            class_labels/
                {timestamp}.parquet

    This layout is intentionally simple — plain Parquet in flat
    directories — so that the files are directly readable by any tool
    or future backend (Delta Lake, Iceberg, DuckDB, Snowflake, etc.)
    without requiring awareness of a custom directory convention.
    Date-based filtering uses the ``created_at`` column in SQL rather
    than physical partitioning.

    It is a backend for testing and single users, and allows one writer at
    a time: a write checks the stored keys and then adds a file, so two
    processes writing the same keys at once, such as two runs on one
    dataset, can both store them.

    Parameters
    ----------
    uri
        Base directory or object-store prefix for storing parquet files.
    storage_options
        Optional Polars storage options passed through to parquet I/O.
    """

    def __init__(self, uri: str, storage_options: dict[str, Any] | None = None) -> None:
        self._path = UPath(uri)
        self._storage_options = dict(storage_options or {})

    @property
    def path(self) -> UPath:
        """The base directory or object-store prefix where parquet files are stored."""
        return self._path

    def _table_path(self, table_name: str) -> UPath:
        return self._path / table_name

    @staticmethod
    def _group_records(records: Sequence[BaseRecord]) -> dict[str, list[dict[str, Any]]]:
        batches: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            # mode="python" preserves native Python types (e.g. datetime) so that
            # Polars maps them to the correct dtypes (e.g. Datetime instead of Utf8).
            # mode="json" would serialize datetimes to ISO strings, losing type
            # fidelity in the Parquet file and breaking temporal SQL comparisons.
            batches[record.table_name].append(record.model_dump(mode="python"))
        return batches

    @staticmethod
    def _record_frame(record_type: type[BaseRecord], rows: list[dict[str, Any]]) -> pl.DataFrame:
        """Build a table's frame from record rows, with the columns' declared types.

        Polars infers a column's type from its values, so a column holding only
        nulls in this write, such as an optional ``class_name``, would be written
        as ``Null``. Each file would then have a different type for the column,
        and reading the table folder directly, with a pyarrow dataset or a Polars
        glob scan, fails when a ``Null`` file comes first. Casting to the record
        class's declared types (:meth:`BaseRecord.polars_schema`) writes the
        column with its type instead.

        A table has one record class; one whose fields have no single column
        type, such as ``int | str``, keeps the inferred types.
        """
        frame = pl.DataFrame(rows, infer_schema_length=None)
        try:
            declared = record_type.polars_schema()
        except TypeError:
            return frame
        return frame.cast({name: dtype for name, dtype in declared.items() if name in frame.columns})

    @staticmethod
    def _validate_schema_compatibility(
        table_name: str,
        batch: pl.DataFrame,
        existing_schema: dict[str, pl.DataType],
    ) -> None:
        for col_name, new_dtype in batch.schema.items():
            if (
                col_name in existing_schema
                and existing_schema[col_name] != new_dtype
                and existing_schema[col_name] != pl.Null
                and new_dtype != pl.Null
            ):
                raise TypeError(
                    f"Schema mismatch for table '{table_name}', column '{col_name}': "
                    f"existing type is {existing_schema[col_name]}, "
                    f"new type is {new_dtype}. "
                    f"Changing column types is not supported."
                )

    @staticmethod
    def _dedupe_runs_within_batch(batch: pl.DataFrame) -> pl.DataFrame:
        # If there is no run-event column, or it is all null, all rows use the base key.
        if "run_event_id" not in batch.columns or batch.get_column("run_event_id").null_count() == batch.height:
            # Keep one row per run/entity mapping, keeping the first one seen.
            return batch.unique(subset=_RUNS_BASE_KEY, maintain_order=True)

        # Add row numbers so we can restore the original order after splitting rows.
        indexed = batch.with_row_index("__row_nr")
        # Store the deduped row groups that we will join back together.
        parts: list[pl.DataFrame] = []

        # Rows without run_event_id use the base key.
        without_event = indexed.filter(pl.col("run_event_id").is_null()).unique(
            subset=_RUNS_BASE_KEY,
            maintain_order=True,
        )
        # Add rows that remain after base-key dedupe.
        if not without_event.is_empty():
            # Save them for the final output.
            parts.append(without_event)

        # Rows with run_event_id use the event key.
        with_event = indexed.filter(pl.col("run_event_id").is_not_null()).unique(
            subset=_RUNS_EVENT_KEY,
            maintain_order=True,
        )
        # Add rows that remain after event-key dedupe.
        if not with_event.is_empty():
            # Save them for the final output.
            parts.append(with_event)

        # If the input had no rows, there is nothing to join back together.
        if not parts:
            # Return the original empty batch.
            return batch

        # Join the groups, restore input order, and drop the temporary row number.
        return pl.concat(parts, how="diagonal_relaxed").sort("__row_nr").drop("__row_nr")

    @staticmethod
    def _dedupe_runs_batch(
        batch: pl.DataFrame,
        existing_lf: pl.LazyFrame,
        existing_schema: dict[str, pl.DataType],
    ) -> pl.DataFrame:
        # If existing data lacks the base key columns, we cannot compare rows.
        if not all(col in existing_schema for col in _RUNS_BASE_KEY):
            # Keep the whole batch.
            return batch

        # If there is no run-event column, or it is all null, all rows use the base key.
        if "run_event_id" not in batch.columns or batch.get_column("run_event_id").null_count() == batch.height:
            # Read the base keys that are already stored.
            existing_keys = _existing_keys(existing_lf, _RUNS_BASE_KEY, batch)
            # Keep only rows whose base key is not already stored.
            return batch.join(existing_keys, on=_RUNS_BASE_KEY, how="anti")

        # Add row numbers so we can restore the original order after splitting rows.
        indexed = batch.with_row_index("__row_nr")
        # Store the row groups that survive comparison with existing data.
        parts: list[pl.DataFrame] = []

        # Rows without run_event_id compare to existing rows by the base key.
        without_event = indexed.filter(pl.col("run_event_id").is_null())
        # Skip this work when there are no no-event rows.
        if not without_event.is_empty():
            # Read the base keys that are already stored.
            existing_base_keys = _existing_keys(existing_lf, _RUNS_BASE_KEY, batch)
            # Keep only no-event rows whose base key is not already stored.
            without_event = without_event.join(existing_base_keys, on=_RUNS_BASE_KEY, how="anti")
            # Add rows that remain after comparing with existing data.
            if not without_event.is_empty():
                # Save them for the final output.
                parts.append(without_event)

        # Rows with run_event_id compare to existing rows by the event key.
        with_event = indexed.filter(pl.col("run_event_id").is_not_null())
        # Skip this work when there are no event rows.
        if not with_event.is_empty():
            # Older stored data may not have run_event_id yet.
            if "run_event_id" in existing_schema:
                # Read the event keys that are already stored.
                existing_event_keys = _existing_keys(existing_lf, _RUNS_EVENT_KEY, batch)
                # Keep only event rows whose event key is not already stored.
                with_event = with_event.join(existing_event_keys, on=_RUNS_EVENT_KEY, how="anti")
            # Add rows that remain after comparing with existing data.
            if not with_event.is_empty():
                # Save them for the final output.
                parts.append(with_event)

        # If no rows survived, return an empty batch with the same columns.
        if not parts:
            # head(0) keeps the schema but removes all rows.
            return batch.head(0)

        # Join the groups, restore input order, and drop the temporary row number.
        return pl.concat(parts, how="diagonal_relaxed").sort("__row_nr").drop("__row_nr")

    @staticmethod
    def _dedupe_payload_batch(batch: pl.DataFrame, existing_lf: pl.LazyFrame) -> pl.DataFrame:
        existing_uids = (
            _rows_of_batch_runs(existing_lf, batch).select("run_uid").unique().collect().to_series().to_list()
        )
        return batch.filter(~pl.col("run_uid").is_in(existing_uids))

    @staticmethod
    def _first_batch_rows(table_name: str, parts: Sequence[pl.DataFrame], key: Sequence[str]) -> pl.DataFrame:
        """Concatenate ``parts`` keeping, for each value of ``key``, only the rows of the first part that has it.

        Dataset table rows have no ``run_uid`` to tell runs apart, so the store's
        batches, passed in run order, are told apart by position. Raises
        ``ValueError`` if two parts name one datum with different IDs (see
        :func:`_check_datum_identity`).
        """
        if len(parts) == 1:
            return parts[0]
        if all(name in parts[0].columns for name in _DATUM_IDENTITY):
            _check_datum_identity(table_name, pl.concat([part.select(_DATUM_IDENTITY).unique() for part in parts]))
        numbered = [part.with_columns(pl.lit(index, pl.Int64).alias("__part")) for index, part in enumerate(parts)]
        combined = pl.concat(numbered)
        return combined.filter(pl.col("__part") == pl.col("__part").first().over(list(key))).drop("__part")

    @staticmethod
    def _dedupe_key_batch(
        table_name: str,
        batch: pl.DataFrame,
        existing_lf: pl.LazyFrame,
        existing_schema: Mapping[str, pl.DataType],
        key: Sequence[str],
    ) -> pl.DataFrame:
        """Drop the rows whose ``key`` is already stored.

        Raises ``ValueError`` if a stored row names one of the batch's datums
        with a different ``datum_id`` of the same scheme (see
        :func:`_check_datum_identity`).
        """
        # Stored files without every key column, written before the table had them, cannot be compared.
        if not all(name in existing_schema for name in key):
            return batch
        batch_keys = batch.select(key)
        # Only stored rows of the batch's datasets and datum range can match, so the rest is not read.
        index = batch_keys.get_column("datum_index")
        candidates = existing_lf.filter(
            pl.col("dataset_id")
            .cast(pl.String)
            .is_in(batch_keys.get_column("dataset_id").cast(pl.String).unique().to_list())
            & pl.col("datum_index").is_between(index.min(), index.max())
        )
        queries = [candidates.select(key).unique()]
        check_identity = all(name in existing_schema and name in batch.columns for name in _DATUM_IDENTITY)
        if check_identity:
            queries.append(candidates.select(_DATUM_IDENTITY).unique())
        stored_frames = pl.collect_all(queries)
        stored = stored_frames[0].cast(batch_keys.schema)
        if check_identity:
            identity_schema = batch.select(_DATUM_IDENTITY).schema
            _check_datum_identity(
                table_name,
                pl.concat([batch.select(_DATUM_IDENTITY).unique(), stored_frames[1].cast(identity_schema)]).unique(),
            )
        kept = batch_keys.with_row_index("__row_nr").join(stored, on=list(key), how="anti").get_column("__row_nr")
        return batch.select(pl.all().gather(kept.sort()))

    @classmethod
    def _dedupe_within_batch(cls, table_name: str, batch: pl.DataFrame) -> pl.DataFrame:
        """Drop rows that repeat within one write of the tables the store fills itself."""
        if table_name == "runs":
            return cls._dedupe_runs_within_batch(batch)
        if table_name == "run_versions":
            # The same run written twice in one call gives the same version rows twice.
            return batch.unique(subset=_RUN_VERSIONS_KEY, maintain_order=True)
        if table_name == "class_labels":
            return batch.unique(subset=_CLASS_LABELS_KEY, maintain_order=True)
        # Payload rows are not deduplicated within a write; dataset table batches are by ``write_batches``.
        return batch

    @classmethod
    def _dedupe_against_stored(
        cls,
        table_name: str,
        batch: pl.DataFrame,
        existing_lf: pl.LazyFrame,
        existing_schema: Mapping[str, pl.DataType],
        key: tuple[str, ...],
    ) -> pl.DataFrame:
        """Drop the rows of ``batch`` that the table already holds, by the table's key."""
        if table_name == "runs":
            return cls._dedupe_runs_batch(batch, existing_lf, dict(existing_schema))
        if table_name == "class_labels":
            existing = _existing_keys(existing_lf, _CLASS_LABELS_KEY, batch)
            return batch.join(existing, on=_CLASS_LABELS_KEY, how="anti")
        if key != _RUN_KEY:
            return cls._dedupe_key_batch(table_name, batch, existing_lf, existing_schema, key)
        if "run_uid" in existing_schema:
            return cls._dedupe_payload_batch(batch, existing_lf)
        return batch

    def _scan_table(self, table_name: str, *, include_file_paths: str | None = None) -> pl.LazyFrame | None:
        """Scan every Parquet file of a table as one frame, or return ``None`` if it has none.

        Files written by different CheckMAITE versions can have different
        columns, for example after a record gains a field. Each file is scanned
        on its own and the scans are combined by column name, so a column that
        an older file lacks reads as null. A single glob scan would instead use
        one file's schema for all of them and fail on the others' extra columns.
        """
        files = sorted(self._table_path(table_name).glob("*.parquet"), key=str)
        if not files:
            return None
        frames = [
            pl.scan_parquet(
                str(file),
                include_file_paths=include_file_paths,
                storage_options=(self._storage_options or None),
            )
            for file in files
        ]
        return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]

    def _write_impl(self, records: Sequence[BaseRecord]) -> StorageWriteReceipt:
        if not records:
            return StorageWriteReceipt()
        # A table has one record class (see ``BaseRecord``).
        record_types: dict[str, type[BaseRecord]] = {record.table_name: type(record) for record in records}
        return self._write_frames(
            {
                table: self._record_frame(record_types[table], rows)
                for table, rows in self._group_records(records).items()
            },
            {table: record_type.dedupe_key for table, record_type in record_types.items()},
        )

    def _write_frames(
        self, frames: dict[str, pl.DataFrame], dedupe_keys: Mapping[str, tuple[str, ...]]
    ) -> StorageWriteReceipt:
        run_table_files: dict[str, dict[str, str]] = defaultdict(dict)
        # A run's payload table is the one its ``runs`` rows name, written in the same call.
        runs = frames.get("runs")
        payload_tables = set() if runs is None else set(runs.select("run_uid", "capability_table").unique().iter_rows())

        for table_name, frame in frames.items():
            key = dedupe_keys.get(table_name, _RUN_KEY)
            batch = self._dedupe_within_batch(table_name, frame)

            output_dir = self._table_path(table_name)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Errors reading existing files propagate: treating them as an empty table would skip
            # deduplication and write duplicate rows.
            existing_lf = self._scan_table(table_name)
            if existing_lf is not None:
                existing_schema = existing_lf.collect_schema()
                self._validate_schema_compatibility(table_name, batch, existing_schema)
                batch = self._dedupe_against_stored(table_name, batch, existing_lf, existing_schema, key)
                if batch.is_empty():
                    continue

            timestamp = int(time.time() * 1000)
            output_file = output_dir / f"{timestamp}_{uuid.uuid4().hex[:8]}.parquet"
            output_file_str = str(output_file)
            if _is_object_store(output_file.fs):
                # S3, GCS and Azure show a new object only once its upload completes, and the
                # key is unique, so write it directly: their "rename" is a copy plus delete.
                # Don't rename here: Polars writes through its own client, so fsspec's cached
                # listing of the table misses the new object, and renaming it raised
                # FileNotFoundError without contacting the store. Clear that cache so the next
                # write's scan sees this file.
                batch.write_parquet(output_file_str, storage_options=(self._storage_options or None))
                output_file.fs.invalidate_cache(output_dir.path)
            else:
                # Any other filesystem, local disk included, may show a file while it is being
                # written, so write it under a name reads ignore and rename it once complete: a
                # crashed or concurrent write then never leaves a truncated file that breaks
                # every later read. Clear any cached listing first so the rename can find the
                # file Polars wrote; on local disk this does nothing.
                partial_file = output_dir / f"{output_file.name}.tmp"
                batch.write_parquet(str(partial_file), storage_options=(self._storage_options or None))
                partial_file.fs.invalidate_cache(output_dir.path)
                partial_file.rename(output_file)

            if "run_uid" in batch.columns:
                for run_uid in batch.get_column("run_uid").drop_nulls().unique().to_list():
                    if (run_uid, table_name) in payload_tables:
                        run_table_files[str(run_uid)][table_name] = output_file_str

        return StorageWriteReceipt(
            run_table_files={run_uid: dict(table_map) for run_uid, table_map in run_table_files.items()},
        )

    def write(self, records: Sequence[BaseRecord]) -> None:
        """Write records to storage, batched by table.

        Records are grouped by table name and written as one Parquet
        file per table per ``write()`` call, in the order each table's
        first record appears in ``records``.

        Dedupe semantics are table-specific:
        - capability payload tables and the ``run_versions`` table are
          idempotent by ``run_uid`` across repeated write calls,
        - the ``class_labels`` table deduplicates by
          ``(run_uid, source, entity_id, class_index)``, within and across
          write calls,
        - the ``runs`` table deduplicates rows without ``run_event_id`` by
          mapping key ``(run_uid, capability_table, entity_type, entity_id)``,
          and rows with ``run_event_id`` by provenance-aware mapping key
          ``(run_uid, capability_table, entity_type, entity_id, run_event_id)``.
        """
        _ = self._write_impl(records)

    def write_with_receipt(self, records: Sequence[BaseRecord]) -> StorageWriteReceipt:
        """Write records to storage and return concrete write metadata."""
        return self._write_impl(records)

    def write_batches(self, batches: Sequence[RecordBatch]) -> None:
        """Write column batches, such as per-example tables, one Parquet file per table.

        Batches of the same table are combined first. Like capability payload
        tables, each per-example table is idempotent by ``run_uid`` across
        write calls. A dataset table, which has no ``run_uid``, keeps
        instead the first rows written for each value of its record class's
        ``dedupe_key``, across write calls and within one: of the batches in
        one call, the first batch's rows for a key win. The store passes the
        runs' batches in run order, so the first run's rows win. A dataset
        table write raises ``ValueError``, and writes nothing to that table,
        if it would give a datum of a dataset a different ``datum_id`` of the
        same scheme than a stored row or another batch does, other than
        ``"index"``.
        """
        frames: dict[str, list[pl.DataFrame]] = defaultdict(list)
        dedupe_keys: dict[str, tuple[str, ...]] = {}
        for batch in batches:
            # The frame may have been changed in place since the batch was built.
            batch.check()
            frame = batch.frame
            if frames[batch.table_name] and frames[batch.table_name][0].schema != frame.schema:
                raise TypeError(f"Batches for table {batch.table_name!r} have different schemas.")
            frames[batch.table_name].append(frame)
            dedupe_keys[batch.table_name] = batch.record_type.dedupe_key
        _ = self._write_frames(
            {
                table: pl.concat(parts)
                if dedupe_keys[table] == _RUN_KEY
                else self._first_batch_rows(table, parts, dedupe_keys[table])
                for table, parts in frames.items()
                if sum(map(len, parts))
            },
            dedupe_keys,
        )

    def list_tables(self) -> list[str]:
        """List available tables in the store."""
        try:
            if not self._path.exists():
                return []
            return [d.name for d in self._path.iterdir() if d.is_dir() and not d.name.startswith(".")]
        except (FileNotFoundError, OSError):
            return []

    def get_run_uri(self, run_uid: str) -> str:
        """Return the Parquet file holding ``run_uid``'s payload rows.

        The payload table is the one the run's ``runs`` rows name as its
        ``capability_table``.
        """
        runs = self._scan_table("runs")
        tables = (
            []
            if runs is None
            else runs.filter(pl.col("run_uid") == run_uid)
            .select("capability_table")
            .unique()
            .collect()
            .to_series()
            .to_list()
        )
        if len(tables) > 1:
            raise ValueError(f"Run UID {run_uid!r} names several payload tables in 'runs': {sorted(tables)}")
        for table_name in tables:
            lf = self._scan_table(table_name, include_file_paths="__file_path")
            if lf is None or "run_uid" not in lf.collect_schema():
                continue
            match = lf.filter(pl.col("run_uid") == run_uid).select("__file_path").unique().collect()

            if match.is_empty():
                continue

            return str(match["__file_path"][0])

        raise ValueError(f"Run UID {run_uid!r} not found in parquet store {str(self._path)!r}")

    def describe_table(self, table_name: str) -> dict[str, str]:
        """Get schema information for a table.

        Parameters
        ----------
        table_name
            Name of the table to describe.

        Returns
        -------
        dict[str, str]
            Mapping of column names to their Polars dtype strings.

        Raises
        ------
        ValueError
            If the table does not exist or has no data.
        """
        table_path = self._table_path(table_name)

        if not table_path.exists():
            raise ValueError(f"Table '{table_name}' does not exist")

        try:
            lf = self._scan_table(table_name)
            if lf is None:
                raise ValueError("it has no data files")
            schema = lf.collect_schema()
            return {name: str(dtype) for name, dtype in schema.items()}
        except Exception as e:
            raise ValueError(f"Could not read schema for table '{table_name}': {e}") from e

    def query_sql(self, sql: str) -> pl.DataFrame:
        """Execute a SQL query using Polars SQLContext.

        All available tables are registered with their table names.
        """
        tables = self.list_tables()
        if not tables:
            return pl.DataFrame()

        ctx = pl.SQLContext()

        for table_name in tables:
            try:
                lf = self._scan_table(table_name)
                if lf is None:
                    continue
                ctx.register(table_name, lf)
            except (pl.exceptions.ComputeError, pl.exceptions.SchemaError, FileNotFoundError, OSError):
                continue

        registered = ctx.tables()
        try:
            result = ctx.execute(sql).collect()
        except Exception as e:
            raise ValueError(
                f"SQL query failed.\n"
                f"  Registered tables: {registered}\n"
                f"  Error: {e}\n"
                f"  Note: Polars SQLContext supports a subset of SQL. "
                f"CTEs, some window functions, and certain aggregations may not be available."
            ) from e

        return result
