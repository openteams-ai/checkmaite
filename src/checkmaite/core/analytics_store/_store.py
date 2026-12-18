from __future__ import annotations

import warnings

import polars as pl

from checkmaite.core.analytics_store._provenance import Provenance, ProvenanceLike
from checkmaite.core.analytics_store._schema import (
    BaseRecord,
    ClassLabelRecord,
    DatasetRecord,
    PerExampleRecord,
    RecordBatch,
    RunRecord,
    RunVersionRecord,
)
from checkmaite.core.analytics_store._storage import StorageBackend, StorageWriteReceipt
from checkmaite.core.capability_core import CapabilityRunBase


def _owned_batch(run: CapabilityRunBase, batch: object) -> RecordBatch:
    """Return ``batch`` if it is a per-example or dataset table batch whose rows all belong to ``run``.

    Per-example rows are deduplicated by ``run_uid``, so a row labelled with
    another run's ``run_uid`` would hide that run's own rows when it is written
    later. Dataset table rows have no ``run_uid`` and are deduplicated by
    dataset and datum, so a row naming a dataset the run did not use would
    hide that dataset's own rows instead: a run writes them only for its own
    datasets.
    """
    if not (isinstance(batch, RecordBatch) and issubclass(batch.record_type, (PerExampleRecord, DatasetRecord))):
        raise TypeError(
            f"{type(run).__name__}.extract_per_example() must return RecordBatch objects of "
            f"PerExampleRecord or DatasetRecord tables, got {batch!r}."
        )
    if issubclass(batch.record_type, DatasetRecord):
        datasets = {str(metadata["id"]) for metadata in run.dataset_metadata}
        dataset_ids = batch.frame.get_column("dataset_id").cast(pl.String).unique()
        others = sorted(dataset_ids.filter(~dataset_ids.is_in(sorted(datasets))).to_list())
        if others:
            raise ValueError(
                f"{type(run).__name__}.extract_per_example() returned rows of dataset table "
                f"{batch.table_name!r} for datasets {others}, which the run did not use; its datasets are "
                f"{sorted(datasets)}."
            )
        return batch
    run_uids = batch.frame.get_column("run_uid").cast(pl.String).unique()
    if run_uids.len() and run_uids.to_list() != [run.run_uid]:
        raise ValueError(
            f"{type(run).__name__}.extract_per_example() returned rows of table {batch.table_name!r} "
            f"labelled with run_uid {sorted(run_uids.drop_nulls().to_list())}, not the run's own "
            f"{run.run_uid!r}."
        )
    return batch


class AnalyticsStore:
    """Main interface for the analytics store.

    Provides methods to write records from capability runs and query stored data.
    Data is organized into per-capability tables (e.g., "dataeval_cleaning",
    "maite_evaluation"), plus an automatic ``runs`` table that maps each
    ``run_uid`` to human-readable identifiers (dataset IDs, model IDs, etc.),
    an automatic ``run_versions`` table with the library versions that
    went into each ``run_uid``, and an automatic ``class_labels`` table with
    the class names of each run's datasets and models.

    Write semantics distinguish payload artifacts from run-event history:
    queries see the payload rows of a ``run_uid`` from its first write call
    only, while ``runs`` rows are kept per the mapping key
    ``(run_uid, capability_table, entity_type, entity_id)`` unless callers
    provide an explicit ``run_event_id``. Run event IDs let separate jobs or
    other explicit run events preserve distinct run-history rows even when they
    reference the same deduplicated payload artifacts.

    The primary query interface is SQL-based via query_sql(), which provides
    maximum flexibility for filtering, joining, and aggregating data.

    Parameters
    ----------
    backend
        Storage backend to use (e.g., ParquetBackend).

    Example
    -------
    ```python
    from checkmaite.core.analytics_store import AnalyticsStore, ParquetBackend

    # Create store
    store = AnalyticsStore(ParquetBackend("./my_analytics_store"))

    # Run capabilities and write to store
    store.write([run1, run2])

    # Query via SQL — use the 'runs' table to filter by dataset
    results = store.query_sql('''
        SELECT c.*
        FROM dataeval_cleaning c
        JOIN runs r ON c.run_uid = r.run_uid
        WHERE r.entity_type = 'dataset' AND r.entity_id = 'CIFAR-10'
    ''')
    ```
    """

    def __init__(self, backend: StorageBackend) -> None:
        self._backend = backend

    @staticmethod
    def _build_run_records(
        run: CapabilityRunBase,
        capability_table: str,
        provenance: Provenance,
    ) -> list[RunRecord]:
        """Build ``runs`` table rows for a single capability run.

        One row is emitted per mapped entity (dataset, model, metric). Repeated
        writes of the same run remain idempotent unless callers provide
        distinct explicit ``run_event_id`` values.
        """
        run_uid = run.run_uid
        cap_id = run.capability_id
        provenance_kwargs = provenance.model_dump(mode="python", exclude_none=True)
        entities = [
            *[("dataset", ds["id"]) for ds in run.dataset_metadata],
            *[("model", m["id"]) for m in run.model_metadata],
            *[("metric", mt["id"]) for mt in run.metric_metadata],
        ]
        return [
            RunRecord(
                run_uid=run_uid,
                capability_id=cap_id,
                capability_table=capability_table,
                entity_type=entity_type,
                entity_id=entity_id,
                **provenance_kwargs,
            )
            for entity_type, entity_id in entities
        ]

    @staticmethod
    def _build_version_records(run: CapabilityRunBase) -> list[RunVersionRecord]:
        """Build ``run_versions`` table rows: one per library in ``run.versions``.

        The ``capability`` entry, the capability's own version, only invalidates
        the cache and is not recorded.
        """
        return [
            RunVersionRecord(run_uid=run.run_uid, kind="library", name=name, version=version)
            for name, version in sorted(run.versions.items())
            if name != "capability"
        ]

    @staticmethod
    def _build_class_label_records(run: CapabilityRunBase) -> list[ClassLabelRecord]:
        """Build ``class_labels`` table rows: one per ``index2label`` entry of each dataset and model."""
        entities = [
            *[("dataset", ds) for ds in run.dataset_metadata],
            *[("model", m) for m in run.model_metadata],
        ]
        return [
            ClassLabelRecord(
                run_uid=run.run_uid,
                source=source,
                entity_id=metadata["id"],
                class_index=int(class_index),
                class_name=str(class_name),
            )
            for source, metadata in entities
            for class_index, class_name in sorted(metadata.get("index2label", {}).items())
        ]

    def _collect_records(
        self,
        runs: list[CapabilityRunBase],
        *,
        provenance: ProvenanceLike | None = None,
    ) -> list[BaseRecord]:
        # Every run's payload records come first and its ``runs`` rows last. Backends write tables
        # in the order they first see them, so a run's ``runs`` rows are written only after its
        # payload, ``run_versions`` and ``class_labels`` rows, even when the runs have different
        # payload tables or some have no versions or class labels.
        payload_records: list[BaseRecord] = []
        side_records: list[BaseRecord] = []
        run_records: list[BaseRecord] = []
        base_provenance = Provenance.from_optional(provenance)

        for run in runs:
            # Capability-specific records (extracted first so we know the table name)
            extracted = list(run.extract())
            # A run's payload rows carry its run_uid; dataset table rows have none and come from
            # extract_per_example().
            not_run_rows = sorted(
                {type(record).__qualname__ for record in extracted if not isinstance(record, BaseRecord)}
            )
            if not_run_rows:
                raise TypeError(
                    f"{type(run).__name__}.extract() must return BaseRecord rows, got {not_run_rows}; return "
                    f"dataset tables from extract_per_example()."
                )
            payload_records.extend(extracted)

            # Auto-populate the runs table (only if extract produced records)
            if extracted:
                capability_tables = {record.table_name for record in extracted}
                if len(capability_tables) != 1:
                    raise ValueError(
                        "AnalyticsStore.write() expects extract() to emit records "
                        f"for exactly one payload table, got {sorted(capability_tables)!r}"
                    )

                capability_table = next(iter(capability_tables))
                run_records.extend(self._build_run_records(run, capability_table, base_provenance))
                side_records.extend(self._build_version_records(run))
                side_records.extend(self._build_class_label_records(run))

        return [*payload_records, *side_records, *run_records]

    @staticmethod
    def _collect_batches(runs: list[CapabilityRunBase], recorded_runs: set[str]) -> list[RecordBatch]:
        """Per-example batches of ``runs``, only for runs in ``recorded_runs``, which have ``runs`` rows."""
        batches: list[RecordBatch] = []
        seen: set[str] = set()
        for run in runs:
            # The same run passed twice in one call is written once.
            if run.run_uid in seen:
                continue
            seen.add(run.run_uid)
            run_batches = [batch for batch in run.extract_per_example() if _owned_batch(run, batch).frame.height]
            # A run's batches of one table are combined, so that the rows of a dataset table keep
            # the same rows however the run splits them into batches.
            by_table: dict[str, list[RecordBatch]] = {}
            for batch in run_batches:
                by_table.setdefault(batch.table_name, []).append(batch)
            run_batches = [
                parts[0]
                if len(parts) == 1
                else RecordBatch(parts[0].record_type, pl.concat([part.frame for part in parts]))
                for parts in by_table.values()
            ]
            if run.run_uid not in recorded_runs:
                # Without a runs row, per-example rows could not be joined to their run, and
                # get_run_uri would not find it, so they would be orphans.
                if run_batches:
                    warnings.warn(
                        f"Per-example tables of run {run.run_uid!r} ({run.capability_id}) were not written: its "
                        f"extract() returned no records, so the run has no 'runs' row to join them to.",
                        stacklevel=3,
                    )
                continue
            batches.extend(run_batches)
        return batches

    def write(
        self,
        runs: list[CapabilityRunBase],
        *,
        provenance: ProvenanceLike | None = None,
        per_example: bool = True,
    ) -> None:
        """Write capability runs to storage.

        For each run, this method:
        1. Calls ``run.extract()`` for capability-specific records.
        2. Emits rows into the ``runs`` table (automatic — maps run_uid
           to dataset/model/metric IDs), the ``run_versions`` table
           (the library versions in the run UID) and the ``class_labels``
           table (the ``index2label`` of each dataset and model).
        3. Unless ``per_example`` is false, calls ``run.extract_per_example()``
           and writes the per-example tables it returns, such as
           ``maite_evaluation_ic_per_datum``. They are written after the
           aggregate table, so an interrupted write is completed by writing
           the same runs again, but extracted and checked before it, so a
           run whose batches are invalid raises before anything is written.

        The write is not atomic across tables: each table is written on its
        own. The payload tables of all the runs are written before the
        ``runs`` table, so a run's ``runs`` rows mean its payload is
        complete. Readers may still see a run's aggregate rows before its
        per-example and dataset-table rows.

        Per-example tables are written after the aggregate table, so writing
        a run first with ``per_example=False`` and later with ``True``
        backfills them. Both writes must be of the same results: rows are
        kept per ``run_uid``, which is the same for two executions with the
        same inputs, so a stochastic capability run again would add
        per-example rows of the second execution beside the aggregate of the
        first.

        Repeated writes are idempotent for payload tables: queries see only the
        rows of a ``run_uid``'s first write, whether the storage backend drops
        later rows when writing or hides them when reading. The ``runs`` table
        preserves old idempotent mapping semantics unless callers provide
        explicit ``run_event_id`` values, as job backends do.

        Parameters
        ----------
        runs
            List of capability runs to write.
        provenance
            Optional explicit provenance values applied to every generated
            ``runs`` row. Process defaults are not read automatically; pass
            ``get_provenance_defaults()`` if you want to use configured defaults.
        per_example
            Whether to write per-example tables. They can hold millions of
            rows; pass ``False`` to write only dataset-level results.
        """
        _ = self.write_with_receipt(
            runs,
            provenance=provenance,
            per_example=per_example,
        )

    def write_with_receipt(
        self,
        runs: list[CapabilityRunBase],
        *,
        provenance: ProvenanceLike | None = None,
        per_example: bool = True,
    ) -> StorageWriteReceipt:
        """Write capability runs to storage and return concrete write metadata.

        This is the receipt-aware variant used by job-submission paths that need
        to resolve exact storage locations for newly written runs. The receipt
        names only the aggregate payload tables, never per-example tables.
        """
        if not runs:
            return StorageWriteReceipt()

        records = self._collect_records(runs, provenance=provenance)
        batches: list[RecordBatch] = []
        if per_example:
            # Collected and checked before anything is written, so an invalid batch writes no aggregate rows.
            recorded_runs = {record.run_uid for record in records if isinstance(record, RunRecord)}
            batches = self._collect_batches(runs, recorded_runs)
        receipt = self._backend.write_with_receipt(records)
        if batches:
            self._backend.write_batches(batches)
        return receipt

    def list_tables(self) -> list[str]:
        """List available tables in the store.

        Returns
        -------
        list[str]
            List of table names (e.g., ["dataeval_cleaning", "maite_evaluation"]).
        """
        return self._backend.list_tables()

    def get_run_uri(self, run_uid: str) -> str:
        """Return a concrete URI for ``run_uid`` in this store."""
        return self._backend.get_run_uri(run_uid)

    def describe_table(self, table_name: str) -> dict[str, str]:
        """Get schema information for a table.

        Parameters
        ----------
        table_name
            Name of the table to describe.

        Returns
        -------
        dict[str, str]
            Mapping of column names to their type strings.

        Example
        -------
        ```python
        schema = store.describe_table("dataeval_cleaning")
        # {
        #     'run_uid': 'String',
        #     'dataset_id': 'String',
        #     'exact_duplicate_count': 'Int64',
        #     'exact_duplicate_ratio': 'Float64',
        #     ...
        # }
        ```
        """
        return self._backend.describe_table(table_name)

    # TODO: Add convenience helpers (e.g. query_by_entity) or pre-registered
    # SQL views that flatten the ``runs`` table JOIN for common queries like
    # filtering by dataset.  Currently users must write the full JOIN manually:
    #
    #     SELECT c.* FROM dataeval_cleaning c
    #     JOIN runs r ON c.run_uid = r.run_uid
    #     WHERE r.entity_type = 'dataset' AND r.entity_id = 'CIFAR-10'

    def query_sql(self, sql: str) -> pl.DataFrame:
        """Execute a SQL query against the store.

        Tables are named after capability types. Use these names in your SQL queries.

        Parameters
        ----------
        sql
            SQL query string.

        Returns
        -------
        pl.DataFrame
            Query results.

        Example
        -------
        ```python
        # Query dataeval_cleaning table
        df = store.query_sql("SELECT run_uid, exact_duplicate_count FROM dataeval_cleaning")

        # Filter by date
        df = store.query_sql('''
            SELECT * FROM maite_evaluation
            WHERE created_at >= '2024-01-18'
        ''')

        # Join across capability tables (single-dataset convention)
        df = store.query_sql('''
            SELECT d.dataset_id, d.image_count, m.output_key, m.output_value
            FROM dataeval_cleaning d
            JOIN maite_evaluation m ON d.dataset_id = m.dataset_id
            WHERE m.is_primary AND m.scope = 'overall'
        ''')
        ```
        """
        return self._backend.query_sql(sql)
