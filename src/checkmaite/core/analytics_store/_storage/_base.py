from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import polars as pl

from checkmaite.core.analytics_store._schema import BaseRecord, RecordBatch


@dataclass(frozen=True)
class StorageWriteReceipt:
    """Metadata emitted by a single storage ``write()`` call.

    Attributes
    ----------
    run_table_files
        Maps each ``run_uid`` to ``{table_name: URI}`` for its payload table
        written by this call. The payload table is the one named as
        ``capability_table`` in the run's ``runs`` rows, which must be written
        in the same call. No other table is included.
    """

    run_table_files: dict[str, dict[str, str]] = field(default_factory=dict)

    def resolve_run_uri(self, run_uid: str) -> str | None:
        """Resolve the payload storage URI for ``run_uid`` from this receipt.

        Returns
        -------
        str | None
            The payload file/object URI written for this run when present in
            this receipt, else ``None``.
        """
        table_to_file = self.run_table_files.get(run_uid)
        if not table_to_file:
            return None

        if len(table_to_file) > 1:
            raise ValueError(
                f"Ambiguous run URI resolution for run_uid {run_uid!r}: "
                f"multiple payload tables present {sorted(table_to_file)!r}"
            )

        return next(iter(table_to_file.values()))


class StorageBackend(Protocol):
    """Protocol for analytics store storage backends.

    Implement this protocol to add new storage backends (e.g., Delta Lake,
    Lance, SQL databases). The default implementation is ParquetBackend.

    Storage is organized by table name:
    - ``runs`` — automatically populated run metadata
    - ``run_versions`` — automatically populated library versions
    - ``class_labels`` — automatically populated class names
    - ``dataeval_cleaning``, ``maite_evaluation``, etc. — capability data

    The primary query interface is SQL-based via query_sql(), which provides
    maximum flexibility for querying across tables.
    """

    def write(self, records: Sequence[BaseRecord]) -> None:
        """Write records to storage.

        Records are batched by table name for efficiency. Tables must be
        written in the order their first record appears in ``records``: the
        store passes payload records before ``runs`` records, so that a run's
        ``runs`` rows are stored only once its payload is.

        Repeated writes must be idempotent: queries see only the first rows
        written for each key, where the key is
        - ``run_uid`` for capability payload tables,
        - ``run_uid`` for ``run_versions``, whose rows for a run are written together,
        - ``(run_uid, source, entity_id, class_index)`` for ``class_labels``,
        - ``(run_uid, capability_table, entity_type, entity_id)`` for ``runs``
          rows without ``run_event_id``, plus ``run_event_id`` for rows with
          one.

        A backend may enforce this when writing, by dropping rows whose key is
        already stored (as :class:`ParquetBackend` does), or when reading, for
        example by appending every write and querying through views that keep
        the earliest rows per key, with compaction removing the duplicates.

        Parameters
        ----------
        records
            List of records to write. Each record is a ``BaseRecord``
            subclass with ``table_name`` and ``model_dump()``.
        """
        ...

    def write_with_receipt(self, records: Sequence[BaseRecord]) -> StorageWriteReceipt:
        """Write records to storage and return concrete write metadata.

        This is the receipt-aware variant used by callers that need exact file
        or object URIs for the data written by this call.
        """
        ...

    def write_batches(self, batches: Sequence[RecordBatch]) -> None:
        """Write column batches of per-example tables.

        :meth:`write` takes one ``BaseRecord`` per row. That suits aggregate
        tables, with a few rows per run, but per-example tables can have
        hundreds of thousands, such as one per detection box, and a Pydantic
        object per row is slow (1.7 s for 200k box rows, against 0.06 s as
        columns). A batch instead holds whole columns, already checked and
        typed by :meth:`RecordBatch.from_columns`, so the backend writes its
        ``frame`` as is.

        Only :class:`AnalyticsStore` calls this, after writing the runs'
        aggregate rows. It passes only non-empty batches, of runs that have a
        ``runs`` row. A backend must:

        - combine batches of the same ``table_name``, which have the same schema;
        - make queries of a per-example table see, across write calls, only
          the first rows written for each ``run_uid``, as for payload tables;
        - for a dataset table (a ``DatasetRecord`` subclass), which has no
          ``run_uid``, make queries see instead only the first rows written
          for each value of its record class's ``dedupe_key``: those of the
          first write call that has the key and, within it, of the first
          batch that has it. The store passes the runs' batches in run order,
          so the first run's rows win;
        - for a dataset table, raise ``ValueError`` rather than keep the
          first rows if a stored row or another batch names a datum, by
          ``dataset_id`` and ``datum_index``, with a different ``datum_id`` of
          the same ``datum_id_scheme``, other than ``"index"``: the same index
          then names two datums, such as in a dataset and a subset of it
          written under its ``id``.

        As for :meth:`write`, a backend may enforce this when writing or when
        reading.

        A backend that cannot write batches must not inherit this method's
        body silently: it raises, so per-example rows are never dropped
        without an error.

        Parameters
        ----------
        batches
            Batches to write, each the rows of one table.

        Raises
        ------
        NotImplementedError
            If the backend does not implement this method.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot write record batches (per-example tables).")

    def list_tables(self) -> list[str]:
        """List available tables in the store.

        Returns
        -------
        list[str]
            List of table names.
        """
        ...

    def get_run_uri(self, run_uid: str) -> str:
        """Return a concrete URI for ``run_uid``'s payload rows.

        The payload table is the one the run's ``runs`` rows name as its
        ``capability_table``.
        """
        ...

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
        """
        ...

    def query_sql(self, sql: str) -> pl.DataFrame:
        """Execute a SQL query against the store.

        All record fields are scalar (no nested types), so standard SQL
        filtering, aggregation and JOINs work directly.

        Available tables are named after capability types (e.g., "dataeval_cleaning",
        "maite_evaluation"). Use these names in your SQL queries.

        Parameters
        ----------
        sql
            SQL query string.

        Returns
        -------
        pl.DataFrame
            Query results.
        """
        ...
