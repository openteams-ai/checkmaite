"""Analytics Store - structured storage for capability run data.

This module provides storage for capability run outputs in a queryable format,
with each capability type having its own table with typed fields.

Key Components
--------------
- BaseRecord: Base class for capability-specific records
- AnalyticsStore: Main API for writing runs and querying via SQL
- ParquetBackend: Default storage backend using Parquet files
- RunRecord: Auto-populated run metadata with flat provenance columns
- RunVersionRecord: Auto-populated library versions of each run
- ClassLabelRecord: Auto-populated class names of each run's datasets and models
- PerExampleRecord, RecordBatch: per-example tables (one row per datum or box),
  written from ``CapabilityRunBase.extract_per_example()`` as column batches
- DatasetRecord: dataset tables, facts about a dataset's datums
  written once per dataset; they have no ``run_uid``
- TableRecord: base of ``BaseRecord`` and ``DatasetRecord``

Usage
-----
```python
from checkmaite.core.analytics_store import AnalyticsStore, ParquetBackend, get_provenance_defaults

# Create store
store = AnalyticsStore(ParquetBackend("./my_analytics_store"))

# Run capabilities
run1 = capability.run(datasets=[ds1])
run2 = capability.run(datasets=[ds2])

# Write runs to store. Pass provenance explicitly if you want configured/env defaults.
store.write([run1, run2], provenance=get_provenance_defaults())

# List available tables
tables = store.list_tables()  # ["runs", "dataeval_cleaning", "maite_evaluation"]

# Query capability data filtered by dataset (via the auto-populated 'runs' table)
results = store.query_sql('''
    SELECT c.*
    FROM dataeval_cleaning c
    JOIN runs r ON c.run_uid = r.run_uid
    WHERE r.entity_type = 'dataset' AND r.entity_id = 'CIFAR-10'
''')

# Join across capability tables (single-dataset capabilities use dataset_id)
results = store.query_sql('''
    SELECT d.image_count, m.output_value
    FROM dataeval_cleaning d
    JOIN maite_evaluation m ON d.dataset_id = m.dataset_id
    WHERE m.output_key = 'accuracy' AND m.scope = 'overall'
''')
```

Custom Records
--------------
To add extraction support to a new capability, create a record class
that extends BaseRecord (a Pydantic model) and override the ``extract()``
method on your CapabilityRunBase subclass.

**All record fields must be scalar types** (str, int, float, bool, bytes,
datetime, or Optional variants).  Nested types (list, dict, etc.) are
rejected at class-definition time.  If a capability produces
variable-length data, ``extract()`` should return multiple records.

**Convention:** Single-dataset capabilities should include a field
named ``dataset_id: str``.  This enables direct JOINs across
capability tables without routing through the ``runs`` table.
Multi-dataset capabilities do not currently have a convention for
cross-capability JOINs; use the ``runs`` table instead.

```python
from checkmaite.core.analytics_store import BaseRecord


class MyCapabilityRecord(BaseRecord, table_name="my_capability"):
    dataset_id: str  # Convention: enables cross-capability JOINs
    my_metric: float
    my_count: int


class MyCapabilityRun(CapabilityRunBase[MyConfig, MyOutputs]):
    def extract(self) -> list[MyCapabilityRecord]:
        run_uid = self.run_uid
        return [
            MyCapabilityRecord(
                run_uid=run_uid,
                dataset_id=d["id"],
                my_metric=self.outputs.some_value,
                my_count=self.outputs.count,
            )
            for d in self.dataset_metadata
        ]
```

Per-example tables
------------------
Results for every datum or box go in per-example tables: record classes
that extend ``PerExampleRecord`` (a datum of a run is identified by
``run_uid`` and ``datum_index``; ``datum_id`` names the source datum),
returned from ``CapabilityRunBase.extract_per_example()`` as ``RecordBatch``
column batches rather than one record per row. Batches check column types
and nullability, not Pydantic constraints or validators; declare a fixed set
of values as a ``Literal`` of strings, which is stored as text and checked.
``AnalyticsStore.write()`` writes them after the aggregate table;
``per_example=False`` skips them.
They are not payload tables, so run URIs never point at them.

```python
class MyPerDatumRecord(PerExampleRecord, table_name="my_capability_per_datum"):
    dataset_id: str
    score: float


class MyCapabilityRun(CapabilityRunBase[MyConfig, MyOutputs]):
    def extract_per_example(self) -> list[RecordBatch]:
        return [
            RecordBatch.from_columns(
                MyPerDatumRecord,
                {
                    "run_uid": self.run_uid,
                    "dataset_id": self.dataset_metadata[0]["id"],
                    "datum_index": self.outputs.datum_index,  # arrays, one value per row
                    "datum_id": self.outputs.datum_ids,
                    "datum_id_scheme": self.outputs.datum_id_schemes,
                    "score": self.outputs.scores,
                },
            )
        ]
```
"""

from checkmaite.core.analytics_store._provenance import (
    Provenance,
    ProvenanceLike,
    configure_provenance,
    get_provenance_defaults,
    reset_provenance,
)
from checkmaite.core.analytics_store._schema import (
    DATUM_ID_SCHEMES,
    BaseRecord,
    ClassLabelRecord,
    DatasetRecord,
    PerExampleRecord,
    RecordBatch,
    RunRecord,
    RunVersionRecord,
    TableRecord,
)
from checkmaite.core.analytics_store._storage import ParquetBackend, StorageBackend, StorageWriteReceipt
from checkmaite.core.analytics_store._store import AnalyticsStore

__all__ = [
    "DATUM_ID_SCHEMES",
    "BaseRecord",
    "ClassLabelRecord",
    "DatasetRecord",
    "PerExampleRecord",
    "RecordBatch",
    "AnalyticsStore",
    "ParquetBackend",
    "Provenance",
    "ProvenanceLike",
    "RunRecord",
    "RunVersionRecord",
    "StorageBackend",
    "StorageWriteReceipt",
    "TableRecord",
    "configure_provenance",
    "get_provenance_defaults",
    "reset_provenance",
]
