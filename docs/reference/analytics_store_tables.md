# Analytics store tables

The analytics store keeps CheckMAITE results as a set of flat tables: a data
lake that you query with SQL or read with any Parquet tool. This page lists
the kinds of table CheckMAITE writes, how they join, and the rules the store
relies on. For a walkthrough, see the
[analytics store guide](../development/analytics_store_guide.ipynb); for
writing from distributed jobs, see
[Analytics store in distributed execution](../development/job_submission/analytics_store.md).

## Tables

- **Payload table**, such as `maite_evaluation`: the run's dataset-level
  results, from the run's `extract()`. One row per result, such as one per
  metric.
- **`runs`**: what each run used and where its results are, filled by the
  store. One row per dataset, model and metric of a run.
- **`run_versions`**: the exact library versions each run used, filled by the
  store. One row per library in the run's `run_uid`.
- **`class_labels`**: the class names of each run's datasets and models,
  filled by the store. One row per class in the `index2label` of each dataset
  and model.
- **Per-example table**, such as `maite_evaluation_ic_per_datum`: the run's
  results below the dataset level, from the run's `extract_per_example()`. One
  row per datum, or per item within a datum, such as a box.
- **Dataset table**: facts about a dataset's datums, such as their
  metadata, that are the same in every run on the dataset. Also from
  `extract_per_example()`, but kept once per dataset rather than once per
  run, so it has no `run_uid`; see
  [Dataset tables store each fact once](#datasets).

Each capability defines its own tables with a record class: a `BaseRecord`
subclass for a payload table, a `PerExampleRecord` subclass for a
per-example table and a `DatasetRecord` subclass for a dataset table, which
also declares the table's key in its `dedupe_key`. The store fills `runs`,
`run_versions` and `class_labels` itself.

## Joining tables

Every row has a `created_at` timestamp. Every row of every table except
dataset tables also has a `run_uid`, the ID of the run that wrote it,
and these tables join on `run_uid`:

```sql
-- Payload results with the datasets they were computed on
SELECT e.*, r.entity_id AS dataset_id
FROM maite_evaluation e
JOIN runs r ON e.run_uid = r.run_uid
WHERE r.entity_type = 'dataset'
```

A per-example table holds the rows a dataset-level result is computed from,
so aggregate results are `GROUP BY`s over it. Per-example tables of different
runs and capabilities join on `datum_id` and `datum_id_scheme`.

A dataset table holds one set of rows per dataset, whichever run wrote
them, and has no `run_uid`: join it on `dataset_id` and `datum_index`.

## Columns

### `runs`

- `capability_id`: the capability that produced the run.
- `capability_table`: the run's payload table.
- `entity_type`: `"dataset"`, `"model"` or `"metric"`.
- `entity_id`: the ID of that dataset, model or metric.
- `user_id`, `workspace_id`, `job_id`, `backend`, `submitted_at`,
  `completed_at`, `environment`, `executor`, `cluster_id`, `request_id` and
  `run_event_id`: optional provenance of the write, such as the job that
  produced it; see
  [Provenance in run history](../development/job_submission/analytics_store.md#provenance-in-run-history).

### `run_versions`

- `kind`: `"library"`.
- `name`: the library, such as `dataeval`.
- `version`: its exact installed version.

Capabilities with no library dependencies, such as MAITE Evaluation, have no
rows here.

### `class_labels`

- `source`: `"dataset"` or `"model"`, whose `index2label` the row comes from.
- `entity_id`: the ID of that dataset or model, so the datasets of a
  two-dataset run are told apart.
- `class_index`: the integer class label.
- `class_name`: its name.

Datasets and models without an `index2label` have no rows here. Join it to
turn integer labels, such as those of a per-example table, into names:

```sql
-- Name the true class of every image
SELECT p.datum_id, p.true_label, l.class_name AS true_class
FROM maite_evaluation_ic_per_datum p
JOIN class_labels l
  ON l.run_uid = p.run_uid AND l.entity_id = p.dataset_id
  AND l.class_index = p.true_label
WHERE l.source = 'dataset'
```

Name a predicted label with the model's rows (`source = 'model'`,
`entity_id = p.model_id`) instead, since a model's classes can differ from
the dataset's.

### Every per-example table

- `datum_index`: position of the datum in the dataset the capability ran on.
- `datum_id`: ID of the source datum, as text.
- `datum_id_scheme`: how `datum_id` was obtained: `"content"` (from the
  datum's content), `"metadata"` (the datum metadata `id`) or `"index"` (the
  datum's position).
- `augmentation_id`: ID of the augmentation applied to the datum, or null for
  the original.

A dataset table has `dataset_id`, `datum_index`, `datum_id` and
`datum_id_scheme`, but no `run_uid` and no `augmentation_id`: an augmentation
is applied by a run, not held by the dataset.

## Rules and assumptions

### Datasets

- **A dataset's `id` identifies its contents.** If anything in the dataset
  changes, its data, labels, datum metadata, which datums it holds or their
  order, its `id` must change too. Reading it must be deterministic too:
  `dataset[i]` returns the same datum every time, so random transforms
  belong in an augmentation, whose `id` includes its seed. The store relies
  on this: within one `dataset_id`, a `datum_index` always names the same
  datum, with the same metadata, in every run. Results stored under an `id`
  whose contents changed are wrong without a warning, as are cached results;
  see
  [What you are responsible for: IDs](../development/key_concepts.md#what-you-are-responsible-for-ids).
- **Dataset tables store each fact once.** A datum's metadata, such as the
  weather it was taken in, is the same in every run on its dataset, by the
  rule above. Stored once per run, it would be repeated in every run on the
  dataset, and the copies could disagree. So each dataset table has a key:
  the columns that identify a row, which always include `dataset_id` and
  `datum_index`, such as `(dataset_id, datum_index, factor)`. Queries see
  the first rows written for each key, whichever run wrote them, so a
  dataset table has no `run_uid`: join it on `dataset_id` and
  `datum_index`. Dataset tables are never a run's payload and never in
  write receipts.

### Runs

- **A `run_uid` identifies the inputs, not the execution.** It is a hash of
  the capability, its config, its datasets, models and metrics, and the
  library versions; see [Key concepts](../development/key_concepts.md). Running
  the same capability on the same inputs again gives the same `run_uid`.
- **A run has exactly one payload table.** All records from `extract()` belong
  to one table; records for two tables are an error.
- **Every stored run has `runs` rows.** There is one per dataset, model and
  metric, so a capability must take at least one dataset or model. A run whose
  `extract()` returns no records has no payload and no `runs` rows, and its
  per-example tables are skipped with a warning.
- **Datasets and models are known by `id` and `index2label` only.**
  CheckMAITE identifies a dataset or model by its metadata `id` (the
  `entity_id` of its `runs` rows) and uses its `index2label` for class names
  (the `class_labels` table). It records no other dataset or model metadata
  key: other keys are accepted and dropped when the run is built, and appear
  in no table. The `run_uid` hashes only the IDs, so a stored key would be
  stale for a cached run with the same IDs. If a dataset or model changes in
  a way that matters to a result, it is a different dataset or model and
  needs a new `id`. If what matters is how a run uses them, such as a
  threshold or a subset, put it in the capability config. Both change the
  `run_uid`.
- **`runs.capability_table` names the payload table.** Run URIs and write
  receipts find a run's payload through it, so they never point at a
  per-example table, and they find a run only if its `runs` rows exist.
- **`runs`, `run_versions` and `class_labels` are reserved.** No other record
  class may use these names, in any letter case.

### Table names

- **A table has one record class.** Within a process, a second record class
  that uses a table name another class already uses, in any letter case, is
  rejected with a `TypeError` when it is defined. Redefining the same class,
  as a module reload does, replaces it.
- **Tables of capabilities outside CheckMAITE start with their package or
  plugin name.** CheckMAITE's own tables, such as `maite_evaluation`, are
  unprefixed. A plugin or a capability of your own should start the
  `table_name` of each of its record classes with its package or plugin
  name, such as `myplugin_robustness`, so that its tables cannot collide with
  CheckMAITE's tables, or with another plugin's, in a shared data lake. Two
  producers that use one table name with compatible columns would mix their
  rows silently: the one-record-class rule only catches that within one
  process, and a later CheckMAITE release may add a table with an unprefixed
  name. The store's reserved names, `runs`, `run_versions` and
  `class_labels`, are rejected for every record class.

### Payload rows

- **`extract()` is where a capability turns its outputs into flat rows.**
  Every column of a row holds one scalar: text, a number, a boolean, bytes or
  a timestamp. Anything that is not a scalar, such as a list, an array, a
  per-class breakdown or a nested dictionary, must be flattened by the
  capability into several rows, one per value; whatever `extract()` does not
  flatten is not stored.

### Writes

- **Writes only add rows.** Nothing is updated or deleted, and the store has
  no way yet to delete or correct rows
  ([#843](https://gitlab.jatic.net/jatic/orchestration-interoperability/checkmaite/-/work_items/843)).
  A bad run is filtered out in queries by its `run_uid`, but the first rows
  written for a key of a dataset table stay for good: rows written under a
  dataset `id` whose contents later changed cannot be corrected.
- **Queries see only the first rows written for each key.** A payload or
  per-example table is keyed by `run_uid`, so writing a run again adds no
  rows that queries see. `runs` rows are keyed by
  `(run_uid, capability_table, entity_type, entity_id)`, plus `run_event_id`
  when a job sets it, so each job that produces a run is recorded.
  `run_versions` rows are keyed by `run_uid`, since a run's versions are
  written together, and `class_labels` rows by
  `(run_uid, source, entity_id, class_index)`. A backend may enforce this
  when writing, as the Parquet backend does by dropping rows whose key is
  already stored, or when reading, for example by
  appending every write and reading through a view that keeps the earliest
  rows per key, with compaction removing the duplicates. The Parquet backend
  allows one writer at a time: two processes writing the same keys at once
  can both store them.
- **A dataset table is keyed by the columns that identify a row**, such as
  `(dataset_id, datum_index, factor)`; see
  [Dataset tables store each fact once](#datasets). Key fields cannot be
  null, since a null key could not be matched to a stored one. Queries see
  the rows of the first write that has a key, and within one write those of
  the first run that has it, however the run splits them into batches. They
  are written only as part of writing a stored run.
- **Within one write call, payload rows are not deduplicated.** Passing the
  same run twice in one `write()` stores its payload rows twice; its
  per-example rows are written once.
- **A write is not atomic across tables.** Each table is written on its own:
  the payload tables of all the runs, then the `runs`, `run_versions` and
  `class_labels` tables, then the per-example and dataset tables. A run's
  payload table is written before its `runs` rows, so **a run's `runs` rows
  mean its payload is complete**. Its per-example and dataset-table rows may
  still appear later. If a write is interrupted, writing the same runs again
  completes it. Writing with `per_example=False` and later without it fills
  the per-example tables in. A backend must write the tables in the order
  the store passes them, so that this order holds.
- **Both writes of a run must hold the same results.** Because the first write
  wins, a stochastic capability run again with the same inputs would add
  per-example rows from the second execution beside the payload rows of the
  first.
- **Column types are fixed.** Column types are logical types, such as
  string, int64, float64, bool or timestamp (UTC), not storage types. A table
  may gain optional columns, but a write whose column type differs from the
  stored one is rejected.

### Per-example rows

- **A run writes only its own rows.** Every per-example row a run returns
  from `extract_per_example()` must carry that run's `run_uid`, and every
  dataset table row must name one of the run's datasets in `dataset_id`.
- **Rows are checked for type and nullability only.** Per-example tables are
  built as columns, without Pydantic validation, so their record classes
  cannot declare constraints, validators or `Enum` fields. A fixed set of
  values is a `Literal` of strings.
- **Only join `datum_id`s of the same scheme.** Content IDs match across
  datasets. Metadata IDs are only as unique as the dataset makes them, and are
  often local to it; a metadata `id` of `7` and one of `"7"` are the same ID.
  Index IDs match only between runs on the same dataset in the same order.
- **A datum can appear more than once.** A dataset can hold the same datum
  twice, so joins on `datum_id` can match many rows to many.
- **Repeated text is text.** IDs and fixed sets of values are plain strings,
  in record batches and in storage, which Parquet compresses itself. A
  `Literal` can gain a value in a later release without changing the column
  type; record batches still reject values the `Literal` does not allow.

## Files

The Parquet backend keeps each table in its own folder, with one Parquet file
per table per write call, named `{timestamp_ms}_{uuid}.parquet`:

```text
analytics_store/
  maite_evaluation/
  maite_evaluation_ic_per_datum/
  runs/
  run_versions/
  class_labels/
```

The files are plain Parquet with flat columns and no manifest, so DuckDB,
Spark, pandas or pyarrow can read them directly.
