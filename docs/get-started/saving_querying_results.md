# Save & query results

Persist capability runs to an analytics store so you can compare results across
runs, datasets, and capabilities with SQL.

## 1. Create a store

```python
from checkmaite.core.analytics_store import AnalyticsStore, ParquetBackend

store = AnalyticsStore(ParquetBackend("./analytics_store"))
```

The Parquet backend writes plain Parquet files, one table per capability, under
the given directory.

## 2. Write runs

Pass the runs returned by `capability.run(...)` to `store.write(...)`:

```python
store.write([bias_run, feasibility_run])
store.list_tables()
```

Writing the same run again is a no-op, so re-executing a notebook doesn't
duplicate rows.

## 3. Query and join

`store.query_sql(...)` returns a Polars DataFrame:

```python
store.query_sql("SELECT dataset_id, ber_upper, ber_lower FROM dataeval_feasibility")
```

Join capability tables on shared columns such as `dataset_id`:

```python
store.query_sql(
    "SELECT b.dataset_id, b.balance_mean, f.ber_upper "
    "FROM dataeval_bias b "
    "JOIN dataeval_feasibility f USING (dataset_id)"
)
```

To filter by model, metric, or any other entity, join through the
auto-populated `runs` table:

```python
store.query_sql(
    "SELECT e.* FROM maite_evaluation e "
    "JOIN runs r ON e.run_uid = r.run_uid "
    "WHERE r.entity_type = 'model' AND r.entity_id = 'resnet50'"
)
```

## 4. Per-example results

Some capabilities also write a row for every image, and for object detection
every box, so you can find the examples a model fails on and break results
down by condition. MAITE Evaluation writes `maite_evaluation_ic_per_datum`
(image classification), `maite_evaluation_od_per_datum` and
`maite_evaluation_od_per_box` (object detection), `datum_factors`, the
scalar fields of each datum's metadata, and, for every task,
`maite_evaluation_datums`, one row per datum of the run. DataEval Shift
writes each image's out-of-distribution score to `dataeval_shift_per_datum`,
and DataEval Cleaning each image's statistics, outliers and duplicates to
`dataeval_cleaning_per_datum`, `dataeval_cleaning_outliers` and
`dataeval_cleaning_duplicates`. Within a run, rows of one datum share
`run_uid` and `datum_index`; `datum_id` names the source datum, so runs and
capabilities can be compared image by image. A datum's metadata is the same
in every run on its dataset, so `datum_factors` is kept once per dataset,
with the key `(dataset_id, datum_index, factor)`: queries see the first row
written for each, whichever run wrote it. It has no `run_uid`: join it on
`dataset_id` and `datum_index`. These are CheckMAITE's own results
(correctness, detection matches, out-of-distribution scores), not a breakdown
of the metrics you passed. See
[Per-example results](../explanations/per_example_results.md) for what they
can and cannot tell you, what each column means and how detections are
matched.

A store can hold many runs, of many models. Most of the queries below
describe one model, so they select one run by its `run_uid`. Here `run` is a
run returned by `capability.run(...)` and written to the store.

The confidently wrong images of a classification run:

```python
store.query_sql(
    "SELECT datum_id, true_label, predicted_label, predicted_score "
    "FROM maite_evaluation_ic_per_datum "
    f"WHERE run_uid = '{run.run_uid}' AND NOT correct "
    "ORDER BY predicted_score DESC LIMIT 20"
)
```

Accuracy by condition, here by every metadata field at once (filter on
`f.factor` for one):

```python
store.query_sql(
    "SELECT f.factor, f.value_str, "
    "  AVG(CAST(p.correct AS DOUBLE)) AS accuracy, COUNT(*) AS images "
    "FROM maite_evaluation_ic_per_datum p "
    "JOIN datum_factors f "
    "  ON f.dataset_id = p.dataset_id AND f.datum_index = p.datum_index "
    f"WHERE p.run_uid = '{run.run_uid}' "
    "GROUP BY f.factor, f.value_str "
    "ORDER BY f.factor, accuracy"
)
```

Kinds of detection error per class, at a score threshold of 0.5. This needs
a run whose `min_score` is null, the default, or at most 0.5:

```python
store.query_sql(
    "SELECT label, outcome, COUNT(*) AS detections "
    "FROM maite_evaluation_od_per_box "
    f"WHERE run_uid = '{run.run_uid}' "
    "  AND kind = 'prediction' AND score >= 0.5 "
    "GROUP BY label, outcome ORDER BY label, outcome"
)
```

Recall per class at a score threshold of 0.3, for every run. It comes from
the ground-truth rows: a ground-truth box is found at threshold `t` when its
matched detection's `score` is at least `t`. `min_score`, recorded on every
row, is null by default, when a run stores every detection; a run with a
`min_score` stores no detections below it. So the answer is complete only for
runs whose `min_score` is null or at most the threshold, and the query keeps
only those:

```python
store.query_sql(
    "SELECT run_uid, label, COUNT(*) AS objects, "
    "  AVG(CASE WHEN score >= 0.3 THEN 1.0 ELSE 0.0 END) AS recall "
    "FROM maite_evaluation_od_per_box "
    "WHERE kind = 'ground_truth' AND (min_score IS NULL OR min_score <= 0.3) "
    "GROUP BY run_uid, label ORDER BY run_uid, recall"
)
```

The images of a run with the most missed objects, with their conditions:

```python
store.query_sql(
    "SELECT p.datum_id, p.fn, p.n_gt, f.factor, f.value_str "
    "FROM maite_evaluation_od_per_datum p "
    "LEFT JOIN datum_factors f "
    "  ON f.dataset_id = p.dataset_id AND f.datum_index = p.datum_index "
    f"WHERE p.run_uid = '{run.run_uid}' AND p.fn > 0 "
    "ORDER BY p.fn DESC, p.datum_id"
)
```

The images that two models classify differently, from two runs on the same
dataset, `run_a` and `run_b`. Rows of the same image share `dataset_id` and
`datum_index`. Comparing `predicted_label` also finds the images that both
models get wrong, but in different ways:

```python
store.query_sql(
    "SELECT a.datum_index, a.datum_id, a.true_label, "
    "  a.predicted_label AS a_predicted, b.predicted_label AS b_predicted "
    "FROM maite_evaluation_ic_per_datum a "
    "JOIN maite_evaluation_ic_per_datum b "
    "  ON a.dataset_id = b.dataset_id AND a.datum_index = b.datum_index "
    f"WHERE a.run_uid = '{run_a.run_uid}' AND b.run_uid = '{run_b.run_uid}' "
    "  AND a.predicted_label <> b.predicted_label "
    "ORDER BY a.datum_index"
)
```

A table exists only once a run has written rows to it. If no datum of any
run had metadata other than its `id`, there is no `datum_factors` table, and
the queries above fail with "relation 'datum_factors' was not found". Check
that `"datum_factors" in store.list_tables()` first.

Missed objects on out-of-distribution images: per-box failures joined with
DataEval Shift's OOD scores on `datum_id`. Here `shift_run` is a DataEval
Shift run on the same images:

```python
store.query_sql(
    "SELECT s.is_ood, COUNT(*) AS missed, AVG(s.instance_score) AS ood_score "
    "FROM maite_evaluation_od_per_box b "
    "JOIN dataeval_shift_per_datum s "
    "  ON s.datum_id = b.datum_id AND s.datum_id_scheme = b.datum_id_scheme "
    f"WHERE b.run_uid = '{run.run_uid}' AND s.run_uid = '{shift_run.run_uid}' "
    "  AND b.outcome = 'fn' "
    "GROUP BY s.is_ood"
)
```

Accuracy on images DataEval Cleaning flags as outliers or duplicates. Here
`cleaning_run` is a DataEval Cleaning run on the same images:

```python
store.query_sql(
    "SELECT c.is_outlier, c.is_near_duplicate, COUNT(*) AS images, "
    "  AVG(CAST(p.correct AS DOUBLE)) AS accuracy "
    "FROM maite_evaluation_ic_per_datum p "
    "JOIN dataeval_cleaning_per_datum c "
    "  ON c.datum_id = p.datum_id AND c.datum_id_scheme = p.datum_id_scheme "
    f"WHERE p.run_uid = '{run.run_uid}' "
    f"  AND c.run_uid = '{cleaning_run.run_uid}' "
    "GROUP BY c.is_outlier, c.is_near_duplicate"
)
```

Only join `datum_id` values with the same `datum_id_scheme`: an ID from the
datum metadata and a position never name the same thing. A dataset can hold
the same image more than once, under the same metadata `id`, so such a join
can match many rows to many; to join
tables of one run, use `run_uid` and `datum_index`. Per-box tables can hold
millions of rows; pass `per_example=False` to `store.write` to store only
dataset-level results.

## Going further

- Table schemas, schema evolution, and adding store support to a capability:
  [Analytics store guide](../development/analytics_store_guide.ipynb).
- Writing from remote workers: [Analytics store in distributed
  execution](../development/job_submission/analytics_store.md) and [Job
  backend configuration](../development/job_submission/configure_job_backend.md).

## Related tutorials

- [Analytics Store](../tool-usage/analytics_store_tutorial.ipynb): writes five
  capabilities to one store and joins them.
- [Object Detection Workflow via API](checkmaite_api_od.ipynb) and [Image
  Classification Workflow via API](checkmaite_api_ic.ipynb): produce the runs
  you would save.
- DataEval [Bias](../tool-usage/dataeval_bias_tutorial.ipynb),
  [Feasibility](../tool-usage/dataeval_feasibility_tutorial.ipynb),
  [Linting](../tool-usage/dataeval_linting_tutorial.ipynb), and
  [Shift](../tool-usage/dataeval_shift_tutorial.ipynb): dataset runs with
  their own analytics tables.
- [NRTK](../tool-usage/nrtk_tutorial.ipynb) and
  [XAITK](../tool-usage/xaitk_tutorial.ipynb): model-evaluation runs with
  their own analytics tables.
