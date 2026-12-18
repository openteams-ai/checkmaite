# Per-example results

A dataset-level number such as accuracy or mAP says how well a model does on
average. It does not say *which* images it fails on, whether those failures
share a condition (night, rain, a camera, a region), or whether they are images
that were out of distribution or low quality to begin with. Per-example results
answer those questions: CheckMAITE records a result for every image, and for
object detection every box, in the analytics store, next to the dataset-level
results.

Per-example results are **error-analysis primitives that CheckMAITE computes
itself**, such as whether an image was classified correctly or whether a
detection matched a ground-truth box. They are not a breakdown of your
metrics; see [What they are, and are not](#what-they-are-and-are-not).

This page explains what is stored, how it is computed, how datums are
identified, and what it costs. For the SQL to use it, see
[Save & query results](../get-started/saving_querying_results.md#per-example-results).

## What they are, and are not

Every task has many metrics, and most of them cannot be split into one
independent contribution per image:

- **A mean of a per-image value**, such as accuracy. *Splits by image: yes.*
  Each image contributes exactly its own value.
- **A function of summed counts**, such as precision, recall or F1 at a
  threshold. *Splits by image: partly.* Each image contributes counts, but the
  metric is a ratio of the summed counts, not a sum of per-image values.
- **A ranking across images**, such as AP, mAP or AUROC. *Splits by image:
  no.* One detection's effect depends on every other image's scores.
- **A binning or distribution over the dataset**, such as calibration error.
  *Splits by image: no.* The bins are filled by the whole dataset.
- **Your own metric**. *Splits by image: unknown.* CheckMAITE cannot see
  inside it.

So CheckMAITE does not try to explain the value of your metric image by image.
Instead it records the same primitives for every run of a task: for image
classification, the predicted label and whether it is correct; for object
detection, how every detection and ground-truth box was matched, using one
fixed matching rule. From these you can compute, in SQL and for any subset of
images:

- accuracy;
- precision, recall and F1 at any score threshold;
- confusion matrices and the kinds of detection error;
- AP at the stored IoU threshold. This can differ from pycocotools on datasets
  with crowd regions, and where a detection overlaps two ground-truth boxes
  equally (see [Object detection](#object-detection)).

You cannot recompute from them your own metric, or metrics that need other
matching, such as COCO mAP averaged over IoU thresholds from 0.5 to 0.95.

They are most useful for:

- finding the images and boxes a model gets wrong, and the kind of error;
- breaking results down by condition;
- relating failures to other per-image results, such as out-of-distribution
  scores, on `datum_id`;
- comparing models image by image.

## What is stored

Per-example results are ordinary analytics-store tables in long format, with
only scalar columns, so plain SQL can filter, group and join them. A datum is
one input, such as an image. A row is one datum, or one item within a datum,
such as a predicted or ground-truth box: a box is an annotation of an image,
not a datum itself. Every row belongs to exactly one datum. It carries the
`run_uid` of the run it belongs to and the `datum_id` of that datum, so that:

- CheckMAITE's own dataset-level results are a `GROUP BY` over the
  per-example rows of a run (accuracy is `AVG(correct)`), and the same
  `GROUP BY` over a condition gives the result per condition;
- tables of different runs and capabilities can be joined on `datum_id`
  (but see [Identifying datums](#identifying-datums) for when such a join
  matches many rows to many).

Within a run, join tables on `run_uid` and `datum_index`, which identify one
datum of the run. A row of `maite_evaluation_od_per_box` is identified by
`run_uid`, `datum_index`, `kind` and `box_index`: a detection and a
ground-truth box can have the same `box_index`. `datum_factors` is the
exception: it is kept once per dataset, not per run, and has no `run_uid`
or `augmentation_id`, so join it on `dataset_id` and `datum_index` (see
[Conditions](#conditions)).

| Table | One row per | Written by |
| --- | --- | --- |
| `maite_evaluation_datums` | datum | MAITE Evaluation (every task) |
| `maite_evaluation_ic_per_datum` | image | MAITE Evaluation (IC) |
| `maite_evaluation_od_per_datum` | image | MAITE Evaluation (OD) |
| `maite_evaluation_od_per_box` | box | MAITE Evaluation (OD) |
| `datum_factors` | image and metadata field | every per-example capability |
| `dataeval_shift_per_datum` | evaluation image | DataEval Shift |
| `dataeval_cleaning_per_datum` | image | DataEval Cleaning |
| `dataeval_cleaning_outliers` | outlying statistic | DataEval Cleaning |
| `dataeval_cleaning_duplicates` | duplicate member | DataEval Cleaning |

MAITE Evaluation writes `maite_evaluation_datums` and `datum_factors` for
every task, including multi-object tracking and tasks added by plugins.
`maite_evaluation_datums` lists every datum of a run, with its `datum_id`,
`dataset_id` and `model_id` and no other columns, so it is the table to
join the others to: it has a row for a datum that has no metadata fields
(and so no `datum_factors` rows), and for every datum of a task that has no
tables of its own. Its other tables hold results specific to a task, so only
image classification and object detection have them; a run of another task
records only its datums and their conditions.

Every per-example table has these columns:

- `run_uid`: the run, as in every payload table. Join the `runs` table for
  its model, dataset and metric IDs.
- `datum_index`: the datum's position in the dataset the run used.
- `datum_id`: the source datum; see [Identifying datums](#identifying-datums).
- `datum_id_scheme`: how `datum_id` was obtained: `content`, `metadata` or
  `index`.
- `augmentation_id`: the augmentation applied to the datum, or null for the
  original datum.

Column types are logical types: string, int64, float64, bool and timestamp
(UTC). Columns with a fixed set of values, `datum_id_scheme`, `kind` and
`outcome`, hold exactly the values this page lists. They, and IDs and names
that repeat on many rows (`run_uid`, `datum_id`, `dataset_id`, `model_id`,
`reference_dataset_id` and `metric_name`), are plain strings in record
batches and in storage, which Parquet compresses itself. So a fixed set of
values can gain a value in a later release without changing the column type.
`store.query_sql` returns them as strings, which compare, sort and join with
the string columns of other tables, and so do other Parquet readers such as
DuckDB. Floating-point numbers are 64-bit, the precision CheckMAITE matches
boxes with.

The dataset-level tables, such as `maite_evaluation`, are unchanged, and run
URIs and job results still point at them.

## Evaluation results

The metrics you pass to MAITE Evaluation are opaque to CheckMAITE, and most of
them, such as mAP, are only defined over a whole dataset. Per-example results
therefore do not come from your metrics, and the numbers you compute from them
need not equal your metrics' values. CheckMAITE computes its own from the
predictions, targets and datum metadata your metrics receive. It runs in the
same evaluation pass, so it needs no extra inference: it reuses the prediction
cache and sees the same postprocessed predictions (after the configured
confidence threshold, non-maximum suppression and detection limit).

### Image classification

`maite_evaluation_ic_per_datum` has the true label (the largest target value),
the predicted label (the largest model output), and whether they agree
(`correct`). `predicted_score` and `true_label_score` are the model's outputs
for those two classes, and `margin` the difference between its highest and
second-highest output. These are **raw model outputs**: they are probabilities
only if your model returns probabilities, and may be logits, so compare them
within one model rather than across models.

A prediction must have one score per class (a shape of `(n_classes,)`, or one
with extra axes of length 1, such as `(1, n_classes)`), with the same number
of classes for every image. A score of NaN or `+inf` is
[malformed](#if-per-example-collection-fails); `-inf`, as from masked logits,
is allowed. A prediction whose scores are all `-inf` ranks no class, so it is
malformed. A target is either a class index, a whole number from 0 to
`n_classes - 1`, or one value per class with a single largest value, such as
a one-hot or label-smoothed vector. With one class, a vector of one value,
such as `[1.0]`, is a one-hot vector for class 0; only a scalar is read as a
class index. A fractional label (such as 1.9), a label out of range, and a
vector with no single largest value (such as all zeros, which names no class)
are malformed: CheckMAITE does not guess a class for them. NumPy masked
arrays are malformed too, for predictions and targets of both tasks, because
CheckMAITE would ignore their masks.

### Object detection

Each image's detections are matched to its ground-truth boxes, highest score
first. A detection matches the unmatched ground-truth box of the same class
with which it has the highest IoU, if that IoU is at least
`per_example_iou_threshold` (default 0.5). This is the matching COCO-style mAP
uses, with two differences; see below. `maite_evaluation_od_per_box` has a
row for every detection and every ground-truth box, with its box, class,
score, IoU and `outcome`:

- `tp`: a detection matched to a ground-truth box, or a ground-truth box
  that was matched.
- `fp_duplicate`: a detection on a same-class object that a higher-scored
  detection already matched.
- `fp_class`: a detection on an object of another class (IoU at least the
  threshold).
- `fp_localization`: a detection near a same-class object, with IoU of at
  least 0.1 but below the threshold.
- `fp_background`: any other detection.
- `fn`: a ground-truth box that no detection matched.

`outcome_box_index` is the `box_index` of the other box that decided the
row's `outcome`, and `iou` is their IoU:

- for `tp`, the matched box: the ground-truth box on a detection row, and the
  detection on a ground-truth row;
- for `fp_duplicate`, `fp_class` and `fp_localization`, the ground-truth box
  that decided it, which the detection did not match;
- null for `fp_background` and `fn`.

So joining a detection to the ground-truth row named by its
`outcome_box_index` gives the box it matched only when its outcome is `tp`.
For the other false positives it gives the box that decided the error, such
as the box of another class for `fp_class`.

Because matching goes in score order, a detection's outcome does not depend on
which lower-scored detections exist. So the table answers questions at a
score threshold `t` without re-running anything: keep the detections with
`score >= t`; a ground-truth box is detected at `t` exactly when its `score`
(that of the detection it matched) is at least `t`. By default every
detection is stored, whatever its score, including negative scores such as
logits, so this holds at any threshold. `min_score`, recorded on every row,
is the run's `per_example_min_score`, which is null unless you set it. If it
is set, detections scored below it are not stored, so this holds only at
thresholds of at least `min_score`: counts at a lower threshold are
incomplete. The table also only holds the detections that reached the
metrics: if the config's confidence threshold, non-maximum suppression or
detection limit, or the model itself, removed predictions, no threshold
brings them back.

Boxes must be `(n_boxes, 4)` with finite coordinates, with one label (a
whole, non-negative number below 2^63) and one finite score, or one finite
score per class, per box. Every class score must be finite, not only the
largest, so a `-inf` class score is not allowed here. Anything else, such as
a NaN score, is [malformed](#if-per-example-collection-fails).

The matching differs from pycocotools in three ways. When a detection overlaps
two unmatched ground-truth boxes of its class with exactly the same IoU,
CheckMAITE matches it to the one that comes first in the image's ground truth
(the lower `box_index`), and pycocotools to the later one. The other
ground-truth box is then left for lower-scored detections, so the number of
true positives can differ.

Crowd regions are not handled either. MAITE object-detection targets carry no
`iscrowd` flag, so a COCO crowd annotation is an ordinary ground-truth box: it
counts as `fn` when no detection matches it, and a detection on a crowd that
matches nothing else is a false positive. pycocotools mAP ignores both, so
precision and recall computed from these tables can differ from it on
datasets with crowd annotations, such as COCO.

pycocotools also keeps at most 100 detections per image by default
(`maxDets`), the highest-scored ones. CheckMAITE keeps every detection that
reaches it, so on images with more detections its counts can differ.

`maite_evaluation_od_per_datum` counts each image's true positives, false
positives and false negatives at one score threshold,
`per_example_score_threshold` (default 0.5), recorded on every row with the IoU
threshold. If `per_example_min_score` is set, it must be at least that (see
[Cost and turning it off](#cost-and-turning-it-off)), because detections below
`per_example_min_score` are left out before counting; the config rejects a
lower value.

### Conditions

`datum_factors` holds the scalar fields of every datum's MAITE metadata, such
as weather, time of day or sensor, other than `id`. There is one row per datum
and field. Text, numbers, booleans, and dates and times are kept. A nested
dictionary is flattened into dotted names, at any depth:
`{"camera": {"make": "X"}}` gives the factor `camera.make`. If two fields
flatten to the same name, the less nested one wins, so a top-level key
`"camera.make"` wins over `{"camera": {"make": ...}}`. Other values, such
as lists and arrays, are skipped, and CheckMAITE warns once per run with the
names of the skipped fields. `value_str` has every value as text, and
`value_num` the numeric ones, so that you can group by either.

Dates and times are Python `datetime` and `date` values, pandas `Timestamp`
values and NumPy `datetime64` scalars. `value_num` is null for all of them,
and `value_str` has them as ISO 8601 text. `value_time` is a UTC timestamp,
set only for a time that is an instant:

- A time with a time zone has `value_time` set to the same instant in UTC,
  and its `value_str` is that UTC time, such as
  `"2026-03-01T11:00:00+00:00"`. One instant has the same text whatever
  offset it was given with, so you can group by `value_str` too.
- A time without a time zone, such as a camera's local time, has no
  `value_time`: CheckMAITE does not guess its zone. Its `value_str` is the
  time as given, such as `"2026-03-01T12:00:00"`. NumPy `datetime64` values
  never have a time zone; pandas `Timestamp` values may or may not.
- A date without a time, such as `date(2026, 3, 1)`, has no `value_time`
  either, since it is not an instant. Its `value_str` is `"2026-03-01"`.
- `NaT` is a missing value, like `None`, and has no row.

To filter on `value_time` in the store's SQL, cast it to a plain `TIMESTAMP`,
which keeps its UTC time, and compare it with a `TIMESTAMP` literal in UTC.
`EXTRACT` takes a part of the UTC time, for example to count the datums
captured after 1 March 2026 by hour of the day:

```sql
SELECT EXTRACT(hour FROM value_time) AS utc_hour, COUNT(*) AS datums
FROM datum_factors
WHERE factor = 'captured_at'
  AND CAST(value_time AS TIMESTAMP) >= TIMESTAMP '2026-03-01 00:00:00'
GROUP BY utc_hour
ORDER BY utc_hour
```

The metadata of a datum does not depend on the run: a dataset's `id`
identifies its contents, so any change to its datums or their metadata, which
datums it holds or their order needs a new `id` (see
[the store's rules](../reference/analytics_store_tables.md#datasets)). So
`datum_factors` is a dataset table, with the key `(dataset_id, datum_index,
factor)`: each dataset, datum and factor has one row, and queries see the
first one written, whichever per-example run wrote it. It has no `run_uid`:
join it to a per-example table on `dataset_id` and `datum_index` to break any
result of any run on the dataset down by condition.

### If per-example collection fails

Per-example results are diagnostics, so they never fail or change your
evaluation. If CheckMAITE cannot use a datum's prediction or target (it is
malformed, as described above for each task), or collecting them or
identifying the datums (such as reading their metadata) raises an error, it
stops collecting per-example results for the rest of the run and keeps none
of them. The run still finishes, with your metrics' results as they would be
without per-example results, and CheckMAITE warns with the reason and, where
there is one, the datum's index, for example:

```text
UserWarning: Per-example results were not recorded for this MAITE Evaluation
run, which is otherwise unaffected: datum 5: the target label 1.9 is not a
whole number.
```

The run's `outputs.per_example` is then `None`, and storing it writes no
per-example rows. CheckMAITE does not invent a result for a malformed datum,
such as class 0 for an all-zero target, or skip it, which would give tables
that silently miss some datums.

## Dataset results

DataEval Shift and DataEval Cleaning keep per-image results they already
compute, which used to be summarised away:

- `dataeval_shift_per_datum`: for every image of the evaluation (second)
  dataset, the out-of-distribution flag `is_ood` and score `instance_score`
  of the k-nearest-neighbours detector. `dataset_id` is the evaluation dataset
  and `reference_dataset_id` the one it is compared against. Joined with
  evaluation results on `datum_id`, it shows whether a model fails on the
  images that are out of distribution.
- `dataeval_cleaning_per_datum`: every image's size and visual statistics
  (brightness, contrast, darkness, sharpness, missing and zero pixels), its
  label count, whether any statistic is an outlier, and whether it is in an
  exact or near duplicate group.
- `dataeval_cleaning_outliers`: one row per outlying statistic, with its value,
  for images and, in object detection, for boxes (`box_index` set).
- `dataeval_cleaning_duplicates`: one row per member of a duplicate group, with
  the group's `kind` (`exact` or `near`) and `group_id`.

Their aggregates, such as `ood_ratio` and `image_outlier_count`, are still in
`dataeval_shift` and `dataeval_cleaning`. Both capabilities take the same
`per_example` setting as MAITE Evaluation.

Both also fill `datum_factors`, as MAITE Evaluation does, for the dataset
whose images are in their per-example tables: Cleaning for its dataset, Shift
for its evaluation (second) dataset. Factors are kept once per dataset, from
whichever of these runs is written first (see [Conditions](#conditions)), so
any of them breaks down by condition, whichever capability wrote the factors.
`datum_factors` has no `run_uid`; join on `dataset_id` and `datum_index`:

```sql
-- Share of out-of-distribution images by weather
SELECT f.value_str AS weather, AVG(CAST(s.is_ood AS DOUBLE)) AS ood_share,
       COUNT(*) AS images
FROM dataeval_shift_per_datum s
JOIN datum_factors f
  ON f.dataset_id = s.dataset_id AND f.datum_index = s.datum_index
WHERE f.factor = 'weather'
GROUP BY f.value_str

-- Outlying and duplicate images by camera
SELECT f.value_str AS camera, SUM(CAST(c.is_outlier AS INTEGER)) AS outliers,
       SUM(CAST(c.is_near_duplicate AS INTEGER)) AS near_duplicates
FROM dataeval_cleaning_per_datum c
JOIN datum_factors f
  ON f.dataset_id = c.dataset_id AND f.datum_index = c.datum_index
WHERE f.factor = 'camera.make'
GROUP BY f.value_str
```

Identifying the datums and reading their factors costs no extra pass over
the dataset: CheckMAITE uses the dataset's `get_metadata` when it has one
(DataMAITE datasets do), which reads no image; Cleaning reuses the metadata
DataEval already read; and Shift records each datum's metadata while it
computes the datum's embedding.
DataEval can compute statistics in worker processes; datum IDs are always
taken in the calling process, so they match the results' order either way.

## Identifying datums

A `datum_id` names the source datum. It is one of:

- **`metadata`**: the MAITE datum metadata `id`. It is free, but only as unique
  and as stable as the dataset makes it.
- **`index`**: the datum's position, when there is no metadata `id`. Only
  join it within one dataset.
- **`content`**: planned. A content ID of the image bytes is the same for the
  same image in any dataset or copy, so it is the safest ID to join on across
  datasets. CheckMAITE does not use content IDs yet, because computing one
  reads the whole image. Once DataMAITE stores them with its datasets, so that
  looking one up is cheap, CheckMAITE will use them automatically, in
  preference to the other two. A content ID will identify the image content,
  not one occurrence of it: a dataset that holds the same image twice (a
  duplicate, an oversampled image or a repeated video frame) gives both the
  same ID.

`datum_id_scheme` records which was used. Only join `datum_id` values with the
same scheme. Because a dataset can hold the same datum more than once, a join
of two runs on `datum_id` can match many rows to many: an image held twice in
each run gives four joined rows, not two. To join tables of one run, use
`run_uid` and `datum_index` instead.

In a subset of a dataset, such as a DataEval `View`, a datum keeps its
metadata ID, because the ID comes with the datum's metadata. Index IDs are
positions in the subset, so they don't match the full dataset.
A subset or a reordering of a dataset is a different dataset, so give it its
own `id`. A `View` keeps its parent's `id` while its indices start again at 0,
so under that `id` a `datum_index` would name two datums, and `datum_factors`
rows would join the wrong one. CheckMAITE raises when it writes a run whose
datums have other metadata IDs than the ones stored for the same `id` and
indices. It cannot tell from index IDs.
An augmented datum keeps the ID of its source image and records the
augmentation in `augmentation_id`, so augmented and original rows join on
`datum_id`.

## Cost and turning it off

Per-example results are on by default. They add no inference. On a CPU,
CheckMAITE needs about 0.5 ms per image with 100 detections to match boxes,
much less than the inference itself. They are written as columns, not one
object per row. When a run reuses cached predictions, the datum metadata is
read again from the dataset, because the cache need not keep it exactly. Its
`get_metadata(index)` method is used if it has one, otherwise each datum is
read.

Per-example rows are written only for a run that also gets rows in the `runs`
table, which it does when it has dataset-level results. Every MAITE Evaluation
run has them: each metric has at least one row in `maite_evaluation`. A metric
that returns no number, such as only a confusion matrix, gets one row with
`output_key = '<no numeric result>'` and a null `output_value`, and a value
that is undefined for the evaluation, such as NaN, gets a row under its own
key with a null `output_value`. So such runs keep their per-example rows.
Filter on `output_value IS NOT NULL` when you count rows or sort by
`output_value`.

A run is written whole. Queries see only the first write of a `run_uid` in
every table that already holds that run, as for every analytics table
(`datum_factors` instead keeps the first rows of each dataset, datum and
factor), so a run cannot be written in parts: a second write of more rows of
the same run is hidden. The Parquet backend skips such rows when writing. To
check, it reads only the `run_uid` column of the table's existing files, not
the other columns, but it still reads that column from every file, so the
check takes longer as the table grows: about 0.07 s with ten COCO-val-sized
runs (5.4 million per-box rows) already stored, on a local disk.

The per-box table is the large one: one row per detection and ground-truth
box. For a COCO-val-sized run (5,000 images, up to 100 detections each) it
holds about 540,000 rows and takes about 14 MB of Parquet. Its columns are
also kept in CheckMAITE's caches, at about 80 bytes per box (about 45 MB for
that run). Writing a run needs far more memory than its Parquet files or its
cached columns: the whole run's tables are built in memory at once, as frames
of about 115 bytes per box row on top of the cached columns. For 5 million
per-box rows the frames take about 0.55 GiB, plus about 0.4 GiB of cached
columns. These are the sizes of the stored frames, not the peak memory of a
write. While a run is written, values are converted to strings and encoded
as Parquet, and the peak can be several times the frame size. To make it
smaller:

- set `per_example_min_score` (object detection), at most
  `per_example_score_threshold`, to leave out detections scored below it. It
  is unset by default, which keeps every detection. Outcomes of the detections
  kept, and results at score thresholds at or above it, do not change;
- write a run without them: `store.write(runs, per_example=False)`;
- or turn them off for a run: `MaiteEvaluationConfig(per_example=False)`.

The per-example settings are part of the run's config, so changing one gives a
new `run_uid`. With `per_example=False` they have no effect, so the object
detection config rejects any that is not at its default, rather than give
runs with the same results different `run_uid`s.
