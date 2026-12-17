# Metrics reference

CheckMAITE's metric factories each return a MAITE metric that is ready to pass
to `MaiteEvaluation`, or to name in a [batch container](container.md) run plan.
This page says what each factory measures, what `compute()` returns, and when
to choose it. Each factory has a container YAML example.

The factories live in one module per task:

<!-- markdownlint-disable MD013 -- table rows cannot be wrapped -->

| Task | Module | Factories |
| --- | --- | --- |
| Image classification (IC) | `checkmaite.metrics.image_classification` | [accuracy](#accuracy), [F1 score](#f1-score), [precision](#precision), [recall](#recall), [top-k accuracy](#top-k-accuracy) |
| Object detection (OD) | `checkmaite.metrics.object_detection` | [mAP@50](#map50), [mAP@50 per class](#map50-per-class), [COCO mAP](#coco-map), [configurable mAP](#configurable-map) |
| Multi-object tracking (MOT) | `checkmaite.metrics.multiobject_tracking` | [CLEAR-MOT](#clear-mot), [HOTA](#hota) |

<!-- markdownlint-enable MD013 -->

The older paths `checkmaite.core.<task>.metrics` re-export the same names, so
existing code and run plans keep working.

## Using a factory in a run plan

A factory is a callable, so a run plan names it under `metrics` with `class`,
and passes its parameters in `args`. A task then selects it by name:

```yaml
metrics:
  accuracy:
    class: checkmaite.metrics.image_classification.accuracy_multiclass_torch_metric_factory
    args:
      num_classes: 10

tasks:
  - name: baseline
    capability: builtin:image_classification.MaiteEvaluation
    dataset: evaluation
    model: candidate
    metrics: accuracy
```

A task can list several metrics (`metrics: [accuracy, f1]`); they are computed
in one pass over the model's predictions. Lists in `args`, such as IoU
thresholds, are written as YAML lists.

Every factory gives its metric an id built from its name and a hash of its
arguments, such as `torch_ic_accuracy_<hash>`. Cached results are keyed by that
id, so changing an argument computes the metric again instead of reusing an
earlier result.

The evaluation report highlights a metric's result when it returns a single
number. For a metric that returns several, such as COCO mAP or HOTA, every
number is still reported and stored, but none is highlighted unless the task's
`config.metric_keys` names one by metric id. The id is recorded in the task's
`run.json`.

## Image classification

Every IC factory takes `num_classes`, the number of classes the model predicts,
which must be at least 2. Predictions are one score vector of length
`num_classes` per image: probabilities or logits both work, because these
metrics only rank the scores. Targets are one-hot vectors. A batch with the
wrong shape, or with NaN or infinite values, raises `MetricInputDataError`.

Precision, recall and F1 are computed for each class and then combined by
`average`:

- `"macro"`: the plain mean over classes, so a rare class counts as much as a
  common one. Use it when every class matters equally, especially with
  imbalanced data.
- `"weighted"`: the mean weighted by each class's number of targets.
- `"micro"`: correct predictions over all images. For single-label data this
  is the same number as micro accuracy, whichever metric it is set on.

### Accuracy

`accuracy_multiclass_torch_metric_factory(num_classes, average="micro")`

The share of images whose highest-scoring class is the true class. Returns
`accuracy`.

**When to use it:** as the headline figure when classes are roughly balanced.
On imbalanced data, a model that always predicts the majority class gets high
micro accuracy; use `average: macro` (the mean recall over classes) or report
recall alongside it.

```yaml
metrics:
  accuracy:
    class: checkmaite.metrics.image_classification.accuracy_multiclass_torch_metric_factory
    args:
      num_classes: 10
      average: micro
```

### F1 score

`f1score_multiclass_torch_metric_factory(num_classes, average="macro")`

The harmonic mean of precision and recall, per class, then averaged. Returns
`f1_score`.

**When to use it:** when false positives and false negatives both matter and
you want one number that balances them.

```yaml
metrics:
  f1:
    class: checkmaite.metrics.image_classification.f1score_multiclass_torch_metric_factory
    args:
      num_classes: 10
      average: macro
```

### Precision

`precision_multiclass_torch_metric_factory(num_classes, average="macro")`

Of the images predicted as a class, the share that really belong to it.
Returns `precision`. A class that is never predicted has precision 0, as in
scikit-learn's `precision_score(average="macro", zero_division=0)`.

**When to use it:** when a false positive is costly, for example when a
prediction triggers an action that is expensive to take by mistake.

```yaml
metrics:
  precision:
    class: checkmaite.metrics.image_classification.precision_multiclass_torch_metric_factory
    args:
      num_classes: 10
      average: macro
```

### Recall

`recall_multiclass_torch_metric_factory(num_classes, average="macro")`

Of the images of a class, the share predicted as that class. Returns `recall`.
Macro recall is also called balanced accuracy, and equals
`accuracy_multiclass_torch_metric_factory(average="macro")`.

**When to use it:** when a miss is costly, for example when every instance of
a class must be found.

```yaml
metrics:
  recall:
    class: checkmaite.metrics.image_classification.recall_multiclass_torch_metric_factory
    args:
      num_classes: 10
      average: macro
```

### Top-k accuracy

`topk_accuracy_multiclass_torch_metric_factory(num_classes, k=5, average="micro")`

The share of images whose true class is among the model's `k` highest scores.
Returns `top_k_accuracy`. `k` must be from 1 to `num_classes - 1`; with `k: 1`
it equals ordinary accuracy. Every class needs a score, and a tie at the k-th
place is broken arbitrarily.

**When to use it:** when there are many similar classes, or when the model's
output is a shortlist that a person or a later stage chooses from.

```yaml
metrics:
  top5:
    class: checkmaite.metrics.image_classification.topk_accuracy_multiclass_torch_metric_factory
    args:
      num_classes: 100
      k: 5
```

### Complete image classification plan

```yaml
version: 1

datasets:
  evaluation:
    class: checkmaite.core.image_classification.dataset_loaders.load_yolo_classification_dataset
    args:
      root_dir: data/evaluation
      split: test

models:
  candidate:
    class: checkmaite.core.image_classification.models.OnnxICModel
    args:
      weights_path: models/candidate/model.onnx
      config_path: models/candidate/config.json

metrics:
  accuracy:
    class: checkmaite.metrics.image_classification.accuracy_multiclass_torch_metric_factory
    args:
      num_classes: 10
  precision:
    class: checkmaite.metrics.image_classification.precision_multiclass_torch_metric_factory
    args:
      num_classes: 10
  recall:
    class: checkmaite.metrics.image_classification.recall_multiclass_torch_metric_factory
    args:
      num_classes: 10
  top3:
    class: checkmaite.metrics.image_classification.topk_accuracy_multiclass_torch_metric_factory
    args:
      num_classes: 10
      k: 3

tasks:
  - name: classification
    capability: builtin:image_classification.MaiteEvaluation
    dataset: evaluation
    model: candidate
    metrics: [accuracy, precision, recall, top3]
```

## Object detection

The OD factories compute box mean average precision (mAP) and mean average
recall (mAR) with torchmetrics. Boxes are `xyxy` in pixels. A prediction
matches a ground-truth box of the same class when their intersection over
union (IoU) is at least the IoU threshold; AP is the area under the
precision-recall curve, averaged over classes.

All four use COCO's 101-point recall grid and at most 100 detections per image
by default. Earlier CheckMAITE versions used an 11-point grid for mAP@50, so
their numbers and metric ids differ.

### mAP@50

`map50_torch_metric_factory()`

Box mAP at IoU 0.5. Returns `map_50`. Takes no arguments.

**When to use it:** for a single, lenient figure when exact box placement
matters less than finding the objects. It is the PASCAL VOC-style headline
number.

```yaml
metrics:
  map50:
    class: checkmaite.metrics.object_detection.map50_torch_metric_factory
```

### mAP@50 per class

`multiclass_map50_torch_metric_factory()`

Box mAP at IoU 0.5 overall, returned as `map_50_classwise`, and for each class.
Takes no arguments.

**When to use it:** like mAP@50, when you also need to see which classes the
model handles poorly. The report shows the per-class values.

```yaml
metrics:
  map50_by_class:
    class: checkmaite.metrics.object_detection.multiclass_map50_torch_metric_factory
```

### COCO mAP

`coco_map_torch_metric_factory()`

Box mAP and mAR computed the way the COCO benchmark computes them, with COCO's
parameters: IoU thresholds 0.50, 0.55, ..., 0.95; a 101-point recall grid; and
at most 1, 10 and 100 detections per image. Results equal pycocotools' on the
same inputs. Takes no arguments.

`compute()` returns the 12 numbers of pycocotools' `COCOeval.summarize()`:

- `map` (mAP averaged over all IoU thresholds, the COCO headline figure),
  `map_50` and `map_75`;
- `map_small`, `map_medium` and `map_large`, by object area (small < 32²,
  medium < 96², large otherwise);
- `mar_1`, `mar_10` and `mar_100`, the recall given at most 1, 10 or 100
  detections per image;
- `mar_small`, `mar_medium` and `mar_large`.

It also returns these arrays: `iou_thresholds` and `ap_by_iou` (AP at each
threshold), `classes`, `ap_per_class` and `ar_per_class`, and
`recall_thresholds` with `pr_curve_iou50` and `pr_curve_iou75`, the
precision-recall curves at IoU 0.5 and 0.75. A value that is undefined for the
data, such as `map_small` when no ground-truth box is small, is `None`.

COCO treats some ground-truth boxes as crowd regions and measures object size by
segmentation area. The metric uses them only when each datum's metadata has
`iscrowd` and `area` (one value per ground-truth box). CheckMAITE's COCO loader
does not supply them yet, so COCO data loaded with it is scored without crowd
regions and with box areas, and can differ from published COCO figures.

**When to use it:** when you want the standard, comparable OD figure, to rank
models by how precisely they place boxes as well as whether they find objects,
or to compare against a COCO-style leaderboard.

```yaml
metrics:
  coco:
    class: checkmaite.metrics.object_detection.coco_map_torch_metric_factory
```

### Configurable mAP

`map_torch_metric_factory(iou_thresholds=(0.50, ..., 0.95), recall_points=101,
max_detection_thresholds=(1, 10, 100), pr_curve_iou_thresholds=None)`

The same computation and outputs as COCO mAP, with parameters you choose. The
defaults are COCO's. `map_50` and `map_75` are returned only when 0.5 and 0.75
are among the IoU thresholds, and `mar_<m>` is returned for each
max-detections value.

<!-- markdownlint-disable MD013 -- table rows cannot be wrapped -->

| Argument | Meaning |
| --- | --- |
| `iou_thresholds` | IoU thresholds, strictly increasing, each in (0, 1]. `map` averages over all of them. |
| `recall_points` | Number of evenly spaced recall points at which precision is interpolated, at least 2. VOC2007 used 11. |
| `max_detection_thresholds` | Exactly three strictly increasing limits on detections per image. AP uses the largest. |
| `pr_curve_iou_thresholds` | IoU thresholds to return a PR curve for, each one of `iou_thresholds`. By default, every threshold. |

<!-- markdownlint-enable MD013 -->

**When to use it:** when a project's requirements fix the evaluation
parameters, such as a single strict IoU threshold, more detections per image
for crowded scenes, or an 11-point grid to compare with older VOC results. Use
COCO mAP when you have no such requirement.

```yaml
metrics:
  map_strict:
    class: checkmaite.metrics.object_detection.map_torch_metric_factory
    args:
      iou_thresholds: [0.75]
      recall_points: 101
      max_detection_thresholds: [10, 100, 300]
```

### Complete object detection plan

```yaml
version: 1

datasets:
  evaluation:
    class: checkmaite.core.object_detection.dataset_loaders.load_coco_detection_dataset
    args:
      root: data/evaluation/images
      ann_file: data/evaluation/annotations.json

models:
  candidate:
    class: checkmaite.core.object_detection.models.OnnxODModel
    args:
      weights_path: models/candidate/model.onnx
      config_path: models/candidate/config.json

metrics:
  coco:
    class: checkmaite.metrics.object_detection.coco_map_torch_metric_factory
  map_voc:
    class: checkmaite.metrics.object_detection.map_torch_metric_factory
    args:
      iou_thresholds: [0.5]
      recall_points: 11

tasks:
  - name: detection
    capability: builtin:object_detection.MaiteEvaluation
    dataset: evaluation
    model: candidate
    metrics: [coco, map_voc]
```

## Multi-object tracking

The MOT metrics take one MAITE datum per video. Each prediction and target
holds, for every frame, `boxes` (`xyxy`) and integer `track_ids`. Predicted
`track_ids` of `-1` are left out. Matching is class-agnostic and nothing is
treated as a distractor or an ignored region, so the numbers are not the
MOTChallenge devkit's and differ from leaderboard figures on MOTChallenge data.
To score only some classes, filter both the dataset (`classes` in
`load_mot_dataset`) and the tracker's output.

See [Load a video dataset](../how-to/load_video_datasets.md) for how to load
MOT data and evaluate a tracker from Python.

### CLEAR-MOT

`clear_mot_metrics_factory(iou_threshold=0.5,
metric_names=("mota", "motp", "idf1", "num_switches"))`

The CLEAR-MOT and identity metrics, computed with
[py-motmetrics](https://github.com/cheind/py-motmetrics) over all videos:

- `mota`: multiple object tracking accuracy, 1 minus the rate of misses, false
  positives and identity switches. It can be negative.
- `motp`: the mean IoU *distance* (1 - IoU) of matched boxes, so lower is
  better.
- `idf1`: the F1 score of correctly identified detections, which measures how
  well each object keeps one identity.
- `num_switches`: the number of identity switches.

`metric_names` accepts any other py-motmetrics metric name, such as
`num_false_positives` or `mostly_tracked`. `iou_threshold` is the minimum IoU
for a match.

**When to use it:** to compare with older tracking results, which mostly report
MOTA and IDF1, or when you need counts such as identity switches. MOTA is
dominated by detection errors, so pair it with IDF1 or HOTA to judge
association.

```yaml
metrics:
  clear_mot:
    class: checkmaite.metrics.multiobject_tracking.clear_mot_metrics_factory
    args:
      iou_threshold: 0.5
      metric_names: [mota, motp, idf1, num_switches]
```

### HOTA

`hota_metrics_factory(iou_thresholds=(0.05, 0.10, ..., 0.95))`

Higher Order Tracking Accuracy, which evaluates detection and association
together, computed by a port of TrackEval's implementation; results match
TrackEval's. At each IoU threshold:

- DetA, detection accuracy, is TP / (TP + FN + FP).
- AssA, association accuracy, is how much of each matched pair's ground-truth
  and predicted tracks they share, averaged over matches.
- HOTA is sqrt(DetA × AssA).

`compute()` returns `hota`, `deta`, `assa`, `loca` (mean IoU of matched boxes),
`detre` and `detpr` (detection recall and precision), `assre` and `asspr`
(association recall and precision), each averaged over the IoU thresholds;
`hota_0` and `loca_0` at the lowest threshold; and the arrays `iou_thresholds`,
`hota_by_iou`, `deta_by_iou`, `assa_by_iou` and `loca_by_iou`.

**When to use it:** as the headline tracking figure. It weighs detection and
association evenly, where MOTA mostly measures detection and IDF1 mostly
association, and its components show which of the two a tracker gets wrong.
Keep the default thresholds to compare with published HOTA figures.

```yaml
metrics:
  hota:
    class: checkmaite.metrics.multiobject_tracking.hota_metrics_factory
```

To evaluate at a single threshold instead, for example IoU 0.5:

```yaml
metrics:
  hota_50:
    class: checkmaite.metrics.multiobject_tracking.hota_metrics_factory
    args:
      iou_thresholds: [0.5]
```

### Complete multi-object tracking plan

CheckMAITE has no built-in tracker class, so this plan loads one from a trusted
[plugin](container.md#plugins) file, `plugins/tracker.py`, that defines a
MAITE MOT model `Tracker`.

```yaml
version: 1

datasets:
  evaluation:
    class: checkmaite.core.multiobject_tracking.dataset_loaders.load_mot_dataset
    args:
      root: data/MOT17
      dataset_format: motchallenge
      classes: [1]

models:
  tracker:
    class: file:plugins/tracker.py:Tracker

metrics:
  clear_mot:
    class: checkmaite.metrics.multiobject_tracking.clear_mot_metrics_factory
  hota:
    class: checkmaite.metrics.multiobject_tracking.hota_metrics_factory

tasks:
  - name: tracking
    capability: builtin:multiobject_tracking.MaiteEvaluation
    dataset: evaluation
    model: tracker
    metrics: [clear_mot, hota]
```
