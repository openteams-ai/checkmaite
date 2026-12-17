# Load a video dataset

CheckMAITE reads video datasets through
[DataMAITE](https://gitlab.jatic.net/jatic/orchestration-interoperability/datamaite),
the same library it uses for image datasets. DataMAITE returns a MAITE
multi-object-tracking (MOT) dataset, which CheckMAITE accepts like any other
MAITE dataset. DataMAITE's video support, including
[PyAV](https://pyav.basswood-io.com/) for decoding MP4, is installed with
CheckMAITE.

## Load a flat folder of MP4 videos

Put the `.mp4` files directly in one folder. DataMAITE accepts H.264 and MPEG-2
video, which is what the JATIC interoperability standard `IR-3.3-S-1` requires,
and skips other codecs with a warning.

```python
from checkmaite.core.multiobject_tracking import load_mot_dataset

dataset = load_mot_dataset("path/to/videos", "flat_mp4")

stream, target, metadata = dataset[0]  # one datum per video
for frame in stream:
    frame.pixels  # uint8 array, shape (3, height, width)
```

`load_mot_dataset` calls DataMAITE's `load_mot` and always emits every frame of
every video. It also gives the dataset an id derived from its root, format and
options: CheckMAITE caches predictions and evaluations by dataset id, and
`load_mot` gives every dataset the same default id, so load through
`load_mot_dataset` or pass your own `dataset_id`.

## Run a model over the videos

The result is a MAITE MOT dataset, so it goes anywhere CheckMAITE takes a MOT
dataset. Today that is the cached prediction task, which runs a MAITE
multi-object-tracking model over every video:

```python
from modelmaite import ByteTrackMOTModel, TorchvisionODModel

from checkmaite.core.multiobject_tracking import cached_tasks

detector = TorchvisionODModel(model_name="fasterrcnn_resnet50_fpn")
tracker = ByteTrackMOTModel(detector=detector)

predictions, _ = cached_tasks.predict(model=tracker, dataset=dataset)
```

`tracker` can be any MAITE MOT model: it takes a batch of video streams and
returns one target per video, with one set of tracks per frame. This example
uses modelmaite's ByteTrack wrapper around a torchvision detector, which needs
`modelmaite[mot]`. CheckMAITE does not install that extra.

## Evaluate a tracker

`checkmaite.core.multiobject_tracking.MaiteEvaluation` scores a MOT model on an
annotated dataset, the same way the object-detection and image-classification
`MaiteEvaluation` capabilities do. CheckMAITE has two tracking metrics:

- `clear_mot_metrics_factory()`, computed with
  [py-motmetrics](https://github.com/cheind/py-motmetrics), reports MOTA, MOTP,
  IDF1 and the number of identity switches.
- `hota_metrics_factory()` reports HOTA and its parts; see [HOTA](#hota) below.

MOTP follows
the motmetrics convention: the mean IoU *distance* (1 - IoU) of matched boxes,
so lower is better. A score that is undefined for the evaluation is left out of
the results, such as MOTP when the tracker matched nothing; if MOTA is undefined
because the dataset has no ground-truth objects, the evaluation fails with an
error.

The metric matches boxes regardless of class, so keep only the classes you
want to score in both the dataset (`classes=`) and the tracker's output. MOT17
labels only pedestrians, while the torchvision detector above predicts every
COCO class, so this example keeps only its `person` boxes before tracking;
otherwise every other box counts as a false positive. Give the wrapped detector
its own `id`, because CheckMAITE caches results by model id.

```python
import numpy as np
from modelmaite import ByteTrackMOTModel
from modelmaite.object_detection import DetectionTarget

from checkmaite.core.multiobject_tracking import (
    MaiteEvaluation,
    MaiteEvaluationConfig,
    load_mot_dataset,
)
from checkmaite.core.multiobject_tracking.metrics import clear_mot_metrics_factory


class PersonDetector:
    """Keep only the detector's `person` boxes."""

    def __init__(self, detector):
        self.detector = detector
        labels = detector.metadata["index2label"]
        self.person = next(i for i, name in labels.items() if name == "person")
        self.metadata = {**detector.metadata, "id": f"{detector.metadata['id']}_person"}

    def __call__(self, batch):
        targets = []
        for prediction in self.detector(batch):
            keep = np.asarray(prediction.labels) == self.person
            targets.append(
                DetectionTarget(
                    boxes=np.asarray(prediction.boxes)[keep],
                    labels=np.asarray(prediction.labels)[keep],
                    scores=np.asarray(prediction.scores)[keep],
                )
            )
        return targets


person_tracker = ByteTrackMOTModel(detector=PersonDetector(detector))
dataset = load_mot_dataset("path/to/MOT17", "motchallenge", classes={1})

metric = clear_mot_metrics_factory()
# Highlight MOTA
config = MaiteEvaluationConfig(metric_keys={metric.metadata["id"]: "mota"})
run = MaiteEvaluation().run(
    models=[person_tracker], datasets=[dataset], metrics=[metric], config=config
)
run.outputs.metrics
```

The metric returns several numbers, so MAITE Evaluation highlights one only if
`metric_keys` names it.

### HOTA

HOTA (Higher Order Tracking Accuracy) is the headline metric of current tracking
benchmarks such as MOTChallenge, KITTI and DanceTrack. It combines how well
objects are detected and how well their identities are kept over time, which
MOTA and IDF1 each weight very unevenly:

- **DetA** (detection accuracy) is TP / (TP + FN + FP).
- **AssA** (association accuracy) is, averaged over true positives, how much of
  the ground-truth track and the predicted track that were matched cover the same
  frames. Identity switches and fragmented tracks lower it.
- **HOTA** is the geometric mean of the two, sqrt(DetA × AssA).

Each is computed at 19 IoU thresholds, 0.05 to 0.95, and averaged. HOTA is
computed by a port of [TrackEval](https://github.com/JonathonLuiten/TrackEval)'s
HOTA metric, the reference implementation by the metric's authors, and its
results match TrackEval's.

```python
from checkmaite.core.multiobject_tracking.metrics import hota_metrics_factory

metric = hota_metrics_factory()
config = MaiteEvaluationConfig(metric_keys={metric.metadata["id"]: "hota"})
run = MaiteEvaluation().run(
    models=[person_tracker], datasets=[dataset], metrics=[metric], config=config
)
```

Each value is between 0 and 1, and higher is better. The results are:

- `hota`, `deta` and `assa`: HOTA, DetA and AssA, averaged over the IoU
  thresholds.
- `loca`: the mean IoU of the matched boxes.
- `detre` and `detpr`: detection recall and precision.
- `assre` and `asspr`: association recall and precision.
- `hota_0` and `loca_0`: HOTA and LocA at the lowest IoU threshold,
  TrackEval's `HOTA(0)` and `LocA(0)`.
- `iou_thresholds`, and `hota_by_iou`, `deta_by_iou`, `assa_by_iou` and
  `loca_by_iou`: the IoU thresholds, and the value at each one.

The per-threshold values are kept in the run results but not shown in reports.
To use other thresholds, pass them: `hota_metrics_factory([0.5])` scores at IoU
0.5 only. Published HOTA figures use the default thresholds.

Two TrackEval conventions are kept so numbers stay comparable. At a threshold
where nothing matched, AssA is 0 and LocA is 1, and both values count in the
averages. A tracker that predicts nothing, or only false positives, scores 0.
If the dataset has no ground truth and the tracker predicts nothing, HOTA is
undefined and the evaluation fails with an error.

### What the tracking metrics don't do

Both metrics are generic, class-agnostic tracking evaluation, not the
MOTChallenge devkit protocol, so scores on MOTChallenge data differ from the
official leaderboard:

- **Classes:** boxes are matched regardless of class, and every ground-truth
  box counts. Keep only the classes you want to score, as above.
- **Distractors:** the devkit removes predictions that match distractor classes,
  such as static or reflected people, before scoring. Here they count as false
  positives, or as matches if they are in the ground truth you loaded.
- **Ignored regions:** predictions inside regions the annotators marked as
  ignored are not removed.

Devkit-faithful evaluation is tracked in
[checkmaite#742](https://gitlab.jatic.net/jatic/orchestration-interoperability/checkmaite/-/issues/742).
Predictions with track ID `-1`, which MAITE reserves for untracked detections,
are not scored by either metric.

## Supported formats

The evaluation scores every frame, and a frame without boxes counts as empty, so
detections on it are false positives. That is only correct when every frame is
labeled, so `load_mot_dataset` accepts `"motchallenge"` and `"flat_mp4"`, and
refuses a sequence whose exact frame count is unknown.

DataMAITE also reads `"tao"`, `"hmie"` and `"visdrone_video"`, but
`load_mot_dataset` refuses them for now. TAO and HMIE usually label only some
frames, which needs scoring on the labeled frames while tracking over every
frame. DataMAITE currently drops VisDrone ground-truth tracks whose id is 0.

For video classification datasets in the Hugging Face VideoFolder layout, use
`datamaite.load_vc`. See the DataMAITE documentation for each format's layout.
