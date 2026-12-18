"""One place that decides the ``datum_id`` of every per-example analytics row.

A ``datum_id`` names a source datum so that per-example tables of different
runs and capabilities can be joined. In order of preference it is:

1. ``"content"``: the dataset's content ID for the datum, from a
   ``datum_content_id(index)`` method. It identifies the image bytes, so it
   matches across datasets and copies. CheckMAITE capabilities do not use
   content IDs yet: computing one reads the whole image. They will use them
   automatically once DataMAITE stores them, so that looking one up is cheap;
   until then the ``use_content_id`` parameters below are internal machinery
   that no config reaches.
2. ``"metadata"``: the MAITE datum metadata ``id``.
3. ``"index"``: the datum's position in the dataset the capability ran on.

The scheme used is stored next to every ID (``datum_id_scheme``), because IDs
of different schemes must not be joined. The methods are looked up on the
dataset given, by name only, so any dataset can provide them. A wrapper
that does not forward them, such as a DataEval ``View``, gives its datums
their metadata ``id``, or else their position in the wrapper, which does not
match the full dataset's index.
An augmented datum keeps its source datum's ID; the augmentation is recorded
in its own ``augmentation_id`` column.

IDs are stored as text, so a metadata ``id`` of ``7`` and one of ``"7"`` are
the same ID. Metadata IDs are only as unique as the dataset makes them, and
are often local to it; index IDs match only between runs on the same dataset
in the same order.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias, cast

import maite.protocols.generic as gen
import numpy as np

from checkmaite.core._common.datum_factors import DatumFactorCollector
from checkmaite.core.analytics_store._schema import DatumIdScheme

logger = logging.getLogger(__name__)

# A MAITE dataset of any task. The type parameters are covariant, so every
# dataset is accepted; ``object`` (not ``Any``) because these helpers never
# use the dataset items.
AnyDataset: TypeAlias = gen.Dataset[object, object, object]


def _metadata_id(datum_metadata: Mapping[str, Any] | None) -> str | None:
    if not isinstance(datum_metadata, Mapping):
        return None
    value = datum_metadata.get("id")
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    return str(value)


def supports_content_ids(dataset: AnyDataset) -> bool:
    """Whether ``dataset`` has a ``datum_content_id`` method."""
    return len(dataset) > 0 and callable(getattr(dataset, "datum_content_id", None))


def resolve_datum_id(
    dataset: AnyDataset | None,
    index: int,
    datum_metadata: Mapping[str, Any] | None = None,
    *,
    use_content_id: bool = False,
) -> tuple[str, DatumIdScheme]:
    """Return the ``datum_id`` of one datum and the scheme it was obtained with.

    Parameters
    ----------
    dataset
        The dataset the capability ran on. May be ``None`` when only metadata
        is available, in which case content IDs cannot be used.
    index
        Position of the datum in ``dataset``.
    datum_metadata
        The datum's MAITE metadata, if the caller already has it. When it is
        ``None``, a ``get_metadata(index)`` method of the dataset, such as
        DataMAITE datasets have, is used; it reads no image data.
    use_content_id
        Use the dataset's ``datum_content_id(index)`` when it has one. This
        reads every image in full.
    """
    if use_content_id:
        content_id = getattr(dataset, "datum_content_id", None)
        if callable(content_id):
            return str(content_id(index)), "content"
    if datum_metadata is None:
        get_metadata = getattr(dataset, "get_metadata", None)
        if callable(get_metadata):
            datum_metadata = cast(Mapping[str, Any] | None, get_metadata(index))
    metadata_id = _metadata_id(datum_metadata)
    if metadata_id is not None:
        return metadata_id, "metadata"
    return str(index), "index"


def resolve_datum_ids(
    dataset: AnyDataset | None,
    datum_metadata: Sequence[Mapping[str, Any] | None] | None = None,
    *,
    metadata_ids: Sequence[str | None] | None = None,
    use_content_id: bool = False,
    count: int | None = None,
) -> tuple[list[str], list[DatumIdScheme]]:
    """Return the ``datum_id`` and scheme of every datum, by position.

    Parameters
    ----------
    dataset
        The dataset the capability ran on, or ``None`` when only metadata is
        available.
    datum_metadata
        Metadata of every datum, by position, if the caller already has it.
    metadata_ids
        Instead of ``datum_metadata``: the metadata ``id`` of every datum, by
        position, as text, or ``None`` for a datum whose ``id`` is not known
        (looked up as when its metadata is ``None``). It saves building a
        mapping per datum. Passing both is an error.
    use_content_id
        Use content IDs when the dataset has them; see :func:`resolve_datum_id`.
        A warning is logged when they were asked for and the dataset has none.
    count
        Number of datums; defaults to the length of ``datum_metadata`` or
        ``metadata_ids``, else of ``dataset``.
    """
    if datum_metadata is not None and metadata_ids is not None:
        raise ValueError("Pass resolve_datum_ids either datum_metadata or metadata_ids, not both.")
    if count is None:
        if datum_metadata is not None:
            count = len(datum_metadata)
        elif metadata_ids is not None:
            count = len(metadata_ids)
        elif dataset is not None:
            count = len(dataset)
        else:
            raise ValueError("resolve_datum_ids needs a dataset, datum metadata or a count.")
    if use_content_id and (dataset is None or not supports_content_ids(dataset)):
        logger.warning(
            "Content datum IDs were requested, but the dataset has no datum_content_id(); "
            "using the datum metadata 'id' or the index instead."
        )
        use_content_id = False
    ids: list[str] = []
    schemes: list[DatumIdScheme] = []
    for index in range(count):
        if metadata_ids is not None:
            # One short-lived mapping at a time, not one per datum kept for the whole run.
            metadata_id = metadata_ids[index]
            metadata = None if metadata_id is None else {"id": metadata_id}
        else:
            metadata = datum_metadata[index] if datum_metadata is not None else None
        datum_id, scheme = resolve_datum_id(dataset, index, metadata, use_content_id=use_content_id)
        ids.append(datum_id)
        schemes.append(scheme)
    return ids, schemes


def has_metadata_accessor(dataset: Any) -> bool:
    """Whether ``dataset`` reads datum metadata without the datum, via ``get_metadata``."""
    return len(dataset) == 0 or callable(getattr(dataset, "get_metadata", None))


def dataset_datum_metadata(dataset: AnyDataset) -> list[Mapping[str, Any] | None]:
    """Return the metadata of every datum of a dataset, by position.

    From the dataset's ``get_metadata(index)`` when it has one, which reads
    no image data, or else from the datums themselves (the third element of
    each MAITE item), which reads every datum once.
    """
    get_metadata = getattr(dataset, "get_metadata", None)
    if callable(get_metadata):
        return [cast(Mapping[str, Any] | None, get_metadata(index)) for index in range(len(dataset))]
    if not len(dataset):
        return []
    logger.info(
        "The dataset has no get_metadata(); reading every datum once for its metadata to identify it in "
        "per-example results. Set per_example=False in the capability config to skip this."
    )
    return [cast(Mapping[str, Any] | None, dataset[index][2]) for index in range(len(dataset))]


def dataset_datum_ids(
    dataset: AnyDataset,
    *,
    use_content_id: bool = False,
    datum_metadata: Sequence[Mapping[str, Any] | None] | None = None,
    factors: DatumFactorCollector | None = None,
) -> tuple[list[str], list[DatumIdScheme]]:
    """Return the ``datum_id`` and scheme of every datum of a whole dataset.

    For capabilities that do not see datum metadata themselves, such as the
    DataEval ones. In order of preference the metadata comes from
    ``datum_metadata`` (for example DataEval's ``Metadata(dataset).raw``,
    when the capability has already built it), from the dataset's
    ``get_metadata(index)`` (reads no image data), or else from the datums
    themselves (the third element of each MAITE item), which reads every
    datum once. The same metadata feeds ``factors``, when given, so the
    datums' ``datum_factors`` need no further pass; datums it has already
    seen keep their factors.

    Everything runs in the calling process, so it is unaffected by DataEval
    computing statistics in worker processes.
    """
    content_ids = use_content_id and supports_content_ids(dataset)
    if datum_metadata is None and (factors is not None or not content_ids):
        datum_metadata = dataset_datum_metadata(dataset)
    if factors is not None and datum_metadata is not None:
        factors.add_all(datum_metadata)
    if content_ids:
        # Content IDs need no metadata.
        return resolve_datum_ids(dataset, use_content_id=True, count=len(dataset))
    return resolve_datum_ids(dataset, datum_metadata, use_content_id=use_content_id, count=len(dataset))


class MetadataIdRecorder:
    """A dataset that records each datum's metadata ``id``, and optionally its factors, as it is read.

    Pass it, in place of the dataset, to a step that reads every datum anyway,
    such as computing embeddings. :meth:`metadata_ids` then identifies the
    datums with no second pass over the dataset, and ``factors``, when given,
    collects their ``datum_factors`` from the same reads. Only reads in this
    process are seen: if the step read some datums elsewhere, or not at all,
    :meth:`metadata_ids` returns ``None`` and the caller reads them itself.
    Everything else, including ``metadata``, is the dataset's own.
    """

    def __init__(self, dataset: AnyDataset, factors: DatumFactorCollector | None = None) -> None:
        self._dataset = dataset
        self._factors = factors
        self._ids: list[str | None] = [None] * len(dataset)
        self._read = bytearray(len(dataset))

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Any:
        item = self._dataset[index]
        count = len(self._read)
        position = int(index)
        if -count <= position < count:
            position %= count
            metadata = item[2] if isinstance(item, tuple) and len(item) > 2 else None
            self._ids[position] = _metadata_id(cast(Mapping[str, Any] | None, metadata))
            self._read[position] = 1
            if self._factors is not None:
                self._factors.add(position, metadata)
        return item

    def __getattr__(self, name: str) -> Any:
        # Private names are not forwarded, so unpickling (before _dataset is set) does not recurse.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def metadata_ids(self) -> list[str | None] | None:
        """The metadata ``id`` of every datum, by position, or ``None`` unless every datum was read."""
        return self._ids if all(self._read) else None


def recorded_datum_ids(
    dataset: AnyDataset,
    recorder: MetadataIdRecorder | None,
    *,
    use_content_id: bool = False,
    factors: DatumFactorCollector | None = None,
) -> tuple[list[str], list[DatumIdScheme]]:
    """Like :func:`dataset_datum_ids`, but with the IDs ``recorder`` saw, if it saw every datum.

    ``factors`` should be the recorder's own collector, if it has one: when
    the recorder missed datums, the metadata read for their IDs fills in
    their factors too.
    """
    metadata_ids = None if recorder is None else recorder.metadata_ids()
    if metadata_ids is None:
        return dataset_datum_ids(dataset, use_content_id=use_content_id, factors=factors)
    return resolve_datum_ids(dataset, metadata_ids=metadata_ids, use_content_id=use_content_id, count=len(dataset))
