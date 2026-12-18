"""Datum metadata factors: the ``datum_factors`` table, shared by every per-example capability.

A datum's MAITE metadata, such as weather, time of day or sensor, describes
the conditions it was taken in. ``datum_factors`` keeps its flat scalar fields,
one row per datum and field, so that any per-example result can be broken
down by condition.

It is a dataset table. A dataset's ``id`` identifies its contents, so
within one ``dataset_id`` a ``datum_index`` always names the same datum, with
the same metadata. The factors are therefore written once per dataset, by
whichever per-example run first sees it, and joined to per-example tables on
``dataset_id`` and ``datum_index``.

A datum's factor names are those of :func:`flat_metadata`: its metadata
fields other than ``id``, with nested dictionaries flattened into dotted names
such as ``camera.make``. Anything else that looks a factor up by name, such as
a slice of a MAITE Evaluation, uses the same function, so the names always
agree with this table.

A capability feeds a :class:`DatumFactorCollector` the metadata of each datum
it sees, keeps its :meth:`~DatumFactorCollector.columns` with its outputs, and
turns them into a record batch with :func:`datum_factor_batch` when the run is
written.
"""

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeAlias

import numpy as np
import polars as pl

from checkmaite.core.analytics_store._schema import (
    DatasetRecord,
    RecordBatch,
)


class DatumFactorRecord(DatasetRecord, table_name="datum_factors"):
    """One row per datum and scalar datum-metadata field, for breaking results down by condition.

    Written from the MAITE datum metadata of a dataset's datums, other than
    ``id``. Only flat values are kept: strings, numbers, booleans and dates
    and times. A nested dictionary is flattened into dotted factor names, at
    any depth, so ``{"camera": {"make": "X"}}`` gives the factor
    ``camera.make``. If two fields flatten to the same name, the less nested
    one wins, so a top-level key ``"camera.make"`` wins over
    ``{"camera": {"make": ...}}``; of two equally nested ones, the first in the
    metadata wins. Other values, such as lists and arrays, are skipped, and
    the capability warns once per run with the names of the fields it skipped.
    So is a field whose name or text is not valid UTF-8, such as a string
    with an unpaired surrogate, which the store cannot write.
    ``value_str`` holds every value as text (``"true"``/``"false"`` for
    booleans) and ``value_num`` the numeric ones (booleans as 1 and 0), so
    either can be grouped or filtered on.

    ``value_time`` holds the instant of a time that has a time zone, in UTC.
    Dates and times are Python ``datetime`` and ``date`` values, pandas
    ``Timestamp`` values and NumPy ``datetime64`` scalars; ``NaT`` is a
    missing value, like ``None``. ``value_num`` is null for all of them, and
    ``value_str`` holds them as ISO 8601 text:

    - A time with a time zone has ``value_time`` set, and its ``value_str`` is
      the same instant in UTC, such as ``"2026-03-01T11:00:00+00:00"``, so the
      text of one instant is the same whatever offset it was given with.
    - A time without a time zone, such as a camera's local time, is not an
      instant: CheckMAITE does not guess its zone, so ``value_time`` is null
      and ``value_str`` is the time as given, such as
      ``"2026-03-01T12:00:00"``. NumPy ``datetime64`` values never have a time
      zone, and pandas ``Timestamp`` values may or may not.
    - A date without a time, such as ``date(2026, 3, 1)``, is not an instant
      either: ``value_time`` is null and ``value_str`` is ``"2026-03-01"``.

    Polars SQL compares ``value_time`` with a ``TIMESTAMP`` literal once it
    is cast to a plain ``TIMESTAMP``, which keeps its UTC time, and
    ``EXTRACT`` takes its parts in UTC::

        SELECT datum_index, value_time FROM datum_factors
        WHERE factor = 'captured_at'
          AND CAST(value_time AS TIMESTAMP) >= TIMESTAMP '2026-03-01 00:00:00'

    It is a dataset table: a datum's metadata is the same in every run on
    its dataset, so rows are kept per ``(dataset_id, datum_index, factor)``,
    written by whichever per-example run first sees the dataset. It has no
    ``run_uid``; join on ``dataset_id`` and ``datum_index``::

        SELECT f.factor, f.value_str, AVG(CAST(p.correct AS DOUBLE)) AS accuracy, COUNT(*) AS n
        FROM maite_evaluation_ic_per_datum p
        JOIN datum_factors f ON f.dataset_id = p.dataset_id AND f.datum_index = p.datum_index
        GROUP BY f.factor, f.value_str
    """

    dedupe_key = ("dataset_id", "datum_index", "factor")

    factor: str
    value_str: str | None
    value_num: float | None
    value_time: datetime | None


# ``(value_str, value_num, value_time)`` of one flat metadata value.
_FlatValue: TypeAlias = tuple[str | None, float | None, datetime | None]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)


def _is_utf8(text: str) -> bool:
    """Whether ``text`` can be encoded as UTF-8, as the store writes text; an unpaired surrogate cannot."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_missing(value: Any) -> bool:
    """Whether a metadata value is missing: ``None``, or a not-a-time (pandas or NumPy ``NaT``)."""
    if value is None:
        return True
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
    # pandas' NaT is a datetime that, like NaN, is not equal to itself.
    return isinstance(value, datetime) and value != value


def _flat_time(value: datetime | date | np.datetime64) -> _FlatValue:
    """Return the flat values of a date or time: see :class:`DatumFactorRecord`."""
    if isinstance(value, np.datetime64):
        # Never has a time zone. Converted as text, which keeps any unit, even nanoseconds.
        return str(np.datetime_as_string(value)), None, None
    if isinstance(value, datetime) and value.utcoffset() is not None:
        try:
            # A pandas Timestamp stays one here, so its text keeps any nanoseconds.
            instant = value.astimezone(UTC)
        except OverflowError:
            # Within a day of the first or last year a datetime can hold.
            return value.isoformat(), None, None
        return instant.isoformat(), None, instant
    return value.isoformat(), None, None


def _flat_factor(value: Any) -> _FlatValue | None:
    """Return ``(value_str, value_num, value_time)`` for a flat metadata value, or ``None`` to skip it."""
    # Before NumPy scalars are turned into Python values, since a datetime64 can become an integer.
    if isinstance(value, (date, np.datetime64)):
        return None if _is_missing(value) else _flat_time(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return ("true" if value else "false"), float(value), None
    if isinstance(value, (int, float)):
        try:
            text = str(value)
        except ValueError:
            # An integer with more digits than Python converts to text.
            return None
        try:
            number = float(value)
        except OverflowError:
            # An integer too large for a float.
            return text, None, None
        return text, (number if math.isfinite(number) else None), None
    if isinstance(value, str):
        return (value, None, None) if _is_utf8(value) else None
    return None


def flat_metadata(metadata: Any) -> dict[str, Any]:
    """Map each factor name of one datum's metadata to its value, as given, by the ``datum_factors`` naming rules.

    Every key of the metadata other than ``id`` is a name, and keys that are
    not strings are left out. A nested dictionary is flattened into dotted
    names at any depth: ``{"camera": {"make": "X"}}`` gives
    ``{"camera.make": "X"}``. Every other value, flat or not (a list, an
    array, ``None``), is returned unchanged under its name; which of them make
    rows is up to :class:`DatumFactorCollector`.

    If two fields flatten to the same name, the less nested one wins, so in
    ``{"camera.make": "A", "camera": {"make": "B"}}`` the name ``camera.make``
    is ``"A"``; of two equally nested ones, the first in the metadata wins.
    Metadata that is not a mapping has no names.
    """
    if not isinstance(metadata, Mapping):
        return {}
    # Name -> (nesting depth, value) of the field that has the name so far.
    found: dict[str, tuple[int, Any]] = {}

    def visit(name: str, value: Any, depth: int) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                visit(f"{name}.{key}", nested, depth + 1)
        elif name not in found or depth < found[name][0]:
            found[name] = (depth, value)

    for key, value in metadata.items():
        if key != "id" and isinstance(key, str):
            visit(key, value, 0)
    return {name: value for name, (_, value) in found.items()}


def _microseconds(value: datetime | None) -> int | None:
    """A UTC time as whole microseconds since 1970, as ``value_time`` is cached, or ``None``."""
    return None if value is None else (value - _EPOCH) // _MICROSECOND


class DatumFactorCollector:
    """Collects the ``datum_factors`` rows of one dataset from its datums' metadata.

    Feed it each datum's ``(datum_index, metadata)`` with :meth:`add`, in any
    order. The first metadata of a datum is kept and repeats are ignored, so a
    capability may feed it from a pass that reads some datums more than once.
    A datum's rows are named by :func:`flat_metadata`, one per name at most.
    Metadata that is not a mapping gives no rows. Field names whose values are
    not flat, such as lists, are kept in :attr:`skipped` for one warning per
    run (:func:`warn_skipped_factors`).
    """

    def __init__(self) -> None:
        self._seen: set[int] = set()
        self._skipped: set[str] = set()
        self._columns: dict[str, list[Any]] = {
            "datum_index": [],
            "factor": [],
            "value_str": [],
            "value_num": [],
            "value_time": [],
        }

    def add(self, datum_index: int, metadata: Any) -> None:
        """Add the factors of one datum, unless the datum was added before."""
        datum_index = int(datum_index)
        if datum_index in self._seen:
            return
        self._seen.add(datum_index)
        for name, value in flat_metadata(metadata).items():
            self._add_factor(datum_index, name, value)

    def add_all(self, metadata: Iterable[Any]) -> None:
        """Add the factors of every datum, ``metadata`` being in datum order from index 0."""
        for datum_index, datum_metadata in enumerate(metadata):
            self.add(datum_index, datum_metadata)

    def _add_factor(self, datum_index: int, name: str, value: Any) -> None:
        """Add one row for a flat value of a name from :func:`flat_metadata`.

        A value that is not flat, such as a list or an array, is recorded in
        :attr:`skipped`, as is a name or text that is not valid UTF-8.
        ``None`` and ``NaT`` are missing values and are left out without being
        recorded.
        """
        flat = _flat_factor(value) if _is_utf8(name) else None
        if flat is None:
            if not _is_missing(value):
                self._skipped.add(name)
            return
        self._columns["datum_index"].append(datum_index)
        self._columns["factor"].append(name)
        self._columns["value_str"].append(flat[0])
        self._columns["value_num"].append(flat[1])
        self._columns["value_time"].append(_microseconds(flat[2]))

    @property
    def skipped(self) -> list[str]:
        """Names of fields left out because their values are not flat, or not valid UTF-8 text, sorted."""
        return sorted(self._skipped)

    def columns(self) -> dict[str, list[Any]]:
        """The rows collected so far, as columns of plain lists that can be cached with a run's outputs.

        ``datum_index``, ``factor``, ``value_str``, ``value_num`` and
        ``value_time``; pass them to :func:`datum_factor_batch`. So that they
        are cached as plain JSON values, ``value_time`` holds whole
        microseconds since 1970-01-01 UTC, or ``None``. Every list is a copy.
        """
        return {name: list(values) for name, values in self._columns.items()}


def warn_skipped_factors(skipped: Iterable[str], *, stacklevel: int = 2) -> None:
    """Warn, once for a run, of the datum metadata fields left out of ``datum_factors``; nothing if none."""
    names = sorted(set(skipped))
    if names:
        warnings.warn(
            f"Datum metadata fields {', '.join(map(repr, names))} were not recorded in "
            f"datum_factors: only strings, numbers, booleans, dates and times, and dictionaries of them are kept, "
            f"and names and text must be valid UTF-8.",
            stacklevel=stacklevel + 1,
        )


def _text(name: str, values: Sequence[str] | pl.Series) -> pl.Series:
    if isinstance(values, pl.Series):
        return values.cast(pl.String).alias(name)
    return pl.Series(name, list(values), dtype=pl.String)


def _times(microseconds: Sequence[int | None] | None, height: int) -> pl.Series:
    """The ``value_time`` column from cached microseconds since 1970 UTC; all null if there are none."""
    values = [None] * height if microseconds is None else list(microseconds)
    return pl.Series("value_time", values, dtype=pl.Int64).cast(pl.Datetime("us", "UTC"))


def datum_factor_batch(
    columns: Mapping[str, Any],
    *,
    dataset_id: str,
    datum_ids: Sequence[str] | pl.Series,
    datum_id_schemes: Sequence[str] | pl.Series,
) -> RecordBatch | None:
    """Build the ``datum_factors`` batch of one dataset from collected :meth:`~DatumFactorCollector.columns`.

    ``datum_id`` and ``datum_id_scheme`` are looked up by each row's
    ``datum_index`` in ``datum_ids`` and ``datum_id_schemes``, the IDs of
    every datum of the dataset by position. Returns ``None`` when there are no
    rows.

    Columns cached before ``value_time`` was added have none; their
    ``value_time`` is null. Such a run kept no dates or times, which it
    skipped, so it has no rows that should have one.
    """
    datum_index = pl.Series("datum_index", columns["datum_index"], dtype=pl.Int64)
    if not len(datum_index):
        return None
    ids = _text("datum_id", datum_ids)
    schemes = _text("datum_id_scheme", datum_id_schemes)
    return RecordBatch.from_columns(
        DatumFactorRecord,
        {
            "dataset_id": dataset_id,
            "datum_index": datum_index,
            "datum_id": ids.gather(datum_index),
            "datum_id_scheme": schemes.gather(datum_index),
            "factor": pl.Series("factor", columns["factor"], dtype=pl.String),
            "value_str": pl.Series("value_str", columns["value_str"], dtype=pl.String),
            "value_num": pl.Series("value_num", columns["value_num"], dtype=pl.Float64),
            "value_time": _times(columns.get("value_time"), len(datum_index)),
        },
    )
