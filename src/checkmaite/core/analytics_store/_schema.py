import enum
import functools
import inspect
import types
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, ClassVar, Literal, Union, get_args, get_origin

import numpy as np
import polars as pl
import pydantic
from pydantic import Field
from pydantic.fields import FieldInfo

# Scalar types permitted as record fields.  All other types (list, dict, set,
# nested BaseModel, etc.) are rejected at class-definition time so that
# records are always flat and queryable via SQL.
_SCALAR_TYPES: tuple[type, ...] = (str, int, float, bool, bytes, datetime)


def _is_scalar(annotation: Any) -> bool:
    """Return True if *annotation* resolves to a flat, SQL-friendly type.

    Handles ``Optional[X]`` (i.e. ``X | None``) by unwrapping the union
    and checking that every non-None member is scalar. A ``Literal`` of
    strings is scalar too: a string column with a fixed set of values.
    """
    if annotation is None or annotation is type(None):
        return True

    origin = get_origin(annotation)

    if origin is Annotated:
        return _is_scalar(get_args(annotation)[0])

    if origin is Literal:
        return all(isinstance(arg, str) for arg in get_args(annotation))

    # X | None  /  Optional[X]  /  Union[X, None]
    if origin is Union or origin is types.UnionType:
        return all(_is_scalar(arg) for arg in get_args(annotation))

    # Any bare generic (list[…], dict[…], set[…], …) is nested
    if origin is not None:
        return False

    return isinstance(annotation, type) and issubclass(annotation, _SCALAR_TYPES)


# Polars column type for each scalar field type, used by
# ``TableRecord.polars_schema()`` to give record batches, and the records
# written one by one from ``extract()``, their declared column types.
# ``bool`` comes before ``int`` because ``bool`` is a subclass of ``int``.
_POLARS_TYPES: tuple[tuple[type, pl.DataType], ...] = (
    (bool, pl.Boolean()),
    (int, pl.Int64()),
    (float, pl.Float64()),
    (str, pl.String()),
    (bytes, pl.Binary()),
    (datetime, pl.Datetime("us", "UTC")),
)


def _field_parts(field: FieldInfo) -> tuple[list[Any], list[Any], bool]:
    """Return a field's non-None annotation members, all its ``Annotated`` metadata, and whether it accepts ``None``."""
    annotation = field.annotation
    metadata = list(field.metadata)
    args = get_args(annotation) if get_origin(annotation) in (Union, types.UnionType) else (annotation,)
    members: list[Any] = []
    for arg in args:
        if arg is type(None):
            continue
        if get_origin(arg) is Annotated:
            arg, *extra = get_args(arg)
            metadata.extend(extra)
        members.append(arg)
    return members, metadata, len(members) < len(args)


def _polars_field_type(field: FieldInfo) -> tuple[pl.DataType, bool]:
    """Return the Polars type of a scalar record field and whether it accepts ``None``.

    A ``Literal`` of strings is a ``pl.String`` column, whose values
    :class:`RecordBatch` checks (see :func:`_literal_values`). Unions other
    than ``X | None``, such as ``int | str``, have no single column type and
    raise ``TypeError``.
    """
    members, _, nullable = _field_parts(field)
    if len(members) != 1:
        raise TypeError(f"Only X or X | None fields have a single column type, got {field.annotation!r}.")
    annotation = members[0]
    if get_origin(annotation) is Literal:
        return pl.String(), nullable
    for python_type, polars_type in _POLARS_TYPES:
        if isinstance(annotation, type) and issubclass(annotation, python_type):
            return polars_type, nullable
    raise TypeError(f"No column type for field annotation {annotation!r}.")


def _literal_values(field: FieldInfo) -> list[str] | None:
    """Return the values a ``Literal`` field allows, or ``None`` if the field is not a ``Literal``.

    A ``Literal`` is stored as ``String``, not as an enum type, so that it can
    gain a value in a later release without changing the column's type.
    """
    members, _, _ = _field_parts(field)
    if len(members) == 1 and get_origin(members[0]) is Literal:
        return list(get_args(members[0]))
    return None


# Tables the store fills itself, and the record class of each. ``runs`` names each
# run's payload table, so no other record class may write to these tables.
_STORE_TABLES = {"runs": "RunRecord", "run_versions": "RunVersionRecord", "class_labels": "ClassLabelRecord"}

# The record class of each table name defined so far in this process, keyed by the
# lower-cased name. A table has one record class: two classes writing one table
# would mix their rows silently if their columns were compatible.
_TABLE_OWNERS: dict[str, type["TableRecord"]] = {}


class TableRecord(pydantic.BaseModel):
    """Base of every analytics store record class: one row of one table.

    Do not subclass it directly. Subclass :class:`BaseRecord` for results of
    a run, whose rows carry its ``run_uid``, or :class:`DatasetRecord`
    for facts about a dataset's datums, which have no ``run_uid``.

    **All fields must be scalar types** (str, int, float, bool, bytes,
    datetime, a ``Literal`` of strings, or Optional variants).  Nested types such as ``list``,
    ``dict``, or other Pydantic models are rejected at class-definition
    time so that every record maps directly to a flat SQL row.

    Schema evolution
    ----------------
    - **Adding fields**: Supported. Existing data will have ``None`` for
      the new column. Use ``Optional`` types for fields that may not
      exist in historical data.
    - **Removing fields**: Supported. Old data retains the column but
      new records won't populate it.
    - **Renaming fields**: Not supported. Requires manual migration
      at the storage backend level.
    - **Changing field types**: Not supported. The Parquet backend
      rejects writes where a column's type conflicts with existing data.

    One table, one record class
    ---------------------------
    A table name belongs to one record class in a process: defining a second,
    different class with a table name already in use, in any letter case,
    raises ``TypeError``. Redefining the same class, as a module reload does,
    replaces it. Tables of record classes outside CheckMAITE, such as a
    plugin's, should start with the package or plugin name, for example
    ``myplugin_robustness``.
    """

    model_config = pydantic.ConfigDict(
        extra="forbid",
    )

    #: Set via keyword argument: ``class MyRecord(BaseRecord, table_name="x")``
    table_name: ClassVar[str]
    # Columns that identify a row for deduplication: queries see only the rows of the
    # first write that has a key, and within one write those of the first run that has
    # it.
    dedupe_key: ClassVar[tuple[str, ...]]

    @classmethod
    def polars_schema(cls) -> dict[str, pl.DataType]:
        """Return the declared column types of this record's table, in field order.

        A :class:`RecordBatch` of this record class has exactly these columns
        and types. The Parquet backend writes batches and records from
        ``extract()`` with these types, so a column that holds only nulls in
        one write keeps its type. A ``Literal`` of strings is a ``String``
        column.

        Raises
        ------
        TypeError
            If a field is a union other than ``X | None``, such as
            ``int | str``, which has no single column type.
        """
        return {name: _polars_field_type(field)[0] for name, field in cls.model_fields.items()}

    def __init_subclass__(cls, table_name: str = "", abstract: bool = False) -> None:
        if abstract:
            # A base that only shares fields between record classes; it names no table, so it
            # can neither declare one nor inherit a concrete class's, and is never registered.
            if "table_name" in vars(cls) or getattr(cls, "table_name", None):
                raise TypeError(
                    f"{cls.__qualname__} is abstract and cannot name a table, but has table_name "
                    f"{cls.table_name!r}. Subclass a base record class, not a concrete one."
                )
            super().__init_subclass__()
            return
        if not table_name:
            raise TypeError(
                f"{cls.__qualname__} must pass 'table_name' as a keyword "
                f"argument (e.g. class {cls.__qualname__}(BaseRecord, "
                f'table_name="my_capability")).'
            )
        # Compared case-insensitively: on a case-insensitive file system, ``RUNS`` is ``runs``.
        owner = _STORE_TABLES.get(table_name.lower())
        if owner is not None and (cls.__module__, cls.__qualname__) != (__name__, owner):
            raise TypeError(
                f"{cls.__qualname__} cannot use table_name={table_name!r}: the analytics store fills that table itself."
            )
        other = _TABLE_OWNERS.get(table_name.lower())
        if other is not None and (other.__module__, other.__qualname__) != (cls.__module__, cls.__qualname__):
            raise TypeError(
                f"{cls.__module__}.{cls.__qualname__} cannot use table_name={table_name!r}: record class "
                f"{other.__module__}.{other.__qualname__} already uses table {other.table_name!r}, and a table has "
                f"one record class. Give the table its own name; outside CheckMAITE, start it with your package or "
                f"plugin name."
            )
        super().__init_subclass__()
        cls.table_name = table_name

    @classmethod
    def _check_dedupe_key(cls) -> None:
        """Raise ``TypeError`` if ``dedupe_key`` is not allowed for this kind of table."""
        raise TypeError(f"{cls.__qualname__} must subclass BaseRecord or DatasetRecord, not TableRecord.")

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Validate that all fields are scalar types.

        Called by Pydantic's metaclass after ``model_fields`` is populated,
        so field annotations are available for inspection.  This runs at
        class-definition time (import), not at first instantiation.

        We use ``__pydantic_init_subclass__`` rather than the standard
        ``__init_subclass__`` because ``model_fields`` is not yet populated
        when ``__init_subclass__`` executes in Pydantic v2 — see
        https://github.com/pydantic/pydantic/discussions/7177.
        """
        super().__pydantic_init_subclass__(**kwargs)

        if not hasattr(cls, "dedupe_key"):
            # Only a direct subclass of TableRecord has none; it says to subclass a base instead.
            cls._check_dedupe_key()
        dedupe_key = getattr(cls, "dedupe_key", None)
        if (
            not isinstance(dedupe_key, tuple)
            or not dedupe_key
            or len(set(dedupe_key)) != len(dedupe_key)
            or not set(dedupe_key) <= set(cls.model_fields)
        ):
            raise TypeError(
                f"{cls.__qualname__}.dedupe_key must be a non-empty tuple of distinct field names, got {dedupe_key!r}."
            )
        cls._check_dedupe_key()

        for field_name, field_info in cls.model_fields.items():
            if not _is_scalar(field_info.annotation):
                raise TypeError(
                    f"Field '{field_name}' on {cls.__qualname__} uses non-scalar "
                    f"type {field_info.annotation!r}. BaseRecord subclasses must use only "
                    f"flat types ({', '.join(t.__name__ for t in _SCALAR_TYPES)}, "
                    f"or Optional variants). If you need variable-length data, "
                    f"return multiple records from extract()."
                )

        if "table_name" in vars(cls):
            # Registered only once the class is valid, so a class rejected above
            # does not keep its table name. A redefinition replaces the entry.
            _TABLE_OWNERS[cls.table_name.lower()] = cls


def _now() -> datetime:
    return datetime.now(UTC)


class BaseRecord(TableRecord, abstract=True):
    """Base class for analytics store records of a run's results.

    Provides common fields that all run-specific records should include.
    Subclasses add their own capability-specific fields.

    **All fields must be scalar types** (str, int, float, bool, bytes,
    datetime, a ``Literal`` of strings, or Optional variants).  Nested types such as ``list``,
    ``dict``, or other Pydantic models are rejected at class-definition
    time so that every record maps directly to a flat SQL row.

    If a capability produces variable-length data (e.g. per-metric
    results), the ``extract()`` method should return multiple records
    — one per logical entity.

    To look up the human-readable context for a ``run_uid`` (dataset IDs,
    model IDs, capability name, etc.), JOIN against the automatically
    populated ``runs`` table.

    Cross-capability conventions
    ---------------------------
    To enable direct JOINs across capability tables without routing
    through the ``runs`` table:

    - **Single-dataset capabilities** should include a field named
      ``dataset_id: str`` containing the dataset identifier.  This
      allows cross-capability queries like::

          SELECT c.exact_duplicate_ratio, m.output_key, m.output_value
          FROM dataeval_cleaning c
          JOIN maite_evaluation m ON c.dataset_id = m.dataset_id
          WHERE m.is_primary

    - **Multi-dataset capabilities** (two or more input datasets) do
      not currently have a convention for cross-capability JOINs.
      Use the ``runs`` table to correlate by entity ID instead.
      This may change in future.

    Rows are kept per ``run_uid`` (``dedupe_key = ("run_uid",)``), so queries
    see a run's rows from its first write only; a subclass cannot declare another key. Facts about
    a dataset's datums, the same in every run on the dataset, belong in a
    :class:`DatasetRecord` table instead. The store's own tables,
    ``runs``, ``run_versions`` and ``class_labels``, keep their own keys.

    Schema evolution and table names follow :class:`TableRecord`.

    Attributes
    ----------
    run_uid
        SHA-256 hash linking to the capability run.
    created_at
        Timestamp when the record was created. Auto-generated.
    """

    dedupe_key: ClassVar[tuple[str, ...]] = ("run_uid",)

    run_uid: str
    created_at: datetime = Field(default_factory=_now)

    @classmethod
    def _check_dedupe_key(cls) -> None:
        if cls.dedupe_key != ("run_uid",):
            raise TypeError(
                f"{cls.__qualname__}.dedupe_key must be ('run_uid',), got {cls.dedupe_key!r}: the rows of a run's "
                f"tables are kept per run. Only a DatasetRecord may declare another key."
            )


class RunRecord(BaseRecord, table_name="runs"):
    """A row in the ``runs`` table, emitted automatically by the store.

    Maps a ``run_uid`` to the human-readable identifiers that produced it
    (capability, datasets, models, metrics) plus flat provenance metadata for
    the run history event. The capability and library versions that went
    into the run UID are in the ``run_versions`` table instead (see
    :class:`RunVersionRecord`). One record is written per unique
    ``(run_uid, capability_table, entity_type, entity_id)`` mapping by
    default, or per ``(run_uid, capability_table, entity_type, entity_id,
    run_event_id)`` when an explicit run event ID is supplied, so that users
    can filter on any dimension with plain SQL::

        SELECT c.*
        FROM dataeval_cleaning c
        JOIN runs r ON c.run_uid = r.run_uid
        WHERE r.entity_type = 'dataset' AND r.entity_id = 'CIFAR-10'
    """

    capability_id: str
    capability_table: str  # table_name of the capability's record class
    entity_type: str  # "dataset", "model", or "metric"
    entity_id: str

    # Provenance fields. These stay flat and scalar so the ``runs`` table
    # remains directly queryable via SQL and compatible with Parquet storage.
    user_id: str | None = None
    workspace_id: str | None = None
    job_id: str | None = None
    backend: str | None = None
    submitted_at: datetime | None = None
    completed_at: datetime | None = None
    environment: str | None = None
    executor: str | None = None
    cluster_id: str | None = None
    request_id: str | None = None
    run_event_id: str | None = None

    @pydantic.field_validator("submitted_at", "completed_at")
    @classmethod
    def _normalize_timestamp(cls, value: datetime | None) -> datetime | None:
        """Require timezone-aware timestamps and normalize them to UTC."""
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("submitted_at and completed_at must be timezone-aware datetimes")
        return value.astimezone(UTC)


RUN_VERSION_KINDS = ("library",)


class RunVersionRecord(BaseRecord, table_name="run_versions"):
    """A row in the ``run_versions`` table, emitted automatically by the store.

    Records the exact installed version of each library the capability
    depends on (its ``cache_dependencies``), as in ``run.versions``: one row
    per library with ``kind = 'library'``, ``name`` set to the distribution
    name (such as ``dataeval``) and ``version`` set to its version. The
    capability's own ``version`` is a cache detail and is not recorded. A run
    of a capability with no library dependencies, such as MAITE Evaluation,
    has no rows, and neither do runs written before CheckMAITE recorded
    versions. Like capability tables, the rows for a ``run_uid`` are written
    once.

    Use it to tell results computed with different library versions apart::

        SELECT c.*
        FROM dataeval_cleaning c
        JOIN run_versions v ON c.run_uid = v.run_uid
        WHERE v.kind = 'library' AND v.name = 'dataeval' AND v.version = '1.2.0'
    """

    kind: str  # "library"
    name: str
    version: str

    @pydantic.field_validator("kind")
    @classmethod
    def _known_kind(cls, kind: str) -> str:
        if kind not in RUN_VERSION_KINDS:
            raise ValueError(f"kind must be one of {RUN_VERSION_KINDS}, got {kind!r}.")
        return kind


ClassLabelSource = Literal["dataset", "model"]
CLASS_LABEL_SOURCES: tuple[str, ...] = get_args(ClassLabelSource)


class ClassLabelRecord(BaseRecord, table_name="class_labels"):
    """A row in the ``class_labels`` table, emitted automatically by the store.

    Names the classes of each dataset and model of a run: one row per entry
    of the ``index2label`` of each of the run's datasets
    (``source = 'dataset'``) and models (``source = 'model'``), with that
    dataset's or model's ID in ``entity_id``. Datasets and models without an
    ``index2label`` have no rows. Rows are kept per ``(run_uid, source,
    entity_id, class_index)``, so writing a run again adds none.

    Use it to turn integer class labels, such as those in per-example
    tables, into names::

        SELECT p.datum_id, l.class_name AS true_class
        FROM maite_evaluation_ic_per_datum p
        JOIN class_labels l
          ON l.run_uid = p.run_uid AND l.entity_id = p.dataset_id
          AND l.class_index = p.true_label
        WHERE l.source = 'dataset'
    """

    source: ClassLabelSource
    entity_id: str
    class_index: int
    class_name: str


# How a ``datum_id`` was obtained, from most to least stable across datasets.
DatumIdScheme = Literal["content", "metadata", "index"]
DATUM_ID_SCHEMES: tuple[str, ...] = get_args(DatumIdScheme)


class PerExampleRecord(BaseRecord, abstract=True):
    """Base class for per-example tables: results of one run below the dataset level.

    A datum is one input, such as an image. A row is either one datum or one
    item within a datum, such as a predicted or ground-truth box, which is
    an annotation of the datum, not a datum itself. Every row belongs to
    exactly one datum, named by ``datum_id``.

    A capability's ``extract()`` returns its dataset-level (aggregate) table;
    ``extract_per_example()`` returns :class:`RecordBatch` objects for tables
    built on this class; they are not written one record at a time. Within a
    run, a datum's rows are identified by ``run_uid`` and ``datum_index`` (plus,
    for example, ``kind`` and ``box_index``), so aggregate results are GROUP BYs
    over them. ``datum_id`` names the source datum, so tables of different runs
    and capabilities can join on it; a dataset can hold the same datum more
    than once, so such joins can match many rows to many.

    Attributes
    ----------
    datum_index
        Position of the datum in the dataset the capability ran on.
    datum_id
        Identifier of the source datum: a content ID, the datum metadata
        ``id``, or the index, as recorded in ``datum_id_scheme``. For augmented
        data it still names the source datum; see ``augmentation_id``.
    datum_id_scheme
        One of ``"content"``, ``"metadata"`` or ``"index"``. Only join
        ``datum_id`` values with the same scheme.
    augmentation_id
        ID of the augmentation applied to the datum, or ``None`` for the
        original datum.
    """

    run_uid: str
    datum_index: int
    datum_id: str
    datum_id_scheme: DatumIdScheme
    augmentation_id: str | None = None


class DatasetRecord(TableRecord, abstract=True):
    """Base class for dataset tables: facts about a dataset's datums, such as their metadata.

    A dataset's ``id`` identifies its contents, so such facts are the same in
    every run on the dataset. They are kept once per dataset, from whichever
    run first writes them, as :class:`RecordBatch` objects returned from a
    run's ``extract_per_example()``, and only as part of writing that run.

    Rows have no ``run_uid``: they belong to the dataset, not to a run, so
    a query cannot join them on ``run_uid`` by mistake. Join them on
    ``dataset_id`` and ``datum_index``. Rows are kept per ``dedupe_key``,
    which must include ``dataset_id`` and ``datum_index`` and defaults to
    them, one set of rows per datum. A subclass with several rows per datum
    adds the column that tells them apart, such as ``("dataset_id",
    "datum_index", "factor")``. Key fields cannot accept ``None``, and a
    dataset table cannot have a ``run_uid`` field. Queries see only the rows of the first write
    that has a key, and within one write those of the first run that has it.

    There is no ``augmentation_id``: an augmentation is applied by a run, not
    part of the dataset, so the rows describe the datums as the dataset holds
    them, and a run's augmented rows join them by ``dataset_id`` and
    ``datum_index`` like any other.

    Attributes
    ----------
    dataset_id
        ID of the dataset the datum is in.
    datum_index
        Position of the datum in the dataset.
    datum_id
        Identifier of the datum, as in :class:`PerExampleRecord`.
    datum_id_scheme
        How ``datum_id`` was obtained, as in :class:`PerExampleRecord`.
    created_at
        Timestamp when the row was created. Auto-generated.
    """

    dedupe_key: ClassVar[tuple[str, ...]] = ("dataset_id", "datum_index")

    dataset_id: str
    datum_index: int
    datum_id: str
    datum_id_scheme: DatumIdScheme
    created_at: datetime = Field(default_factory=_now)

    @classmethod
    def _check_dedupe_key(cls) -> None:
        if not {"dataset_id", "datum_index"} <= set(cls.dedupe_key):
            raise TypeError(
                f"{cls.__qualname__}.dedupe_key must include 'dataset_id' and 'datum_index', got {cls.dedupe_key!r}: "
                f"a dataset table keeps rows per datum of a dataset."
            )
        # Checked here, before the class is registered, like the key.
        if "run_uid" in cls.model_fields:
            raise TypeError(
                f"{cls.__qualname__} cannot have a 'run_uid' field: a dataset table's rows belong to the dataset, "
                f"not to the run that wrote them first. Join them on 'dataset_id' and 'datum_index'."
            )
        # Null never equals null in a join, so a key with a null could be stored again by every write.
        nullable = sorted(name for name in cls.dedupe_key if _polars_field_type(cls.model_fields[name])[1])
        if nullable:
            raise TypeError(
                f"{cls.__qualname__}.dedupe_key fields {nullable} accept None; key fields of a dataset table "
                f"cannot, since rows with a null key could not be matched to stored ones."
            )


# Model settings that make Pydantic check or change values, which batches would skip.
_VALIDATING_CONFIG = (
    "allow_inf_nan",
    "strict",
    "coerce_numbers_to_str",
    "str_strip_whitespace",
    "str_to_lower",
    "str_to_upper",
    "str_min_length",
    "str_max_length",
)


def _batch_unsupported(record_type: type[TableRecord]) -> str | None:
    """Why record batches cannot hold ``record_type``'s rows, or ``None`` if they can."""
    settings = sorted(key for key in _VALIDATING_CONFIG if key in record_type.model_config)
    if settings:
        return f"its model_config sets {settings}"
    for name, field in record_type.model_fields.items():
        members, metadata, _ = _field_parts(field)
        if metadata:
            return f"field {name!r} declares {metadata!r}"
        if any(isinstance(member, type) and issubclass(member, enum.Enum) for member in members):
            return f"field {name!r} is an Enum, whose values batches do not check"
        if field.default_factory is not None and inspect.signature(field.default_factory).parameters:
            return f"field {name!r} has a default factory that depends on the other fields"
    decorators = record_type.__pydantic_decorators__
    for kind in ("field_validators", "model_validators", "validators", "root_validators"):
        validators = getattr(decorators, kind)
        if validators:
            return f"it has {kind.replace('_', ' ')} {sorted(validators)}"
    return None


@functools.cache
def _check_batch_record_type(record_type: type[TableRecord]) -> None:
    if not (isinstance(record_type, type) and issubclass(record_type, TableRecord)):
        raise TypeError(f"record_type must be a BaseRecord or DatasetRecord subclass, got {record_type!r}.")
    reason = _batch_unsupported(record_type)
    if reason is not None:
        raise TypeError(
            f"{record_type.__qualname__} cannot be used for record batches: {reason}. Record batches check "
            f"field types and nullability only, not constraints (such as Field(ge=0) or allow_inf_nan), "
            f"Enum values or validators; use a Literal of strings for a fixed set of values, and check "
            f"other constraints on the columns before building the batch."
        )


@dataclass(frozen=True)
class RecordBatch:
    """Many rows of one table, held as columns.

    Use it for tables too large to build one record object per row, such as
    per-box results. :meth:`from_columns` checks and converts the columns to
    the record class's column types (:meth:`TableRecord.polars_schema`), and
    the constructor checks that ``frame`` has exactly those columns, in field
    order, with those types, and no nulls in non-optional columns.

    Batches check field types, nullability and ``Literal`` values (stored as
    ``String``), but run no Pydantic validation, so record classes whose fields declare constraints (such as
    ``Field(ge=0)``) or are ``Enum`` types, whose ``model_config`` constrains values (such as
    ``allow_inf_nan=False``), or that have validators are rejected rather
    than stored unchecked.

    Attributes
    ----------
    record_type
        The record class that defines the table.
    frame
        The rows, with exactly the record class's columns and types.

    Raises
    ------
    TypeError
        If ``record_type`` declares constraints or validators, or ``frame``
        does not have the record class's columns and types.
    ValueError
        If a non-optional column holds nulls, or a ``Literal`` column holds
        a value it does not allow.
    """

    record_type: type[TableRecord]
    frame: pl.DataFrame

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        """Check ``frame`` against the record class again.

        ``frame`` is a Polars DataFrame, which can be changed in place after
        the batch was built, so backends call this before writing it.

        Raises
        ------
        TypeError
            If ``frame`` does not have the record class's columns and types.
        ValueError
            If a non-optional column holds nulls, or a ``Literal`` column
            holds a value it does not allow.
        """
        _check_batch_record_type(self.record_type)
        table = self.record_type.table_name
        expected = self.record_type.polars_schema()
        actual = dict(self.frame.schema)
        if list(actual.items()) != list(expected.items()):
            raise TypeError(
                f"Frame for table {table!r} must have exactly the columns and types of "
                f"{self.record_type.__qualname__}, in field order: expected {expected}, got {actual}. "
                f"Use RecordBatch.from_columns to convert columns."
            )
        for name, field in self.record_type.model_fields.items():
            if not _polars_field_type(field)[1] and self.frame.get_column(name).null_count():
                raise ValueError(f"Column {name!r} of table {table!r} must not hold nulls.")
            allowed = _literal_values(field)
            if allowed is not None:
                _check_allowed(self.frame.get_column(name), allowed, table=table)

    @property
    def table_name(self) -> str:
        return self.record_type.table_name

    @classmethod
    def from_columns(
        cls,
        record_type: type[TableRecord],
        columns: Mapping[str, Any],
        *,
        created_at: datetime | None = None,
    ) -> "RecordBatch":
        """Build a batch from columns, validated against ``record_type``.

        Each column is converted to its field's column type only if that
        keeps its meaning, as Pydantic would coerce a record's values:
        integers widen to floats (losing precision above 2**53, as in
        Pydantic), ``Literal`` columns must hold only the values the
        ``Literal`` allows, and timezone-aware datetimes are stored
        in UTC at microsecond precision. A scalar is checked by the same rules
        before it is repeated.

        Parameters
        ----------
        record_type
            The record class that defines the table.
        columns
            Column values by field name: sequences or arrays of one length,
            or a scalar to repeat on every row (such as ``run_uid``); a
            zero-dimensional array is a scalar. Fields with a default may be
            left out and get it on every row; ``created_at`` defaults to the
            current time.
        created_at
            Timestamp for every row; defaults to now.

        Raises
        ------
        ValueError
            If a column is unknown, a required column is missing or holds
            nulls, the columns have different lengths, or a ``Literal``
            column holds a value it does not allow.
        TypeError
            If a column is a masked array or cannot be converted to the
            field's type without changing its meaning, or ``record_type`` declares constraints or
            validators that batches cannot check.
        """
        _check_batch_record_type(record_type)
        table = record_type.table_name
        schema = record_type.polars_schema()
        unknown = set(columns) - set(schema)
        if unknown:
            raise ValueError(f"Unknown columns for table {table!r}: {sorted(unknown)}.")

        lengths = {name: len(value) for name, value in columns.items() if _is_column(value)}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"Columns for table {table!r} have different lengths: {lengths}.")
        height = next(iter(lengths.values()), 1 if columns else 0)

        series: list[pl.Series] = []
        for name, field in record_type.model_fields.items():
            dtype, nullable = _polars_field_type(field)
            if name in columns:
                value = columns[name]
            elif name == "created_at":
                value = created_at or datetime.now(UTC)
            elif not field.is_required():
                value = field.get_default(call_default_factory=True)
            else:
                raise ValueError(f"Missing required column {name!r} for table {table!r}.")
            series.append(_to_series(name, value, dtype, height, table=table))
            if not nullable and series[-1].null_count():
                raise ValueError(f"Column {name!r} of table {table!r} must not hold nulls.")
        return cls(record_type=record_type, frame=pl.DataFrame(series))


def _is_column(value: Any) -> bool:
    """Whether ``value`` is a column of values rather than one value to repeat."""
    if isinstance(value, (str, bytes)) or getattr(value, "ndim", None) == 0:
        # Zero-dimensional arrays and NumPy scalars have an ``ndim`` of 0.
        return False
    return hasattr(value, "__len__")


def _accepts(dtype: pl.DataType, source: pl.DataType) -> bool:
    """Whether a column of type ``source`` may be converted to ``dtype``, as Pydantic would coerce its values."""
    if source == pl.Null() or source == dtype:
        return True
    if dtype == pl.Int64():
        return source.is_integer()
    if dtype == pl.Float64():
        # Integers widen to floats, as Pydantic coerces them for float fields. Like
        # Pydantic, this loses precision for integers beyond 2**53.
        return source.is_numeric()
    if isinstance(dtype, pl.String):
        # Text in any encoding; values a Literal does not allow fail when the batch is checked.
        return isinstance(source, (pl.String, pl.Categorical, pl.Enum))
    if isinstance(dtype, pl.Datetime):
        return isinstance(source, pl.Datetime) and source.time_zone is not None
    return False


def _convert(series: pl.Series, dtype: pl.DataType, *, table: str) -> pl.Series:
    name = series.name
    if not _accepts(dtype, series.dtype):
        raise TypeError(f"Column {name!r} of table {table!r} holds {series.dtype}, which is not stored as {dtype}.")
    if isinstance(dtype, pl.Datetime) and isinstance(series.dtype, pl.Datetime):
        return series.dt.convert_time_zone("UTC").dt.cast_time_unit("us")
    return series.cast(dtype)


def _check_allowed(series: pl.Series, allowed: list[str], *, table: str) -> None:
    """Raise ``ValueError`` if ``series`` holds a value other than ``allowed`` ones, or ``None``."""
    values = series.drop_nulls().unique()
    invalid = values.filter(~values.is_in(allowed))
    if invalid.len():
        # A sample only: a column can hold millions of distinct invalid values.
        sample = invalid.head(5).sort().to_list()
        raise ValueError(
            f"Column {series.name!r} of table {table!r} holds {invalid.len()} distinct values that are not "
            f"allowed, such as {sample}; its values must be one of {allowed}."
        )


def _to_series(name: str, value: Any, dtype: pl.DataType, height: int, *, table: str) -> pl.Series:
    if isinstance(value, np.ma.MaskedArray):
        # Polars would store the values under the mask; nulls are given as None.
        raise TypeError(f"Column {name!r} of table {table!r} is a masked array; give missing values as None instead.")
    if _is_column(value):
        # ``strict=False`` takes the common type of all values, so [1, 0.5] is a float
        # column rather than failing because its first value is an integer.
        column = value if isinstance(value, (np.ndarray, pl.Series)) else pl.Series(name, value, strict=False)
        return _convert(pl.Series(name, column), dtype, table=table)
    # A scalar is checked as a one-row column, then repeated.
    try:
        one = pl.Series(name, np.asarray(value).reshape(1) if hasattr(value, "ndim") else [value])
    except Exception as error:
        raise TypeError(f"Column {name!r} of table {table!r} cannot be stored as {dtype}: {error}") from error
    one = _convert(one, dtype, table=table)
    return one.new_from_index(0, height) if height else one.clear()
