from datetime import UTC, datetime
from typing import Union

import polars as pl
import pydantic
import pytest

from checkmaite.core.analytics_store._schema import (
    _TABLE_OWNERS,
    BaseRecord,
    ClassLabelRecord,
    RunRecord,
    _is_scalar,
)


class TestIsScalarAcceptsScalarTypes:
    """Each of the six allowed scalar types should be accepted."""

    @pytest.mark.parametrize("typ", [str, int, float, bool, bytes, datetime])
    def test_bare_scalar(self, typ: type) -> None:
        assert _is_scalar(typ) is True


class TestIsScalarAcceptsOptionalScalars:
    """Optional[X] and X | None should be accepted for each scalar type."""

    @pytest.mark.parametrize("typ", [str, int, float, bool, bytes, datetime])
    def test_optional_typing(self, typ: type) -> None:
        assert _is_scalar(typ | None) is True

    @pytest.mark.parametrize("typ", [str, int, float, bool, bytes, datetime])
    def test_pipe_none(self, typ: type) -> None:
        assert _is_scalar(typ | None) is True


class TestIsScalarAcceptsUnionsOfScalars:
    """Unions containing only scalar types (with or without None) should pass."""

    def test_union_two_scalars(self) -> None:
        assert _is_scalar(Union[str, int]) is True  # noqa: UP007

    def test_pipe_two_scalars(self) -> None:
        assert _is_scalar(str | int) is True

    def test_union_three_scalars_and_none(self) -> None:
        assert _is_scalar(str | int | None) is True

    def test_union_all_scalars(self) -> None:
        assert _is_scalar(Union[str, int, float, bool]) is True  # noqa: UP007


class TestIsScalarRejectsNonScalarTypes:
    """Non-scalar types should be rejected."""

    @pytest.mark.parametrize("typ", [list, dict, set, tuple])
    def test_bare_collection(self, typ: type) -> None:
        assert _is_scalar(typ) is False

    def test_parameterised_list(self) -> None:
        assert _is_scalar(list[str]) is False

    def test_parameterised_dict(self) -> None:
        assert _is_scalar(dict[str, int]) is False

    def test_parameterised_set(self) -> None:
        assert _is_scalar(set[str]) is False

    def test_parameterised_tuple(self) -> None:
        assert _is_scalar(tuple[str, ...]) is False

    def test_pydantic_model(self) -> None:
        class Inner(pydantic.BaseModel):
            x: int

        assert _is_scalar(Inner) is False


class TestIsScalarRejectsUnionsContainingNonScalars:
    """A union is rejected if any non-None member is non-scalar."""

    def test_union_scalar_and_list(self) -> None:
        assert _is_scalar(Union[str, list[int]]) is False  # noqa: UP007

    def test_optional_list(self) -> None:
        assert _is_scalar(list[str] | None) is False

    def test_optional_dict(self) -> None:
        assert _is_scalar(dict[str, int] | None) is False

    def test_pipe_scalar_and_dict(self) -> None:
        assert _is_scalar(str | dict[str, int]) is False


class TestIsScalarNoneEdgeCases:
    """None literal and NoneType are both accepted (defensive)."""

    def test_none_literal(self) -> None:
        assert _is_scalar(None) is True

    def test_nonetype(self) -> None:
        assert _is_scalar(type(None)) is True


def test_missing_table_name_raises() -> None:
    with pytest.raises(TypeError, match="must pass 'table_name'"):

        class NoTableName(BaseRecord):
            value: str


def test_inherited_table_name_not_accepted() -> None:
    """Subclasses without an explicit table_name keyword argument are rejected.

    Although the child inherits the parent's ClassVar, __init_subclass__
    receives table_name="" (the default) when the keyword is omitted,
    which triggers the guard.  This prevents accidentally sharing a
    table between parent and child.
    """

    class Parent(BaseRecord, table_name="parent_inherited"):
        foo: str

    with pytest.raises(TypeError, match="must pass 'table_name'"):

        class Child(Parent):
            bar: int


def test_subclass_with_own_table_name_accepted() -> None:
    class Parent(BaseRecord, table_name="parent_own"):
        foo: str

    class Child(Parent, table_name="child"):
        bar: int

    assert Child.table_name == "child"


class _OwnedRecord(BaseRecord, table_name="owned_table"):
    value: float


@pytest.mark.parametrize("table", ["owned_table", "Owned_Table"])
def test_a_second_record_class_cannot_use_a_table_name(table: str) -> None:
    with pytest.raises(TypeError, match=r"_OwnedRecord already uses table 'owned_table', and a table has one record"):

        class _Other(BaseRecord, table_name=table):
            value: float


def test_a_record_class_can_be_redefined() -> None:
    # As on a module reload: the same module and qualified name.
    def define(value_type: type) -> type[BaseRecord]:
        class _Redefined(BaseRecord, table_name="redefined_table"):
            value: value_type

        return _Redefined

    first = define(float)
    second = define(int)
    assert first is not second
    assert second.polars_schema()["value"] == pl.Int64()
    with pytest.raises(TypeError, match="_Redefined already uses table 'redefined_table'"):

        class _Redefined(BaseRecord, table_name="redefined_table"):
            value: float


def test_abstract_bases_take_no_table_name() -> None:
    class _SharedFields(BaseRecord, abstract=True):
        value: float

    class _First(_SharedFields, table_name="abstract_first"):
        pass

    class _Second(_SharedFields, table_name="abstract_second"):
        pass

    assert (_First.table_name, _Second.table_name) == ("abstract_first", "abstract_second")


def test_an_abstract_class_cannot_name_a_table() -> None:
    with pytest.raises(TypeError, match="is abstract and cannot name a table"):

        class _ClaimsLabels(BaseRecord, abstract=True):
            table_name = "class_labels"

    with pytest.raises(TypeError, match="is abstract and cannot name a table"):

        class _AbstractRuns(RunRecord, abstract=True):
            pass

    assert _TABLE_OWNERS["class_labels"] is ClassLabelRecord


def test_a_class_rejected_for_its_fields_does_not_take_its_table_name() -> None:
    with pytest.raises(TypeError, match="non-scalar"):

        class _Invalid(BaseRecord, table_name="rejected_table"):
            items: list[str]

    class _Valid(BaseRecord, table_name="rejected_table"):
        value: float

    assert _Valid.table_name == "rejected_table"


def test_non_scalar_field_raises() -> None:
    with pytest.raises(TypeError, match="non-scalar"):

        class BadRecord(BaseRecord, table_name="bad"):
            items: list[str]


def test_nested_model_field_raises() -> None:
    class Inner(pydantic.BaseModel):
        x: int

    with pytest.raises(TypeError, match="non-scalar"):

        class BadRecord(BaseRecord, table_name="bad"):
            nested: Inner


def test_dict_field_raises() -> None:
    with pytest.raises(TypeError, match="non-scalar"):

        class BadRecord(BaseRecord, table_name="bad"):
            mapping: dict[str, int]


def test_optional_list_field_raises() -> None:
    with pytest.raises(TypeError, match="non-scalar"):

        class BadRecord(BaseRecord, table_name="bad"):
            maybe_items: list[str] | None


def test_all_scalar_types_accepted_as_fields() -> None:
    """A record using every allowed scalar type should instantiate successfully."""

    class KitchenSink(BaseRecord, table_name="kitchen_sink"):
        a_str: str
        a_int: int
        a_float: float
        a_bool: bool
        a_bytes: bytes
        a_datetime: datetime
        opt_str: str | None = None
        opt_int: int | None = None

    record = KitchenSink(
        run_uid="uid",
        a_str="hello",
        a_int=1,
        a_float=1.0,
        a_bool=True,
        a_bytes=b"x",
        a_datetime=datetime.now(),
    )
    assert record.a_str == "hello"


def test_run_record_is_base_record_subclass() -> None:
    assert issubclass(RunRecord, BaseRecord)


def test_run_record_has_scalar_enforcement() -> None:
    """RunRecord inherits scalar enforcement from BaseRecord."""
    assert RunRecord.table_name == "runs"
    # Verify it has the expected fields
    rec = RunRecord(
        run_uid="r1",
        capability_id="cap",
        capability_table="tbl",
        entity_type="dataset",
        entity_id="ds1",
    )
    assert rec.run_uid == "r1"
    assert rec.created_at is not None
    assert rec.run_event_id is None


def test_run_record_has_flat_provenance_fields() -> None:
    rec = RunRecord(
        run_uid="r1",
        capability_id="cap",
        capability_table="tbl",
        entity_type="dataset",
        entity_id="ds1",
        user_id="alice",
        workspace_id="workspace-a",
        job_id="job-1",
        backend="ray",
        submitted_at=datetime(2024, 1, 1, tzinfo=UTC),
        completed_at=datetime(2024, 1, 2, tzinfo=UTC),
        environment="databricks",
        executor="ray",
        cluster_id="cluster-1",
        request_id="req-1",
        run_event_id="invoke-1",
    )

    dumped = rec.model_dump(mode="python")

    assert dumped["user_id"] == "alice"
    assert dumped["workspace_id"] == "workspace-a"
    assert dumped["job_id"] == "job-1"
    assert dumped["backend"] == "ray"
    assert dumped["submitted_at"] == datetime(2024, 1, 1, tzinfo=UTC)
    assert dumped["completed_at"] == datetime(2024, 1, 2, tzinfo=UTC)
    assert dumped["environment"] == "databricks"
    assert dumped["executor"] == "ray"
    assert dumped["cluster_id"] == "cluster-1"
    assert dumped["request_id"] == "req-1"
    assert dumped["run_event_id"] == "invoke-1"


def test_run_record_fields_remain_scalar() -> None:
    for field in RunRecord.model_fields.values():
        assert _is_scalar(field.annotation)


def test_run_record_forbids_extra_fields() -> None:
    with pytest.raises(pydantic.ValidationError):
        RunRecord(
            run_uid="r1",
            capability_id="cap",
            capability_table="tbl",
            entity_type="dataset",
            entity_id="ds1",
            surprise="extra",  # type: ignore[call-arg]
        )


def test_model_dump_produces_flat_dict() -> None:
    class SimpleRecord(BaseRecord, table_name="simple"):
        name: str
        score: float
        label: int | None = None

    rec = SimpleRecord(run_uid="uid1", name="test", score=0.95)
    dumped = rec.model_dump(mode="python")

    assert isinstance(dumped, dict)
    assert dumped["run_uid"] == "uid1"
    assert dumped["name"] == "test"
    assert dumped["score"] == 0.95
    assert dumped["label"] is None
    assert isinstance(dumped["created_at"], datetime)


def test_extra_fields_forbidden() -> None:
    class StrictRecord(BaseRecord, table_name="strict"):
        value: int

    with pytest.raises(pydantic.ValidationError):
        StrictRecord(run_uid="uid1", value=1, extra_field="nope")  # type: ignore[call-arg]
