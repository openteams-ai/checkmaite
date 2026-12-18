import logging
from typing import Any

import numpy as np
import pytest

from checkmaite.core._common.datum_ids import resolve_datum_id, resolve_datum_ids, supports_content_ids


class _Dataset:
    """A dataset whose __getitem__ must never be called: IDs must not read images."""

    metadata = {"id": "ds"}

    def __init__(self, ids: list[Any], *, content: bool = False, get_metadata: bool = False) -> None:
        self._ids = ids
        self.content_calls: list[int] = []
        if content:
            self.datum_content_id = self._content_id
        if get_metadata:
            self.get_metadata = lambda index: {"id": self._ids[index]}

    def _content_id(self, index: int) -> str:
        self.content_calls.append(index)
        return f"img-{index:032x}"

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, index: int) -> Any:
        raise AssertionError("datum IDs must not read the datum")


def test_metadata_id_is_used_and_stringified() -> None:
    assert resolve_datum_id(None, 3, {"id": 7}) == ("7", "metadata")
    assert resolve_datum_id(None, 3, {"id": np.int64(7)}) == ("7", "metadata")
    assert resolve_datum_id(None, 3, {"id": "a"}) == ("a", "metadata")


@pytest.mark.parametrize("metadata", [None, {}, {"id": None}, {"id": True}, {"id": [1]}])
def test_falls_back_to_index(metadata: Any) -> None:
    assert resolve_datum_id(None, 3, metadata) == ("3", "index")


def test_content_id_only_when_asked() -> None:
    dataset = _Dataset(["a", "b"], content=True)
    assert resolve_datum_id(dataset, 1, {"id": "b"}) == ("b", "metadata")
    assert dataset.content_calls == []
    assert resolve_datum_id(dataset, 1, {"id": "b"}, use_content_id=True) == (f"img-{1:032x}", "content")


def test_content_id_requested_without_support_falls_back_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    dataset = _Dataset(["a", "b"])
    with caplog.at_level(logging.WARNING):
        ids, schemes = resolve_datum_ids(dataset, [{"id": "a"}, {"id": "b"}], use_content_id=True)
    assert (ids, schemes) == (["a", "b"], ["metadata", "metadata"])
    assert "datum_content_id" in caplog.text


def test_metadata_accessor_is_used_when_no_metadata_given() -> None:
    dataset = _Dataset(["x", "y"], get_metadata=True)
    assert resolve_datum_ids(dataset) == (["x", "y"], ["metadata", "metadata"])


def test_without_metadata_or_accessor_uses_index() -> None:
    assert resolve_datum_ids(_Dataset(["x", "y"])) == (["0", "1"], ["index", "index"])


def test_wrappers_that_do_not_forward_keep_metadata_ids_but_not_content_ids(caplog: pytest.LogCaptureFixture) -> None:
    from dataeval.data import Indices, View

    dataset = _Dataset(["a", "b", "c", "d"], content=True, get_metadata=True)
    view = View(dataset, operations=Indices([3, 1]))

    assert not supports_content_ids(view)
    # Metadata IDs come through the view's items, which the caller passes.
    with caplog.at_level(logging.WARNING):
        ids, schemes = resolve_datum_ids(view, [{"id": "d"}, {"id": "b"}], use_content_id=True)
    assert (ids, schemes) == (["d", "b"], ["metadata", "metadata"])
    assert "datum_content_id" in caplog.text
    assert dataset.content_calls == []


def test_datum_ids_do_not_import_dataeval_or_datamaite() -> None:
    import ast
    import inspect

    from checkmaite.core._common import datum_ids

    tree = ast.parse(inspect.getsource(datum_ids))
    modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names} | {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not {module for module in modules if module.split(".")[0] in {"dataeval", "datamaite"}}


def test_ids_can_be_given_without_building_metadata() -> None:
    dataset = _Dataset(["x", "y", "z"])
    assert resolve_datum_ids(dataset, metadata_ids=["a", None, "c"]) == resolve_datum_ids(
        dataset, [{"id": "a"}, None, {"id": "c"}]
    )
    with pytest.raises(ValueError, match="either datum_metadata or metadata_ids"):
        resolve_datum_ids(dataset, [{"id": "a"}], metadata_ids=["a"])


def test_ids_need_a_dataset_metadata_or_count() -> None:
    with pytest.raises(ValueError, match="needs a dataset, datum metadata or a count"):
        resolve_datum_ids(None)
    assert resolve_datum_ids(None, count=2) == (["0", "1"], ["index", "index"])
