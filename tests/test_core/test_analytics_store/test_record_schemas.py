"""The column types of CheckMAITE's own record classes, checked against a snapshot.

A store refuses a write whose column type differs from the type already
stored in the table. A CheckMAITE release that changed the type of an
existing column would make every existing store refuse writes to that table,
so this test compares the columns of every record class defined in
``checkmaite`` with the committed snapshot, ``record_schemas.json``, and
fails on any difference:

- A changed column type, a removed column or a removed table is a breaking
  change. Add a new column or a new table instead. If the change is truly
  intended, update the snapshot deliberately, add a **Breaking** entry under
  "Removed" in ``CHANGELOG.md``, and tell users how to migrate their stores.
- A new table or a new column is allowed: regenerate the snapshot.

The snapshot holds logical types, such as ``string`` or ``timestamp (UTC)``,
not Polars types: a ``Literal`` of strings is ``string``, and the snapshot
does not hold its allowed values, since a ``Literal`` may gain a value.

Regenerate the snapshot, then review its diff before committing it::

    CHECKMAITE_UPDATE_RECORD_SCHEMAS=1 pytest tests/test_core/test_analytics_store/test_record_schemas.py
"""

import ast
import functools
import importlib
import json
import os
from pathlib import Path
from types import ModuleType

import polars as pl

import checkmaite
from checkmaite.core.analytics_store import TableRecord

SNAPSHOT = Path(__file__).with_name("record_schemas.json")
UPDATE_VARIABLE = "CHECKMAITE_UPDATE_RECORD_SCHEMAS"


def _record_class_names() -> dict[str, set[str]]:
    """The modules of ``checkmaite`` whose source defines classes with a ``table_name``, and those classes."""
    package = Path(checkmaite.__file__).parent
    found: dict[str, set[str]] = {}
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {
            node.name
            for node in tree.body
            if isinstance(node, ast.ClassDef) and any(keyword.arg == "table_name" for keyword in node.keywords)
        }
        if names:
            parts = path.relative_to(package.parent).with_suffix("").parts
            found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = names
    return found


def _defined_in(cls: type, modules: dict[str, ModuleType]) -> bool:
    """Whether ``cls`` is the class its module defines under its name, not one defined elsewhere, such as a test's."""
    module = modules.get(cls.__module__)
    if module is None:
        return False
    try:
        return functools.reduce(getattr, cls.__qualname__.split("."), module) is cls
    except AttributeError:
        return False


def _record_classes() -> dict[str, type[TableRecord]]:
    """Every concrete record class defined in ``checkmaite``, by table name."""
    names = _record_class_names()
    modules = {name: importlib.import_module(name) for name in names}
    classes: dict[str, type[TableRecord]] = {}
    pending: list[type[TableRecord]] = [TableRecord]
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        # Abstract bases name no table of their own.
        if "table_name" in vars(cls) and _defined_in(cls, modules):
            classes[cls.table_name] = cls
    found = {(cls.__module__, cls.__qualname__) for cls in classes.values()}
    expected = {(module, name) for module, module_names in names.items() for name in module_names}
    assert found == expected, f"Record classes found by import and in the source differ: {found ^ expected}"
    return classes


_LOGICAL_TYPES: dict[type[pl.DataType], str] = {
    pl.String: "string",
    pl.Int64: "int64",
    pl.Float64: "float64",
    pl.Boolean: "bool",
    pl.Binary: "binary",
    pl.Date: "date",
}


def _type_name(dtype: pl.DataType) -> str:
    """A column's logical type, which every backend can store, such as Delta Lake or Iceberg with no enum type."""
    if isinstance(dtype, pl.Datetime):
        return "timestamp" if dtype.time_zone is None else f"timestamp ({dtype.time_zone})"
    name = _LOGICAL_TYPES.get(type(dtype))
    assert name is not None, f"Column type {dtype} has no logical type: add one to _LOGICAL_TYPES deliberately."
    return name


def _current_schemas() -> dict[str, dict[str, str]]:
    return {
        table: {column: _type_name(dtype) for column, dtype in sorted(cls.polars_schema().items())}
        for table, cls in sorted(_record_classes().items())
    }


def test_record_class_columns_match_the_snapshot() -> None:
    current = _current_schemas()
    if os.environ.get(UPDATE_VARIABLE) == "1":
        SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    snapshot: dict[str, dict[str, str]] = json.loads(SNAPSHOT.read_text(encoding="utf-8"))

    shared = sorted(snapshot.keys() & current.keys())
    breaking = [f"table {table!r} was removed" for table in sorted(snapshot.keys() - current.keys())]
    breaking += [
        f"column {table}.{column} ({snapshot[table][column]}) was removed"
        for table in shared
        for column in sorted(snapshot[table].keys() - current[table].keys())
    ]
    breaking += [
        f"column {table}.{column} changed type from {snapshot[table][column]} to {current[table][column]}"
        for table in shared
        for column in sorted(snapshot[table].keys() & current[table].keys())
        if snapshot[table][column] != current[table][column]
    ]
    allowed = [f"table {table!r} is new" for table in sorted(current.keys() - snapshot.keys())]
    allowed += [
        f"column {table}.{column} ({current[table][column]}) is new"
        for table in shared
        for column in sorted(current[table].keys() - snapshot[table].keys())
    ]

    regenerate = f"{UPDATE_VARIABLE}=1 pytest tests/test_core/test_analytics_store/test_record_schemas.py"
    if breaking:
        raise AssertionError(
            "Record classes changed existing analytics store columns:\n  - "
            + "\n  - ".join(breaking)
            + "\nA store refuses writes whose column types differ from the stored ones, so after this change "
            "users' existing stores would refuse writes to these tables, and queries of a removed table or column "
            "would miss new runs. Add a new column or a new table instead. If the change is truly "
            f"intended, update the snapshot deliberately ({regenerate}), add a Breaking entry under 'Removed' in "
            "CHANGELOG.md and tell users how to migrate their stores."
            + ("\nAlso new, which is allowed:\n  - " + "\n  - ".join(allowed) if allowed else "")
        )
    if allowed:
        raise AssertionError(
            "Record classes have new analytics store tables or columns, which is allowed:\n  - "
            + "\n  - ".join(allowed)
            + f"\nRegenerate the snapshot with {regenerate} and commit it."
        )
