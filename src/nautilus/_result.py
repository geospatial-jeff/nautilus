"""The value a run returns: the rows of a collected dataset, plus the telemetry report.

``RunResult`` wraps the emitted :class:`pyarrow.RecordBatch` es — it iterates, indexes, and
exposes ``.batches`` and ``.telemetry``. It is deliberately NOT a ``Sequence`` subclass and rejects
slicing, because a slice would return a bare list that silently drops ``.telemetry``; read the batches
via ``.batches`` or ``.to_table()`` instead. ``to_table``/``to_pylist``/``to_pydict`` are the
Arrow-first readers.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa

if TYPE_CHECKING:
    from nautilus.telemetry.report import RunReport


class RunResult:
    """The emitted batches (iterable / indexable) plus the run's ``.telemetry`` report.

    :meth:`nautilus.Dataset.run` emits its rows. Outputs that :func:`nautilus.run` writes to files emit nothing.
    """

    def __init__(self, tables: Sequence[pa.Table], telemetry: RunReport) -> None:
        self._tables = list(tables)
        self._batches: list[pa.RecordBatch] | None = None
        self.telemetry = telemetry

    @property
    def batches(self) -> list[pa.RecordBatch]:
        if self._batches is None:
            self._batches = [b for table in self._tables for b in table.to_batches()]
        return self._batches

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        return iter(self.batches)

    def __getitem__(self, index: int) -> pa.RecordBatch:
        if isinstance(index, slice):
            raise TypeError(
                "RunResult does not support slicing (it would drop .telemetry); "
                "slice .batches or use .to_table()"
            )
        return self.batches[index]

    def __len__(self) -> int:
        return len(self.batches)

    def to_table(self) -> pa.Table:
        """All emitted rows as one :class:`pyarrow.Table`. A collected dataset without rows has its columns; a run
        that emitted nothing gives an empty schemaless table."""
        # From the tables and not the batches: Arrow drops empty batches, and the columns with them.
        return pa.concat_tables(self._tables) if self._tables else pa.table({})

    def to_pylist(self) -> list[dict[str, Any]]:
        """All emitted rows as a list of ``{column: value}`` dicts."""
        return cast("list[dict[str, Any]]", self.to_table().to_pylist())

    def to_pydict(self) -> dict[str, list[Any]]:
        """All emitted rows as a column-oriented ``{column: [values]}`` dict."""
        return cast("dict[str, list[Any]]", self.to_table().to_pydict())
