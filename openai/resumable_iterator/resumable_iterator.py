"""
OpenAI SWE Coding Challenge: Resumable Iterator

Implements a stateful iterator interface with get_state() / set_state(state):
1. ListResumableIterator — over a Python list
2. MultiFileJsonIterator — over multiple JSON array files, skipping empty files
3. Nested2DResumableIterator — over a 2D sequence of iterables, skipping empty inner lists
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Generic, Sequence, TypeVar

T = TypeVar("T")


class ResumableIterator(ABC, Generic[T]):
    """Abstract base class for resumable iterators."""

    def __iter__(self) -> "ResumableIterator[T]":
        return self

    @abstractmethod
    def __next__(self) -> T:
        ...

    @abstractmethod
    def get_state(self) -> Any:
        """Return a JSON-serializable snapshot of the current iterator position."""
        ...

    @abstractmethod
    def set_state(self, state: Any) -> None:
        """Restore iterator position from a snapshot previously returned by get_state()."""
        ...


class ListResumableIterator(ResumableIterator[T]):
    def __init__(self, items: Sequence[T]) -> None:
        self._items = items
        self._index = 0

    def __next__(self) -> T:
        if self._index >= len(self._items):
            raise StopIteration
        item = self._items[self._index]
        self._index += 1
        return item

    def get_state(self) -> dict[str, int]:
        return {"index": self._index}

    def set_state(self, state: dict[str, int]) -> None:
        idx = state["index"]
        if not isinstance(idx, int) or idx < 0 or idx > len(self._items):
            raise ValueError(f"Invalid index state: {idx}")
        self._index = idx


class MultiFileJsonIterator(ResumableIterator[Any]):
    """Iterates sequentially over JSON arrays stored across multiple files."""

    def __init__(self, file_paths: Sequence[str]) -> None:
        self._file_paths = list(file_paths)
        self._file_idx = 0
        self._item_idx = 0
        self._cached_file_idx: int | None = None
        self._cached_data: list[Any] = []

    def _load_file(self, idx: int) -> list[Any]:
        if self._cached_file_idx != idx:
            with open(self._file_paths[idx], "r", encoding="utf-8") as fh:
                content = fh.read().strip()
                data = json.loads(content) if content else []
                if not isinstance(data, list):
                    raise ValueError(f"Expected JSON array in {self._file_paths[idx]}")
            self._cached_file_idx = idx
            self._cached_data = data
        return self._cached_data

    def __next__(self) -> Any:
        while self._file_idx < len(self._file_paths):
            data = self._load_file(self._file_idx)
            if self._item_idx < len(data):
                item = data[self._item_idx]
                self._item_idx += 1
                return item
            self._file_idx += 1
            self._item_idx = 0
        raise StopIteration

    def get_state(self) -> dict[str, int]:
        return {"file_idx": self._file_idx, "item_idx": self._item_idx}

    def set_state(self, state: dict[str, int]) -> None:
        file_idx = state["file_idx"]
        item_idx = state["item_idx"]
        if file_idx < 0 or file_idx > len(self._file_paths) or item_idx < 0:
            raise ValueError(f"Invalid state: {state}")
        self._file_idx = file_idx
        self._item_idx = item_idx


class Nested2DResumableIterator(ResumableIterator[T]):
    """Resumable iterator over a 2D list (e.g., [[1, 2], [], [3]]) using composable state."""

    def __init__(self, matrix: Sequence[Sequence[T]]) -> None:
        self._rows = [ListResumableIterator(row) for row in matrix]
        self._row_idx = 0

    def __next__(self) -> T:
        while self._row_idx < len(self._rows):
            try:
                return next(self._rows[self._row_idx])
            except StopIteration:
                self._row_idx += 1
        raise StopIteration

    def get_state(self) -> dict[str, Any]:
        inner_state = (
            self._rows[self._row_idx].get_state()
            if self._row_idx < len(self._rows)
            else None
        )
        return {"row_idx": self._row_idx, "inner_state": inner_state}

    def set_state(self, state: dict[str, Any]) -> None:
        row_idx = state["row_idx"]
        inner_state = state["inner_state"]
        if row_idx < 0 or row_idx > len(self._rows):
            raise ValueError(f"Invalid row_idx: {row_idx}")
        self._row_idx = row_idx
        # Reset subsequent rows so re-iterating after rewind starts from 0
        for i in range(row_idx + 1, len(self._rows)):
            self._rows[i].set_state({"index": 0})
        if row_idx < len(self._rows) and inner_state is not None:
            self._rows[row_idx].set_state(inner_state)
