# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side record of KV transfers that pin this engine's blocks.

Every KV transfer a connector performs on behalf of a request is one entry:

* export: this engine keeps a finished request's blocks for a remote reader
  (the connector asked `request_finished()` to delay the free).
* import: a remote engine holds KV for this request (`do_remote_prefill`)
  and, once the load starts, writes into this engine's blocks.

An entry outlives its request, so a completion that arrives after the
request finished still finds it.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.request import Request


class ImportState(enum.Enum):
    # The remote holds KV for us; no local blocks are involved yet.
    PENDING = enum.auto()
    # The load is in flight and pins local blocks.
    LOADING = enum.auto()
    # The load finished (or failed); the request is not promoted yet.
    RECEIVED = enum.auto()


@dataclass
class ExportEntry:
    request: Request
    # Only a remote reader needs the blocks, so the export may be cancelled.
    # Cleared once offered.
    droppable: bool


@dataclass
class ImportEntry:
    request: Request
    state: ImportState = ImportState.PENDING
    # The request finished (e.g. was aborted) while its load was in flight.
    request_finished: bool = False
    # A clearing pause discards this KV; the request prefills locally.
    retracted: bool = False


class KVTransferLedger:
    def __init__(self) -> None:
        self._exports: dict[str, ExportEntry] = {}
        self._imports: dict[str, ImportEntry] = {}
        self._num_imports = dict.fromkeys(ImportState, 0)
        self.num_finished_imports = 0

    def open_export(self, request: Request, droppable: bool = False) -> None:
        self._exports[request.request_id] = ExportEntry(request, droppable)

    def close_export(self, request_id: str) -> None:
        self._exports.pop(request_id, None)

    def take_droppable_exports(self) -> list[Request]:
        """Exports the connector may stop holding for remote readers. Each is
        returned once; its blocks stay pinned until the connector reports it
        finished."""
        requests = []
        for entry in self._exports.values():
            if entry.droppable:
                entry.droppable = False
                requests.append(entry.request)
        return requests

    def open_import(self, request: Request) -> ImportEntry:
        entry = self._imports.get(request.request_id)
        if entry is None:
            entry = self._imports[request.request_id] = ImportEntry(request)
            self._num_imports[ImportState.PENDING] += 1
        return entry

    def import_started(self, request: Request) -> None:
        self._set_state(self.open_import(request), ImportState.LOADING)

    def import_received(self, request_id: str) -> None:
        self._set_state(self._imports[request_id], ImportState.RECEIVED)

    def close_import(self, request_id: str) -> None:
        entry = self._imports.pop(request_id, None)
        if entry is not None:
            self._num_imports[entry.state] -= 1
            if entry.request_finished:
                self.num_finished_imports -= 1

    def live_imports(self) -> list[ImportEntry]:
        """Imports of requests that have not finished, in any state."""
        return [e for e in self._imports.values() if not e.request_finished]

    def retract(self, request_id: str) -> None:
        if (entry := self._imports.get(request_id)) is not None:
            entry.retracted = True

    def is_retracted(self, request_id: str) -> bool:
        entry = self._imports.get(request_id)
        return entry is not None and entry.retracted

    def mark_finished(self, request: Request) -> None:
        self._imports[request.request_id].request_finished = True
        self.num_finished_imports += 1

    def _set_state(self, entry: ImportEntry, state: ImportState) -> None:
        self._num_imports[entry.state] -= 1
        self._num_imports[state] += 1
        entry.state = state

    def close_request(self, request_id: str) -> None:
        """Remove every entry of a request (its blocks were freed)."""
        self.close_export(request_id)
        self.close_import(request_id)

    def is_referenced(self, request_id: str) -> bool:
        """Whether any transfer still needs this request's blocks."""
        return request_id in self._exports or request_id in self._imports

    def has_retained(self) -> bool:
        """Blocks of finished requests are still pinned by a transfer."""
        return bool(self._exports) or self.num_finished_imports > 0

    def pins_blocks(self) -> bool:
        """Some transfer may still read or write local blocks. A cache reset
        or a memory release must wait for these."""
        return bool(self._exports) or self._num_imports[ImportState.LOADING] > 0

    def needs_driving(self) -> bool:
        """Some transfer needs the engine to keep stepping. A received import
        only awaits promotion, which a paused scheduler must not wait for."""
        return (
            bool(self._exports)
            or self._num_imports[ImportState.PENDING] > 0
            or self._num_imports[ImportState.LOADING] > 0
        )
