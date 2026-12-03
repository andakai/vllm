# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

from vllm.v1.core.sched.kv_transfer_ledger import ImportState, KVTransferLedger


def _req(rid: str):
    return SimpleNamespace(request_id=rid)


def test_export_lifecycle():
    ledger = KVTransferLedger()
    assert not ledger.is_referenced("a") and not ledger.has_retained()
    r = _req("a")
    ledger.open_export(r)
    assert ledger.pins_blocks() and ledger.has_retained() and ledger.needs_driving()
    assert ledger.is_referenced("a")
    ledger.close_export("a")
    assert not ledger.is_referenced("a") and not ledger.has_retained()


def test_import_pending_then_loading_then_closed():
    ledger = KVTransferLedger()
    r = _req("b")
    entry = ledger.open_import(r)
    assert entry.state == ImportState.PENDING
    # A pending import does not retain finished blocks but needs driving
    # (lease renewals).
    assert ledger.needs_driving() and not ledger.has_retained()
    ledger.import_started(r)
    assert entry.state == ImportState.LOADING
    ledger.import_received("b")
    assert entry.state == ImportState.RECEIVED
    ledger.close_import("b")
    assert not ledger.is_referenced("b")


def test_finished_request_with_loading_import_is_retained():
    ledger = KVTransferLedger()
    r = _req("c")
    ledger.import_started(r)
    assert not ledger.has_retained()
    ledger.mark_finished(r)
    assert ledger.has_retained() and ledger.num_finished_imports == 1
    ledger.close_import("c")
    assert not ledger.has_retained() and not ledger.is_referenced("c")
    assert ledger.num_finished_imports == 0


def test_request_referenced_until_every_entry_closes():
    ledger = KVTransferLedger()
    r = _req("d")
    ledger.import_started(r)
    ledger.open_export(r)
    ledger.close_import("d")
    assert ledger.is_referenced("d")  # the export still pins the blocks
    ledger.close_export("d")
    assert not ledger.is_referenced("d")


def test_close_request_removes_all_and_fixes_counters():
    ledger = KVTransferLedger()
    r = _req("e")
    ledger.import_started(r)
    ledger.mark_finished(r)
    ledger.open_export(r)
    ledger.close_request("e")
    assert not ledger.is_referenced("e")
    assert not (ledger.has_retained() or ledger.pins_blocks() or ledger.needs_driving())


def test_received_import_does_not_need_driving():
    ledger = KVTransferLedger()
    r = _req("f")
    ledger.open_import(r)
    assert ledger.needs_driving()  # pending: renewals
    ledger.import_started(r)
    assert ledger.needs_driving()  # loading: completion
    ledger.import_received("f")
    assert not ledger.needs_driving()  # received: only promotion is left
    assert ledger.is_referenced("f")
    ledger.close_import("f")
    assert not ledger.is_referenced("f") and not ledger.needs_driving()


def test_take_droppable_exports_once():
    ledger = KVTransferLedger()
    ledger.open_export(_req("g"), droppable=True)
    ledger.open_export(_req("h"), droppable=True)
    ledger.open_export(_req("s"))  # e.g. an async save: not droppable
    ledger.import_started(_req("i"))
    dropped = ledger.take_droppable_exports()
    assert sorted(r.request_id for r in dropped) == ["g", "h"]
    # A dropped export still pins its blocks until the connector reports it.
    assert ledger.is_referenced("g") and ledger.has_retained()
    assert ledger.pins_blocks()
    # Dropping again does not return the same exports.
    assert ledger.take_droppable_exports() == []
    for rid in ("g", "h", "s"):
        ledger.close_export(rid)
    assert not ledger.has_retained() and ledger.needs_driving()
    assert ledger.is_referenced("i") and not ledger.is_referenced("g")


def test_retracted_import_pins_blocks_until_closed():
    ledger = KVTransferLedger()
    r = _req("m")
    ledger.import_started(r)
    assert ledger.live_imports()[0].request is r
    ledger.retract("m")
    assert ledger.is_retracted("m") and ledger.pins_blocks()
    ledger.import_received("m")
    assert ledger.is_retracted("m")
    ledger.close_import("m")
    assert not ledger.is_retracted("m") and not ledger.live_imports()
    # A finished request's import is not live.
    ledger.import_started(r)
    ledger.mark_finished(r)
    assert not ledger.live_imports()


def test_pins_blocks_only_for_loading_imports_and_exports():
    ledger = KVTransferLedger()
    r = _req("j")
    ledger.open_import(r)
    assert not ledger.pins_blocks() and ledger.needs_driving()  # pending
    ledger.import_started(r)
    assert ledger.pins_blocks()  # loading
    ledger.import_received("j")
    assert not ledger.pins_blocks()  # received
    ledger.open_export(_req("k"), droppable=True)
    assert ledger.pins_blocks()
    ledger.close_export("k")
    assert not ledger.pins_blocks()
