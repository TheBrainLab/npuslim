"""Host route receipts, not evidence of physical graph replay."""

import json
import os
from pathlib import Path

arm = os.environ.get("TTR_032_SPEED_ARM", "native")
arms = frozenset(os.environ.get("TTR_032_SPEED_ARMS", arm).split(",")) - {"native", ""}
_hits = {}
hc_layer = None
hc_role = None
_seen = set()
_rosters = {}
_WITNESS_MODE=os.environ.get("TTR_032_ROUTE_WITNESSES","legacy")
if _WITNESS_MODE not in ("legacy","startup","off"):
    raise ValueError("Unknown production route witness mode")
_WITNESS_ENABLED=_WITNESS_MODE!="off"


def witness_enabled():
    return _WITNESS_ENABLED


def freeze_route_witnesses():
    global _WITNESS_ENABLED
    if _WITNESS_MODE!="startup" or not _WITNESS_ENABLED:
        raise ValueError("Startup route witnesses are not active")
    _WITNESS_ENABLED=False


def enabled(kind):
    return kind in arms


def _rank():
    from vllm.distributed import get_ep_group
    return get_ep_group().rank_in_group


def _owned_write(target, record, *, append=False):
    with target.open("a" if append else "w") as output:
        print(json.dumps(record, sort_keys=True), file=output)
        if os.geteuid() == 0:
            owner = target.parent.stat()
            os.fchown(output.fileno(), owner.st_uid, owner.st_gid)


def register_eligible(kind, layers):
    """Install the real successfully attached owner roster, no tested-shape whitelist.

    Each entry is an int, or (layer, role) where a layer owns multiple calls.
    External candidates can supply canonical owner names instead of layer ints.
    """
    if not enabled(kind):
        raise ValueError(f"Unexpected eligible candidate {kind}")
    keys = sorted(set((str(row[0]), str(row[1])) if isinstance(row, (tuple, list))
                      else (str(row), "") for row in layers))
    if not keys or (kind in _rosters and _rosters[kind] != keys):
        raise ValueError(f"Empty/rebound {kind} roster: {keys}")
    _rosters[kind] = keys
    rank = _rank()
    target = Path("/tmp/p") / f"speed-eligible-rank{rank}.json"
    tmp = target.with_suffix(".tmp")
    _owned_write(tmp, {"rank": rank, "eligible": _rosters})
    tmp.replace(target)


def hit(kind, layer_idx, rows=None, role=None, *, capture=None):
    if not enabled(kind):
        raise ValueError(f"Unexpected candidate route {kind} in speed arms {arms}")
    if not witness_enabled():
        return
    import torch
    if rows is None:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        rows = _EXTRA_CTX.num_tokens
    rows = int(rows) if rows is not None else None
    capturing = bool(torch.npu.is_current_stream_capturing()) if capture is None else bool(capture)
    role = role if role is not None else (hc_role if kind == "hc" else "")
    role = "" if role is None else str(role)
    source_rows = _grouped_source_rows() if kind == "m_grouped" else rows
    key = kind, str(layer_idx), rows, capturing, role, source_rows
    if key in _seen:
        return
    _seen.add(key)
    rank = _rank()
    target = Path("/tmp/p") / f"speed-capture-rank{rank}.jsonl"
    _owned_write(target, {"candidate": kind, "layer": str(layer_idx), "role": role,
                          "rows": rows, "source_rows": source_rows,
                          "capturing": capturing, "rank": rank, "calls": 1},
                 append=True)


_loaded = {}
_expected_seen = set()


def register_loaded(kind, owners):
    """Loaded contract candidates, not presumed live graph owners."""
    if not enabled(kind):
        raise ValueError(f"Unexpected loaded owner kind {kind}")
    if kind in _loaded or not owners:
        raise ValueError(f"Missing/rebound loaded contract list for {kind}")
    ids = [str(row["id"]) for row in owners]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate dense weight owner")
    _loaded[kind] = set(ids)
    rank = _rank()
    _owned_write(Path("/tmp/p") / f"speed-loaded-rank{rank}.json",
                 {"rank": rank, "kind": kind, "owners": owners})


def expect(kind, layer_idx, rows, role=None):
    """Record real pre-submit admissible activation+weight calls.

    A loaded weight need not run in one-row graph (e.g. lm_head is outside
    the captured target). Only actual contract-admitted capture calls join
    the one-row eligible runtime roster, *before* the candidate is submitted.
    """
    if not enabled(kind) or str(layer_idx) not in _loaded.get(kind, ()):
        raise ValueError(f"Candidate backend bypassed loaded owner contract: {kind}:{layer_idx}")
    import torch
    capturing = bool(torch.npu.is_current_stream_capturing())
    rows = int(rows)
    key = kind, str(layer_idx), rows, capturing, "" if role is None else str(role)
    if key not in _expected_seen:
        _expected_seen.add(key)
        rank = _rank()
        _owned_write(Path("/tmp/p") / f"speed-expect-rank{rank}.jsonl",
                     {"rank": rank, "candidate": kind, "layer": key[1], "rows": rows,
                      "capturing": capturing, "role": key[-1]}, append=True)
        if capturing and rows == 1:
            eligible = set(tuple(x) for x in _rosters.get(kind, ()))
            eligible.add((key[1], key[-1]))
            _rosters[kind] = sorted(eligible)
            root = Path("/tmp/p")
            target = root / f"speed-eligible-rank{rank}.json"
            tmp = target.with_suffix(".tmp")
            _owned_write(tmp, {"rank": rank, "eligible": _rosters})
            tmp.replace(target)
    return capturing


_grouped_loaded = None
_grouped_seen = set()


def _grouped_source_rows():
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    rows = _EXTRA_CTX.num_tokens
    if rows is None or int(rows) <= 0:
        raise ValueError("Missing physical forward-context source-row geometry")
    return int(rows)


def register_grouped_loaded(layers):
    """Weight-bank eligibility, separate from actual grouped activation capacity."""
    global _grouped_loaded
    if not enabled("m_grouped") or _grouped_loaded is not None:
        raise ValueError("Duplicate or inactive M-grouped owner registry")
    _grouped_loaded={str(layer) for layer in layers}
    if not _grouped_loaded or len(_grouped_loaded)!=len(layers):
        raise ValueError("Malformed M-grouped postload bank owner inventory")
    rank=_rank()
    _rosters["m_grouped"] = []
    root=Path("/tmp/p")
    _owned_write(root/f"speed-grouped-loaded-rank{rank}.json",
                 {"rank":rank,"eligible_loaded_layers":sorted(_grouped_loaded)})
    target=root/f"speed-eligible-rank{rank}.json"
    tmp=target.with_suffix(".tmp")
    _owned_write(tmp,{"rank":rank,"eligible":_rosters})
    tmp.replace(target)


def grouped_plan(layer, capacity, admitted):
    """Actual pre-submit GMM2 call: no counts read or timing in graph."""
    if not enabled("m_grouped"):
        raise ValueError("Unexpected M-grouped candidate dispatch")
    import torch
    source_rows=_grouped_source_rows()
    capturing=bool(torch.npu.is_current_stream_capturing())
    capacity=int(capacity)
    layer=str(layer)
    if capacity < 0 or (admitted and layer not in _grouped_loaded):
        raise ValueError("Actual M-grouped call bypassed loaded bank contract")
    key=(layer,source_rows,capacity,capturing,bool(admitted))
    if key not in _grouped_seen:
        _grouped_seen.add(key)
        rank=_rank()
        root=Path("/tmp/p")
        _owned_write(root/f"speed-grouped-plan-rank{rank}.jsonl",
            {"rank":rank,"layer":layer,"source_rows":source_rows,
             "local_capacity_rows":capacity,"capturing":capturing,
             "admitted":bool(admitted),"cube_expected":bool(admitted and capacity>0)},
            append=True)
        if capturing and source_rows==1 and admitted and capacity>0:
            expected=set(tuple(entry) for entry in _rosters["m_grouped"])
            expected.add((layer,""))
            _rosters["m_grouped"]=sorted(expected)
            target=root/f"speed-eligible-rank{rank}.json"
            tmp=target.with_suffix(".tmp")
            _owned_write(tmp,{"rank":rank,"eligible":_rosters})
            tmp.replace(target)
