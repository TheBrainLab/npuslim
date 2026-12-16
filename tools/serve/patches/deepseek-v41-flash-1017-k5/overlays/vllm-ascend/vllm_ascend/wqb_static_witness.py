"""Record process-private static ABI entries for an independent device-trace join."""

import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace


TABLE = "static_kernel/ai_core/config/ascend910_93/binary_info_config.json"
WITNESS_ROOT = Path("/tmp/p/wqb-static-witness")


def raw_shape(key):
    parts = key.split("/")
    if len(parts) != 13 or parts[:2] != ["QuantBatchMatmulV3", "d=0,p=1"]:
        return None
    if parts[5:8] != ["_", "_", "_"] or parts[9:] != ["3", "0", "0", "0"]:
        return None
    match = re.fullmatch(r"2,2,\(([0-9a-f]+),([0-9a-f]+)\),\(\),0", parts[2])
    if not match:
        return None
    m, k = (int(value, 16) for value in match.groups())
    match = re.fullmatch(r"3,2,\(([0-9a-f]+),([0-9a-f]+)\),\(\),0", parts[8])
    if not match:
        return None
    output_m, n = (int(value, 16) for value in match.groups())
    if (output_m != m or k % 16 or n % 32
            or parts[3] != f"2,1d,({n // 32:x},{k // 16:x},10,20),(),0"
            or parts[4] != f"1b,2,({n:x}),(),0"):
        return None
    return m, k, n


def lookup(value, package, expected_shapes):
    expected = set(expected_shapes)
    symbols = {}
    for entry in value["QuantBatchMatmulV3"]["staticList"]:
        if Path(entry["binPath"]).parts[0] != package.removesuffix(".run"):
            continue
        shape = raw_shape(entry["simplifiedKey"])
        if shape not in expected or shape in symbols:
            raise ValueError(f"Unexpected raw package entry: {entry['simplifiedKey']}")
        symbols[shape] = dict(kernel=entry["binDesc"]["kernelName"],
                              key=entry["simplifiedKeyWithPlatform"], binary=entry["binPath"])
    if set(symbols) != expected:
        raise ValueError(f"Raw WQ-B lookup misses {sorted(expected - set(symbols))}")
    return symbols


def activate_partitioned(worker, package, expected_shapes):
    """Install independently on each worker and record by the trace's EP identity."""
    import torch
    from native_static_package import activate_after_init
    from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

    dp, tp, ep = get_dp_group(), get_tp_group(), get_ep_group()
    d, t, e = dp.rank_in_group, tp.rank_in_group, ep.rank_in_group
    device = worker.device
    if ((dp.world_size, tp.world_size, ep.world_size) != (2, 4, 8)
            or not (0 <= d < 2 and 0 <= t < 4 and e == 4 * d + t)
            or worker.rank != t or device.type != "npu" or device.index != e
            or torch.npu.current_device() != device.index):
        raise ValueError(f"WQ-B static worker topology disagrees with its EP trace: {(d, t, e, device)}")
    owner = SimpleNamespace(rank=e, device=device)
    activate_after_init(owner)
    record_lookup(owner, package, expected_shapes,
                  topology=dict(dp=d, tp=t, ep=e, device=e, pid=os.getpid()))


def record_lookup(worker, package, expected_shapes, *, topology=None):
    from npugraph_ex._acl_concrete_graph import static_kernel

    root = Path(os.environ["R7_STATIC_PACKAGE_CONFIG"])
    config = json.loads(root.read_bytes())
    selection = {Path(item["path"]).name: item["sha256"] for item in config["packages"]}
    install = Path(static_kernel._current_install_path)
    data = (install / TABLE).read_bytes()
    symbols = lookup(json.loads(data), package, expected_shapes)
    source = Path(config["audit_root"]) / f"rank-{worker.rank}.json"
    receipt = json.loads(source.read_bytes())
    if (set(selection.values()) != set(receipt["packages"].values()) or not receipt["selection_API_returned"]
            or receipt["rank"] != worker.rank or receipt["device"] != str(worker.device)
            or Path(receipt["private_install_path"]) != install):
        raise ValueError("Static package lookup lacks its process-private install receipt")
    if topology is not None and (install.parent.name != "static_kernel_install"
                                 or install.name.rpartition("_")[2] != str(topology["pid"])):
        raise ValueError("WQ-B activation unexpectedly reused another worker's private install")
    directory = WITNESS_ROOT
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / source.name
    with target.open("x") as handle:
        witness = dict(rank=worker.rank, package=package, package_sha256=selection[package],
                       lookup_sha256=hashlib.sha256(data).hexdigest(),
                       raw_symbols=[dict(M=m, K=k, N=n, **entry)
                                    for (m, k, n), entry in sorted(symbols.items())],
                       installation=receipt)
        if topology is not None:
            witness["topology"] = topology
        json.dump(witness, handle, indent=2)
        handle.write("\n")
    uid = config["output_owner"]["uid"]
    gid = config["output_owner"]["gid"]
    os.chown(target, uid, gid)
    os.chown(directory, uid, gid)


def profile_arm(rank, arm, replay, *, phase=None):
    import torch_npu

    profiler = torch_npu.profiler
    options = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
    )
    if phase not in (None, "prefill_first", "prefill_tail"):
        raise ValueError(f"Unexpected static WQ-B trace phase: {phase}")
    label = f"l4-wqb-{arm}-ep{rank}" if phase is None else f"l4-wqb-{phase}-{arm}-ep{rank}"
    # The serving worker is a daemon. A separate CPU process parses the raw trace.
    ready = profiler.tensorboard_trace_handler("/tmp/p", worker_name=label, analyse_flag=False)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          record_shapes=True, experimental_config=options, on_trace_ready=ready):
        replay()
    raw, = Path("/tmp/p").glob(f"{label}_*_ascend_pt")
    metadata, = raw.glob("profiler_info*.json")
    info = json.loads(metadata.read_bytes())
    if not info["start_info"] or not info["end_info"]:
        raise ValueError(f"Incomplete static WQ-B device recording: {label}")
