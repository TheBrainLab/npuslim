"""Verify a Qwen3.8-Flash-Next W4A8 npuslim artifact.

Checks the quant description scope, index integrity, PLE/MTP preservation and
basic safetensors readability without loading full tensors.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import struct


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "model_dir",
        nargs="?",
        default=os.environ.get("QWEN4EXP_ARTIFACT", ""),
    )
    args = ap.parse_args()
    if not args.model_dir:
        ap.error("model_dir is required (or set QWEN4EXP_ARTIFACT)")
    root = Path(args.model_dir)

    desc_path = root / "quant_model_description.json"
    index_path = root / "model.safetensors.index.json"
    if not desc_path.exists() or not index_path.exists():
        raise SystemExit(f"missing description/index under {root}")

    desc = json.loads(desc_path.read_text())
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]

    tensor_types = {
        k: v
        for k, v in desc.items()
        if isinstance(v, str) and k not in {"version", "model_quant_type"}
    }
    counts = Counter(tensor_types.values())
    print(f"artifact: {root}")
    print(f"shards: {len(set(weight_map.values()))}, tensors: {len(weight_map)}")
    print(f"index total_size: {index['metadata'].get('total_size', 0) / 1e9:.1f} GB")
    print(f"description entries: {len(tensor_types)} {dict(counts)}")

    expected = {
        "W4A8_DYNAMIC": 48 * 512 * 3 * 4,
        "W8A8_DYNAMIC": 12 * 5 * 3,
    }
    ok = True
    for qtype, want in expected.items():
        got = counts.get(qtype, 0)
        status = "OK" if got == want else "MISMATCH"
        if got != want:
            ok = False
        print(f"  {qtype}: got={got} expected={want} [{status}]")

    ple = [k for k in tensor_types if ".ple." in k]
    ple_shards = [k for k in ple if "ngram_embedding.shard_" in k]
    ple_bad = [k for k in ple if tensor_types[k] != "FLOAT"]
    print(
        f"  PLE: tensors={len(ple)}, shards={len(ple_shards)} "
        f"(expected 128), non-FLOAT={len(ple_bad)}"
    )
    ok &= len(ple_shards) == 128 and not ple_bad

    mtp = [k for k in tensor_types if k.startswith("mtp.")]
    mtp_bad = [k for k in mtp if tensor_types[k] != "FLOAT"]
    print(f"  MTP: tensors={len(mtp)}, non-FLOAT={len(mtp_bad)}")
    ok &= bool(mtp) and not mtp_bad

    for needle, label in [
        (".linear_attn.", "GDN linear_attn"),
        (".attn_hyper_connection.", "attn_hyper_connection"),
        (".mlp_hyper_connection.", "mlp_hyper_connection"),
        (".mlp.shared_expert", "shared expert"),
        ("model.visual.", "vision"),
        ("lm_head", "lm_head"),
    ]:
        bad = [k for k in tensor_types if needle in k and tensor_types[k] != "FLOAT"]
        print(f"  {label}: non-FLOAT={len(bad)}")
        ok &= not bad

    # Scope by layer type
    per_layer = defaultdict(Counter)
    for name, qtype in tensor_types.items():
        if ".layers." in name and "model.language_model.layers." in name:
            layer = name.split("model.language_model.layers.", 1)[1].split(".", 1)[0]
            per_layer[layer][qtype] += 1
    full_layers = []
    for layer in sorted(per_layer, key=int):
        prefix = f"model.language_model.layers.{layer}.self_attn."
        if any(k.startswith(prefix) for k in tensor_types):
            full_layers.append(int(layer))
    print(f"  full-attention layers (detected): {full_layers}")

    # Check every referenced shard exists and headers are readable
    missing = [s for s in sorted(set(weight_map.values())) if not (root / s).exists()]
    print(f"  missing shards: {len(missing)}")
    ok &= not missing
    bad_headers = []
    for shard in sorted(set(weight_map.values())):
        path = root / shard
        if not path.exists():
            continue
        try:
            hdr = read_safetensors_header(path)
            if "__metadata__" in hdr:
                hdr.pop("__metadata__")
            missing_keys = set(k for k, s in weight_map.items() if s == shard) - set(hdr)
            if missing_keys:
                bad_headers.append((shard, len(missing_keys)))
        except Exception as exc:  # noqa: BLE001
            bad_headers.append((shard, str(exc)))
    print(f"  bad/incomplete shard headers: {len(bad_headers)}")
    if bad_headers:
        for item in bad_headers[:5]:
            print("    ", item)
    ok &= not bad_headers

    cfg = json.loads((root / "config.json").read_text())
    print(f"  config architectures: {cfg.get('architectures')}")
    print(f"  quantization_config present: {'quantization_config' in cfg}")

    print("RESULT:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
