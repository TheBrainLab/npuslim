"""Compare executable and runtime-relevant sections of the control rebuild."""

import hashlib
import json
import os
from pathlib import Path
import struct


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sections(raw):
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", raw)
    assert header[0][:6] == b"\x7fELF\x02\x01" and header[1:3] == (2, 0x1029)
    offset, size, count, names = header[6], header[11], header[12], header[13]
    assert size == 64 and offset + size * count <= len(raw)
    rows = [struct.unpack_from("<IIQQQQIIQQ", raw, offset + i * size) for i in range(count)]
    pool = raw[rows[names][4]:rows[names][4] + rows[names][5]]
    result = {}
    for name, kind, flags, address, pos, length, _, _, alignment, _ in rows:
        name = pool[name:].split(b"\0", 1)[0].decode()
        assert name not in result and (kind == 8 or pos + length <= len(raw))
        result[name] = dict(kind=kind, flags=flags, address=address, bytes=length,
                            alignment=alignment, sha256=None if kind == 8 else digest(raw[pos:pos + length]))
    return result


def main():
    os.umask(0o077)
    os.nice(10)
    assert not list(Path("/dev").glob("davinci*"))
    root = Path("/out/check")
    root.mkdir(exist_ok=False)
    tag = "GroupedMatmul_a0be48d01b162435398ed52e1b6182d4"
    builtin = Path("/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"
                   "/kernel/ascend910_93/ops_transformer/grouped_matmul")
    rebuilt = Path("/b")
    a, b = ((path / f"{tag}.o").read_bytes() for path in (builtin, rebuilt))
    assert digest(a) == "6cae669171bea1012ffa282cc1e39989eb198e48bca7aedca409b7196fcec7f0"
    assert digest(b) == "91c86aa998a660030f751c4918658238887729be06080e829d59a71e309030f2"
    left, right = (sections(raw) for raw in (a, b))
    changed = {name: [left.get(name), right.get(name)]
               for name in sorted(left.keys() | right.keys()) if left.get(name) != right.get(name)}
    relevant = {name: data for name, data in changed.items()
                if name.startswith((".ascend.meta.", "__CCE_")) or any(row and row["flags"] & 2 for row in data)}
    left_meta, right_meta = (json.loads((path / f"{tag}.json").read_text()) for path in (builtin, rebuilt))
    result = {"CPU_only": True, "NPU_calls": 0, "model_calls": 0,
              "sha256": [digest(a), digest(b)], "changed_sections": changed,
              "loadable_or_runtime_metadata_differences": relevant,
              "kernel_list_exact": left_meta["kernelList"] == right_meta["kernelList"],
              "manifest_keys_changed": sorted(k for k in left_meta.keys() | right_meta.keys()
                                              if left_meta.get(k) != right_meta.get(k))}
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if os.geteuid() == 0:
        owner = root.parent.stat()
        os.chown(root / "result.json", owner.st_uid, owner.st_gid)
        os.chown(root, owner.st_uid, owner.st_gid)


if __name__ == "__main__":
    main()
