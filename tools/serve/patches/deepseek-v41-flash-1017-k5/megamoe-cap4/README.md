# DeepSeek V4.1 Flash 1017 K5 MegaMoE Cap4

This optional source overlay contains the Cap4 target-decode path from
`1017-K5-910C-integrated-20261215-r1`. It targets eight Ascend 910C dies with
TP8, EP8 and DP1. The K5 verification batch has six logical source tokens and
uses the native MC2 path. MegaMoE fuses routed dispatch, W4A8 expert computation
and return. The surrounding shared experts and packed MC2 finalizer remain the
K5 runtime's responsibility. The overlay aliases the model's existing packed
expert weights and retains the original routed path outside the supported case.

## Source and build

- `kernel/arch22/` contains the verified device build overlays. Apply them at
  the matching paths under the generated
  `build/binary/ascend910_93/src/mega_moe/op_kernel/arch22/` tree.
- `kernel/compile-cap4.sh` records the reference CANN 9.2.0 `asc_opc` invocation
  for Ascend910_9391. It expects the matching generated CANN operator tree and
  vendor tiling definitions under `/work/build`, including the generated
  `MegaMoe.py` and `MegaMoe_0571806af2505f97714a1e388fa82aba_param.json`.
  It writes the ELF and registration JSON under `/out/bin`.
- `sources.json` links the published files to the archived build and service
  input digests. In the two host attachment modules, receipt ownership follows
  the mounted output directory and unused archive paths were removed.

The device sources and SDK overlays based on CANN retain their Huawei notices
and are distributed under the [CANN Open Software License Agreement Version
2.0](../licenses/CANN-Open-Software-2.0.txt) for the use it permits. The
vLLM Ascend overlay retains its [Apache 2.0](../licenses/Apache-2.0.txt)
notice.

## Opt-in runtime wiring

Start from the prepared K5 runtime described in the [parent README](../README.md)
and use the matching CANN 9.2.1 runtime. Overlay `runtime/vllm_ascend/` onto
the installed `vllm_ascend` package. Apply `worker-hooks.patch` with `git apply`
from the vLLM Ascend source root after installing the parent K5 worker overlay.
The worker attaches the MegaMoE weight views and stream guard only when the
`mega_moe` arm is enabled.

Overlay `sdk/csrc/` and `sdk/ops/` within the installed
`cann_ops_transformer` package. Put `sdk/mega_moe_gm_layout.h` at
`/mega_moe_gm_layout.h` in the runtime container if the matching SDK include
tree does not supply that header. Supply a writable `/loader-init` for the
startup receipts.

Install the matching vendor package at `/trial_vendor`, with its host API,
host tiler, and generated Cap4 ELF and registration JSON. The runtime checks
their digests at startup. The generated files, vendor libraries, model
weights and caches are supplied by the prepared environment.

Set these options in the service environment.

```sh
# Retain the desired K5 arms and add mega_moe to their comma-separated list.
TTR_032_SPEED_ARMS=dense,wo_b,wq_b,mega_moe
TTR_032_MEGAMOE_RESIDENT_BYTES=0
TTR_032_MEGA_M6_NATIVE_CONTROL=0
R7_PACKED_MOE_OUTPUT=1
```

A zero additional-weight budget uses native weight storage. Leave
`TTR_032_MEGAMOE_LAYERS` unset. The reference startup checks for 40 eligible
target routed layers on each rank. The existing K5 launcher and 11-30
reproduction artifact keep their published configurations.

The reference integrated service was exercised on eight Ascend 910C dies.
This source overlay has source and patch checks. It does not introduce a new
device benchmark result.
