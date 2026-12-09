# DeepSeek V4.1 Flash 1017 K5 on Ascend 910C

This directory archives the optimization source for the validated 1017 K5 configuration. The reference service used eight Ascend 910C devices, W4A8 weights, vLLM and vLLM Ascend runtimes derived from 0.32.0, and DSpark with five speculative tokens. The existing [1017 W4A8 recipe](https://github.com/TheBrainLab/npuslim/blob/feature/deepseek-v41-fp4fp8-to-int4/configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_g0_noshared_1017.yaml) is a separate weight-conversion reference.

| Directory | Source |
| --- | --- |
| `kernels/dense/`, `kernels/wo_a/`, `kernels/wo_b/` | Dense BF16 tail handling and the WO-A MK128 and WO-B tail kernels. |
| `kernels/wq_b/`, `kernels/qli/` | WQ-B accumulator/RoPE path and the QLI AIV priority sorter. |
| `kernels/gmm1/`, `kernels/gmm2/` | The modified CANN grouped W4A8 V31 and V14 kernel sources and their local helpers. |
| `overlays/` | Version-specific vLLM and vLLM Ascend source overlays and runtime helpers. These include dispatch, graph paths, HyperConnection scheduling and the packed MoE combine path. |

[sources.json](sources.json) records the source SHA-256 values and relative runtime destinations. The vLLM and vLLM Ascend overlays are complete source files for the reference runtime. Where noted in the manifest, the published file adds a single attribution comment to the verified source. The grouped-matmul SDK source pins describe unmodified dependencies in the reference CANN tree.

This is a source package for review and integration. It relies on a compatible CANN and TorchNPU stack, the matching vLLM and vLLM Ascend runtime, model weights, and built operator packages. The reference configuration also used registered HcPre, QLI, and WQ-B static operator packages and a compiled cache. The original eight-device validation applies to that assembled stack. This directory carries source only, without service launch files, benchmark clients, model weights, compiled operators or caches.

## Attribution

- The BF16 direct-store kernel sources derived from [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/3a35326271b069b8b5bf1a754435acd6cc91575b) retain their source attribution and [MIT license](licenses/DeepGEMM-Ascend-MIT.txt).
- The runtime overlays derived from [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) retain their upstream notices and the [Apache 2.0 license](licenses/Apache-2.0.txt).
- The Huawei CANN-derived grouped-matmul files retain their original notices and the [CANN Open Software License Agreement Version 2.0](licenses/CANN-Open-Software-2.0.txt). Those files are for use with Huawei AI Processors and software under that agreement.
