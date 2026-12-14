# DeepSeek V4.1 Flash 1017 K5 on Ascend 910C

This directory archives the optimization source for the validated 1017 K5 configuration. The reference service used eight Ascend 910C devices, W4A8 weights, vLLM and vLLM Ascend runtimes derived from 0.32.0, and DSpark with five speculative tokens. The existing [1017 W4A8 recipe](https://github.com/TheBrainLab/npuslim/blob/feature/deepseek-v41-fp4fp8-to-int4/configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_g0_noshared_1017.yaml) is a separate weight-conversion reference.

| Directory | Source |
| --- | --- |
| `kernels/dense/`, `kernels/wo_a/`, `kernels/wo_b/` | Dense BF16 tail handling and the WO-A MK128 and WO-B tail kernels. |
| `kernels/wq_b/`, `kernels/qli/` | WQ-B accumulator/RoPE path and the QLI AIV priority sorter. |
| `kernels/gmm1/`, `kernels/gmm2/` | The modified CANN grouped W4A8 V31 and V14 kernel sources and their local helpers. |
| `overlays/` | Version-specific vLLM and vLLM Ascend source overlays and runtime helpers. These include dispatch, graph paths, HyperConnection scheduling and the packed MoE combine path. |

[sources.json](sources.json) records the source SHA-256 values and relative runtime destinations. The vLLM and vLLM Ascend overlays are complete source files for the reference runtime. Where noted in the manifest, the published file adds a single attribution comment to the verified source. The grouped-matmul SDK source pins describe unmodified dependencies in the reference CANN tree.

This is a source package for review and integration. It relies on a compatible CANN and TorchNPU stack, the matching vLLM and vLLM Ascend runtime, model weights, and built operator packages. The reference configuration also used registered HcPre, QLI, and WQ-B static operator packages and a compiled cache. The original eight-device validation applies to that assembled stack. The source manifest records the published runtime sources and their target paths.

## Start the 1017 K5 service

[serve_k5.sh](serve_k5.sh) starts the reference single-node TP8 service with DSpark K=5 and one active sequence. It uses the reference [vLLM configuration](serve_k5.yaml) and [runtime environment](serve_k5.env).

Supply a prepared vLLM and vLLM Ascend 0.32.0-derived K5 image with the matching CANN and TorchNPU stack. Install the runtime overlays and registered HcPre, QLI, WQ-B and grouped-matmul artifacts at the paths used by that stack. The image also needs the native binaries and their helper files at the paths referenced by the runtime environment and the static-kernel configuration. The runtime directory maps to `/s` and supplies `lib/`, `norm.json`, `static.json` and the objects and packages those files reference. Use a model directory with all shard and tokenizer files visible inside the mount. A writable cache copy for this instance should contain the matching Triton cache for a warm start.

```bash
K5_IMAGE=local/deepseek-1017-k5:0.32 \
K5_MODEL_DIR=/path/to/1017-w4a8 \
K5_RUNTIME_DIR=/path/to/prepared-k5-runtime \
K5_TRITON_CACHE=/path/to/instance-triton-cache \
./serve_k5.sh
```

The launcher expects Ascend devices 0–7 and the host driver mounts shown in the script. It runs Docker in the foreground and binds the API to `127.0.0.1:41428` under the model alias `d7-local`. Once `GET /v1/models` lists that alias, use `--base-url http://127.0.0.1:41428` with the benchmark below.

## AA v3 speed measurement

Run [benchmark_aa_v3.py](benchmark_aa_v3.py) against a dedicated, idle 1017 K5 service. The client resets its prefix cache and sends one streaming request with no generation warmup or retries. Provide the original frozen request JSON and its expected SHA-256 from your benchmark inputs. Use the same bytes and model alias for each comparison. The request includes the 10,033-native-token prompt, seed 20271023, max reasoning, and a 65,536-token cap. Set `OPENAI_API_KEY` if the service requires authentication.

```bash
python3 benchmark_aa_v3.py \
  --base-url http://127.0.0.1:41428 \
  --request /path/to/frozen-aa-v3-request.json \
  --request-sha256 "$AA_V3_REQUEST_SHA256" \
  --output-dir ./aa-v3-result
```

The client requires a natural stop and checks the SSE usage against the service metrics. It saves the SSE stream, line timings, and Prometheus snapshots in the output directory. These artifacts can contain generated text.

- `aa_v3_output_tokens_per_second` divides native completion tokens by the time from request start to the last generated SSE content, including TTFT.
- `server_ms_per_draft_round_proxy` divides server decode time by the observed draft-round count. This estimates the mean for the natural request. Matched-workload device replay is required to measure physical verify-round latency.
- `aal` divides accepted draft tokens by draft rounds. `output_tokens_per_round_including_bonus` includes the target token.

## Attribution

- The BF16 direct-store kernel sources derived from [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/3a35326271b069b8b5bf1a754435acd6cc91575b) retain their source attribution and [MIT license](licenses/DeepGEMM-Ascend-MIT.txt).
- The runtime overlays derived from [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) retain their upstream notices and the [Apache 2.0 license](licenses/Apache-2.0.txt).
- The Huawei CANN-derived grouped-matmul files retain their original notices and the [CANN Open Software License Agreement Version 2.0](licenses/CANN-Open-Software-2.0.txt). Those files are for use with Huawei AI Processors and software under that agreement.
