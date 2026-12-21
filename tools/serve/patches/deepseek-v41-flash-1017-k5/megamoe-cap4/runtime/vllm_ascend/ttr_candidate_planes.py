"""Private numerical model instance, one fixed layer. No change to a production default."""
from functools import partial
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
from vllm.config import get_current_vllm_config
from vllm_ascend import speed_ablation_probe as probe
from vllm_ascend.quantization.methods.w4a8 import w4a8 as w4

from vllm_ascend.ttr_plane_support import load_cann_operator, load_mega_weights, repack_weights, exchange
from vllm_ascend.ttr_mega_topology_032 import Topology
from vllm_ascend.mega_native_mc2_032 import source_rows, chunk_schedule

_STATES = {}
_VERIFIED_ROWS = set()
_OBSERVED_CAPTURE = set()
_OP = torch.library.Library("ttr_model_fourplane", "DEF")

def _meta(layer, x, ids, raw_weights, common_rows, explicit_mask, active=None):
    return x.new_empty(x.shape)

def _real(layer, x, ids, raw_weights, common_rows, explicit_mask, active=None):
    s=_STATES.get(layer)
    if s is None:
        raise RuntimeError(f"Missing MegaMoE weights for layer {layer}")
    stream = torch.npu.current_stream().npu_stream
    if s.workspace_stream[0] is not None and stream != s.workspace_stream[0]:
        raise RuntimeError("Overlapping graph streams cannot share the MegaMoE workspace")
    s.workspace_stream[0] = stream
    if (x.ndim != 2 or x.shape[1] != 5120 or x.dtype != torch.bfloat16
            or ids.shape != (x.shape[0], 6) or ids.dtype != torch.int32
            or raw_weights.shape != ids.shape or raw_weights.dtype != torch.float32):
        raise ValueError("Invalid four-plane operands")

    def run(x, ids, wire, active_mask=None):
        # ACLNN receives unambiguous contiguous storage starts. Only actual
        # nonzero activation/metadata view offsets allocate a temporary
        # clone, never the retained native weight/scale/bias banks.
        def rooted(value):
            if value is not None and value.storage_offset()!=0:
                return value.clone(memory_format=torch.contiguous_format)
            return value
        x,ids,wire,active_mask=(rooted(v) for v in (x,ids,wire,active_mask))
        w=s.weights
        value,_ = s.api.mega_moe(x,ids,wire,w.w1,w.w2,s.symm,
                        l1_weights_sf=w.w1_scale,l2_weights_sf=w.w2_scale,
                        l1_bias=w.w1_scale_bias,l2_bias=w.w2_scale_bias,x_active_mask=active_mask,
                        activation='swiglu',activation_clamp=10.0,weight1_type=285,weight2_type=285)
        if value.shape!=x.shape or value.dtype!=torch.bfloat16:
            raise RuntimeError("The registered four-plane entry returned a different shape")
        probe.hit("mega_moe", layer, x.shape[0])
        return value

    key = (layer, x.shape[0], common_rows, explicit_mask)
    if key not in _VERIFIED_ROWS:
        _VERIFIED_ROWS.add(key)
        s._record('observed_rows', gathered_rows=x.shape[0], local_output_rows=x.shape[0],
            common_ep_source_rows=common_rows, explicit_all_rank_mask=explicit_mask, original_mask=active is not None,
            physical_chunks=[{'start':p,'physical':n,'actual':m} for p,n,m in chunk_schedule(x.shape[0],common_rows)],
            tp=s.topology.tp, dp=s.topology.dp)
    result = source_rows(x, ids, raw_weights, active, run, rank=s.rank,
        common_rows=common_rows, explicit_mask=explicit_mask)
    capturing = torch.npu.is_current_stream_capturing()
    kind = (layer, int(capturing))
    if kind not in _OBSERVED_CAPTURE:
        _OBSERVED_CAPTURE.add(kind)
        s._record('real_route_entry', capture=capturing, gathered_rows=x.shape[0])
    if layer == s.last_layer:
        s.workspace_stream[0] = None
    return result

def register_layers(layers):
    if tuple(sorted(_STATES)) != layers:
        raise ValueError("MegaMoE graph entries must match resident weight banks")
    for layer in layers:
        name = f"route_{layer}"
        _OP.define(f"{name}(Tensor x, Tensor ids, Tensor raw_weights, int common_rows, bool explicit_mask, Tensor? active=None) -> Tensor")
        _OP.impl(name, partial(_meta, layer), "Meta")
        _OP.impl(name, partial(_real, layer), "PrivateUse1")

class PlaneWeights:
    def __init__(self, layer_id, last_layer, native_owner):
        if layer_id in _STATES or layer_id > last_layer:
            raise ValueError("Invalid or repeated MegaMoE layer")
        self.layer_id = layer_id
        self.last_layer = last_layer
        config = get_current_vllm_config()
        if config.lora_config is not None or getattr(config.parallel_config, 'enable_eplb', False):
            raise ValueError('This isolated eight-rank path requires LoRA and live expert rebalancing disabled on the group')
        ep, tp, dp = get_ep_group(), get_tp_group(), get_dp_group()
        self.topology = Topology.from_groups(ep, tp, dp, dist.get_world_size(), dist.get_rank())
        self.rank = self.topology.ep_rank
        self.tp = tp.device_group
        self.measure_window = False
        self.window_inputs = None
        self.physical_launches = 0
        self._record('loading_operator')
        lib_path=os.environ.get('ASCEND_CUSTOM_OPP_PATH','').split(':')
        os.environ['ASCEND_CUSTOM_OPP_PATH']=':'.join([p for p in lib_path if p and p!='/trial_vendor']+['/trial_vendor'])
        self.api=load_cann_operator()
        from hashlib import sha256
        import json
        library=Path('/trial_vendor/op_api/lib/libcust_opapi.so')
        if sha256(library.read_bytes()).hexdigest()!='aedd6765f5bbdde5f231b3075f8488a3ac15c225ff63a76aa640849fe3547d09':
            raise RuntimeError('Wrong registered MegaMoe host API')
        providers=self.api._mega_moe_op_builder.load().ttr_provider()
        if len(providers)!=4 or providers[1]!=str(library) or providers[3]!=str(library):
            raise RuntimeError('The two SDK functions did not both bind the verified host')
        self._record('api_binding',ordinary_workspace=providers[0],workspace=providers[1],
                     ordinary_run=providers[2],run=providers[3],early_path=os.environ.get('ASCEND_CUSTOM_OPP_PATH',''))
        self.api.CommContextManager._ensure_loaded()
        self._record('bind_native_layer_weights')
        from vllm_ascend.mega_native_weights_032 import bind_native_weights
        self.weights, self.weight_receipt = bind_native_weights(
            native_owner, rank=self.rank, layer_id=layer_id)
        _STATES[self.layer_id] = self

    def bind_workspace(self, shared):
        if shared is None:
            self._record('create_ep_group')
            import torch_npu
            options=torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
            required_mib = self.api._get_mega_moe_ccl_buffer_size(
                ep_world_size=8, moe_expert_num=384, num_max_tokens_per_rank=768, num_topk=6,
                hidden=5120, intermediate_hidden=2304, max_recv_token_num=36864,
                dispatch_quant_mode=2, dispatch_quant_out_dtype=258, combine_quant_mode=0, combine_comm_mode=1)
            if type(required_mib) is not int or not 0 < required_mib <= 104:
                raise RuntimeError('Private expert group window is too small for the SDK budget')
            options.hccl_config={'hccl_op_expansion_mode':2, 'hccl_buffer_size':108}
            self.ep=dist.new_group(list(range(8)),backend='hccl',pg_options=options)
            assert self.ep._get_backend(torch.device('npu')).get_hccl_comm_name(self.rank,init_comm=True)
            self.symm=self.api.get_symm_buffer_for_mega_moe(self.ep,num_experts=384,num_max_tokens_per_rank=768,
                    num_topk=6,hidden=5120,intermediate_hidden=2304,max_recv_token_num=36864,
                    dispatch_quant_mode=2,dispatch_quant_out_dtype=258,combine_quant_mode=0,combine_comm_mode=1)
            self.required_mib = required_mib
            self.workspace_stream = [None]
            # Startup only: verify actual readonly mounted device binary,
            # registration, and incumbent host tiler, once per rank.
            from hashlib import sha256
            registered_files=json.loads('{"elf": {"container": "/trial_vendor/op_impl/ai_core/tbe/kernel/ascend910_93/mega_moe/MegaMoe_0571806af2505f97714a1e388fa82aba.o", "sha256": "8e1f819def4955080ed281d6c1e369828e39885d449b28f4836665941d08d0c3"}, "host_tiler": {"container": "/trial_vendor/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so", "sha256": "f93978dc82ee7d3cb5fef9feb25cedfff6ad29c2f41289f4868b512bc8d3756b"}, "registration": {"container": "/trial_vendor/op_impl/ai_core/tbe/kernel/ascend910_93/mega_moe/MegaMoe_0571806af2505f97714a1e388fa82aba.json", "sha256": "52ae0952c2ae9d8587565127f2686962e3f626fd2c226c84114f0a2211632a3d"}}')
            artifact_proof={name:sha256(Path(rec['container']).read_bytes()).hexdigest() for name,rec in registered_files.items()}
            if any(artifact_proof[name]!=rec['sha256'] for name,rec in registered_files.items()):
                raise RuntimeError('Registered paired-core MegaMoE binary/host tiler mount changed')
            registration=json.loads(Path(registered_files['registration']['container']).read_bytes())
            if registration['sha256']!=artifact_proof['elf']:
                raise RuntimeError('Installed MegaMoE registration does not pin the corrected device ELF')
            self.paired_core_artifact_proof=artifact_proof
        else:
            if self.rank != shared.rank or self.tp is not shared.tp:
                raise RuntimeError("MegaMoE layers must agree on the physical group")
            self.ep, self.symm = shared.ep, shared.symm
            self.paired_core_artifact_proof=shared.paired_core_artifact_proof
            self.workspace_stream = shared.workspace_stream
            self.required_mib = required_mib = shared.required_mib
        if self.symm.max_recv_token_num!=36864: raise RuntimeError('Device did not retain full receive capacity')
        if self.symm.ccl_buffer_size != 226492416:
            raise RuntimeError('Private expert group did not expose the two expected CCL windows')
        self._record('ready',ccl_buffer=self.symm.ccl_buffer_size,required_window_mib=required_mib,
            registered_mega_paired_core=self.paired_core_artifact_proof,
            native_weight_alias_bank=True, unchanged_combine_mode=1)

    def _record(self,phase,**fields):
        fn=Path('/loader-init')/f'init-fourplane-layer{self.layer_id}-rank{self.rank}.jsonl'
        with fn.open('a') as w:
            print(json.dumps({'rank':self.rank,'layer_id':self.layer_id,'phase':phase,**fields}),file=w,flush=True)
        if os.geteuid() == 0:
            owner = fn.parent.stat()
            os.chown(fn, owner.st_uid, owner.st_gid)
