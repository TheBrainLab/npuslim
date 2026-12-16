"""Load a qualified native static package after worker device initialization.

Opt-in private runtime module. Each worker uses the installed TorchNPU
process-private installer and selector; shared OPP and SDK stay unchanged.
"""
import hashlib
import json
import os
from pathlib import Path
import time


def _audit_rank(worker):
    parallel = getattr(worker, 'parallel_config', None)
    if parallel is None or parallel.data_parallel_size == 1:
        return worker.rank

    from vllm.distributed.parallel_state import get_world_group

    # worker.rank is replica-local. The initialized world already includes DP.
    world = get_world_group()
    rank = world.rank_in_group
    if (world.world_size != parallel.world_size_across_dp
            or type(rank) is not int or not 0 <= rank < world.world_size):
        raise ValueError('Static package audit requires a valid rank in the DP-wide world group')
    return rank


def activate_after_init(worker):
    import torch
    import torch_npu
    from torch_npu.utils._dynamo import _lazy_dynamo_setup

    assert torch.npu.is_initialized()
    audit_rank = _audit_rank(worker)
    config=json.loads(Path(os.environ['R7_STATIC_PACKAGE_CONFIG']).read_text())
    entries = config.get('packages')
    if entries is None:
        entries = [{'path': config['package'], 'sha256': config['sha256']}]
    packages = {Path(entry['path']): entry['sha256'] for entry in entries}
    assert packages and len(packages) == len(entries)
    parent = next(iter(packages)).parent
    assert set(parent.glob('*.run')) == set(packages)
    for package, expected in packages.items():
        assert hashlib.sha256(package.read_bytes()).hexdigest() == expected
    _lazy_dynamo_setup()
    from npugraph_ex._acl_concrete_graph import static_kernel as sk

    assert sk._use_process_isolation
    original_opp=os.environ['ASCEND_OPP_PATH']
    before=set(sk._installed_run_pkgs)
    sk._install_run_packages(parent, worker.rank)
    assert set(packages.values()) <= sk._installed_run_pkgs
    install=sk._current_install_path
    assert install and install.resolve().is_relative_to(Path.cwd().resolve())
    # Call the same native API directly so a selection error propagates,
    # rather than being downgraded to a warning by the convenience wrapper.
    torch_npu.npu._aclnn_reselect_static_kernel_with_path(str(install))
    assert os.environ['ASCEND_OPP_PATH']==original_opp
    root=Path(config['audit_root'])
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    value=dict(completed=True,rank=audit_rank,device=str(worker.device),
        packages={str(path): digest for path, digest in packages.items()},
        installed_before=sorted(before),
        installed_after=sorted(sk._installed_run_pkgs),process_isolation=True,
        private_install_path=str(install),runtime_OPP_unchanged=True,
        selection_API_returned=True,time=time.time(),
        scope='Worker installed and selected private package; actual model dispatch requires profiling.')
    if 'package' in config:
        value.update(package=config['package'], package_sha256=config['sha256'])
    p=root/f'rank-{audit_rank}.json'
    with p.open('x')as f:json.dump(value,f,indent=2);f.write('\n')
    for path in (p,root):
        os.chown(path,config['output_owner']['uid'],config['output_owner']['gid'])
    worker._r7_static_package_audit_path = p

