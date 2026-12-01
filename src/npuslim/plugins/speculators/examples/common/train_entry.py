"""Train entry that caps NPU memory, then runs the speculators trainer."""

import os

import torch
import torch_npu

_local = int(os.environ.get("LOCAL_RANK", "0"))
_frac = float(os.environ.get("NPU_MEM_FRACTION", "0.9"))
torch.npu.set_per_process_memory_fraction(_frac, _local)
torch.npu.set_compile_mode(jit_compile=False)
torch.npu.set_mm_bmm_format_nd(True)
torch.npu.config.allow_internal_format = True

from speculators.train.cli import main  # noqa: E402
from speculators.train.config import TrainConfig  # noqa: E402

if __name__ == "__main__":
    main(TrainConfig.resolve())
