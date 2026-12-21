"""Logical TP/DP layout for the 910C eight-EP-rank MegaMoE binary."""

from dataclasses import dataclass

import torch


PHYSICAL_ROWS = 768
PHYSICAL_PLANES = 4
EXPERTS_PER_RANK = 48
EP_SIZE = 8


@dataclass(frozen=True)
class Topology:
    tp: int
    dp: int
    ep_rank: int

    @classmethod
    def from_groups(cls, ep, tp, dp, world_size, world_rank):
        if (ep.world_size != EP_SIZE or world_size != EP_SIZE
                or tp.world_size <= 0 or EP_SIZE % tp.world_size != 0
                or dp.world_size * tp.world_size != ep.world_size):
            raise ValueError("The candidate requires eight EP ranks with four or eight routed partials")
        topology = cls(tp.world_size, dp.world_size, ep.rank_in_group)
        ep_ranks = tuple(ep.ranks)
        if (ep_ranks != tuple(range(world_size)) or world_rank != topology.ep_rank
                or (dp.rank_in_group, tp.rank_in_group) != divmod(topology.ep_rank, topology.tp)
                or tuple(tp.ranks) != ep_ranks[topology.replica * topology.tp:(topology.replica + 1) * topology.tp]
                or tuple(dp.ranks) != ep_ranks[topology.tp_rank::topology.tp]):
            raise ValueError("The TP and DP groups do not match the physical expert rank order")
        return topology

    @property
    def replica(self):
        return self.ep_rank // self.tp

    @property
    def tp_rank(self):
        return self.ep_rank % self.tp

    def rows_per_replica(self, gathered_rows):
        if gathered_rows % self.dp:
            raise ValueError("DP AllGather must provide equal padded row counts")
        return gathered_rows // self.dp

    def stripe(self, rows_per_replica, wave_start):
        wave_rows = min(self.tp * PHYSICAL_ROWS, rows_per_replica - wave_start)
        width = (wave_rows + self.tp - 1) // self.tp
        local_start = min(self.tp_rank * width, wave_rows)
        count = min(width, wave_rows - local_start)
        return self.replica * rows_per_replica + wave_start + local_start, count, width, wave_rows


def output_planes(hidden, ids, gains, topology, launch):
    """Keep the rank's native routed partial for its later shared-expert addition."""
    if topology.tp == PHYSICAL_PLANES:
        return launch(hidden, ids, gains)
    # Plane i sums rank i and rank i+4 with their original BF16 subtotal
    # rounding. Isolate each half before that sum to recover all eight
    # subtotals while reusing the qualified four-plane device binary.
    upper = ids >= PHYSICAL_PLANES * EXPERTS_PER_RANK
    lower_planes = launch(hidden, ids, gains.masked_fill(upper, 0.0))
    upper_planes = launch(hidden, ids, gains.masked_fill(~upper, 0.0))
    return torch.cat((lower_planes, upper_planes), dim=0)


def rank_local_rows(x, ids, weights, topology, launch):
    """Keep each expert owner's complete local activation and routing weights."""
    lower = topology.ep_rank * EXPERTS_PER_RANK
    plane = topology.ep_rank % PHYSICAL_PLANES
    outputs = []
    for start in range(0, x.shape[0], PHYSICAL_ROWS):
        count = min(PHYSICAL_ROWS, x.shape[0] - start)
        hidden = x.narrow(0, start, count)
        experts = ids.narrow(0, start, count)
        owned = (experts >= lower) & (experts < lower + EXPERTS_PER_RANK)
        gains = weights.narrow(0, start, count).bfloat16().float().masked_fill(~owned, 0)
        mask = None
        padding = PHYSICAL_ROWS - count
        if padding:
            topk = ids.shape[1]
            dummy = torch.arange(topk, dtype=ids.dtype, device=ids.device) + lower
            hidden = torch.cat((hidden, x.new_full((padding, x.shape[1]), 0.125)))
            experts = torch.cat((experts, dummy.expand(padding, topk)))
            gains = torch.cat((gains, weights.new_zeros((padding, topk))))
            mask = torch.cat((ids.new_ones(count, dtype=torch.int8), ids.new_zeros(padding, dtype=torch.int8)))
        values = launch(hidden, experts, gains, mask)
        outputs.append(values[plane, :count])
    if not outputs:
        return x.new_empty(x.shape)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def route_rows(x, ids, weights, topology, launch, exchange):
    """Send each actual row once per physical pass and undo the source stripes."""
    dp_rows = topology.rows_per_replica(x.shape[0])
    if not dp_rows:
        return x.new_empty((0, x.shape[1]))
    outputs = []
    for wave_start in range(0, dp_rows, topology.tp * PHYSICAL_ROWS):
        start, count, width, wave_rows = topology.stripe(dp_rows, wave_start)
        hidden = x.narrow(0, start, count)
        experts = ids.narrow(0, start, count)
        gains = weights.narrow(0, start, count).bfloat16().float()
        padding = PHYSICAL_ROWS - count
        if padding:
            topk = ids.shape[1]
            dummy = torch.arange(topk, dtype=ids.dtype, device=ids.device) + topology.ep_rank * EXPERTS_PER_RANK
            hidden = torch.cat((hidden, x.new_full((padding, x.shape[1]), 0.125)))
            experts = torch.cat((experts, dummy.expand(padding, topk)))
            gains = torch.cat((gains, weights.new_zeros((padding, topk))))
        planes = output_planes(hidden, experts, gains, topology, launch)
        if width != PHYSICAL_ROWS:
            planes = planes[:, :width].contiguous()
        received = exchange(planes)
        if received.shape != (topology.tp * width, x.shape[1]):
            raise RuntimeError("Unexpected MegaMoE exchange output shape")
        outputs.append(received[:wave_rows] if wave_rows != topology.tp * width else received)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
