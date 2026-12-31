# -*- coding: utf-8 -*-
#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Compile V1 files and per-layer rows from V2's registered transfer ranges."""

from __future__ import annotations

import hashlib
import socket
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .kv_cache_spec import RestorePolicy
from .runtime import append_shard_suffix

if TYPE_CHECKING:
    from .kv_cache_layout import UCMKVCacheLayout
    from .runtime import ParallelRank, ParallelTopology
    from .store_client import TransferBatch


@dataclass(frozen=True)
class PipelineBundle:
    bundle_id: int
    policy: RestorePolicy
    group_ids: tuple[int, ...]
    layer_ids: tuple[int, ...]
    shards: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PipelineMetadata:
    """Serializable file layout shared by all ranks in a DP replica."""

    bundles: tuple[PipelineBundle, ...]
    shard_size: int
    shard_count_table: tuple[int, ...]
    stage_hosts: tuple[str, ...]
    format_digest: str

    @property
    def block_size(self) -> int:
        return self.shard_size * max(self.shard_count_table)

    def lookup_shards(self) -> dict[RestorePolicy, tuple[tuple[int, int, int], ...]]:
        columns = defaultdict(list)
        for bundle in self.bundles:
            for head, dcp in bundle.shards:
                columns[bundle.policy].append((head, dcp, bundle.bundle_id))
        return {policy: tuple(shards) for policy, shards in columns.items()}


class PipelineBatch(NamedTuple):
    ucm_keys: tuple[bytes, ...]
    shard_indices: np.ndarray
    device_ptrs: np.ndarray
    byte_sizes: np.ndarray
    payload_bytes: int


class _GroupGeometry(NamedTuple):
    names: tuple[str, ...]
    layers: tuple[int, ...]
    sizes: tuple[int, ...]


class _RankReport(NamedTuple):
    rank: ParallelRank
    host: str
    device: int
    writers: dict[int, tuple[int, int, int, int]]
    signature: str
    geometry: dict[int, _GroupGeometry] | None


def _gather_reports(
    topology: ParallelTopology, report: _RankReport
) -> list[_RankReport]:
    """Gather only within this replica, including PCP ranks absent from handshake."""
    if topology.world_size == 1:
        return [report]
    import torch.distributed as dist
    from vllm.distributed.parallel_state import (
        get_pcp_group,
        get_pp_group,
        get_tp_group,
    )

    reports = [report]
    for size, get_group in (
        (topology.tp_size, get_tp_group),
        (topology.pcp_size, get_pcp_group),
        (topology.pp_size, get_pp_group),
    ):
        if size > 1:
            parts = [None] * size
            dist.all_gather_object(parts, reports, group=get_group().cpu_group)
            reports = [entry for part in parts for entry in part]
    return reports


class PipelineStoreLayout:
    """Only the column selections are rank-local. No addresses cross ranks."""

    def __init__(
        self,
        layout: UCMKVCacheLayout,
        topology: ParallelTopology,
        rank: ParallelRank,
        device_id: int,
    ) -> None:
        if layout.block_first_layout and len(layout.shards_by_group) > 1:
            raise ValueError(
                "UcmPipelineStore requires a single group for block-first KV"
            )
        columns: dict[int, dict[int, np.ndarray]] = {}
        geometry = {}
        writers = {}
        for group_id, store in sorted(layout.store_layouts.items()):
            group = store.group_layout
            # The range resolver flattens [block, segment] in block-major order.
            layers = group.segment_layer_ids
            if layers is None:
                layers = np.zeros(1, dtype=np.uint64)
            layers = np.tile(layers, store.local_segment_bytes.shape[0])
            sizes = store.local_segment_bytes.ravel()
            columns[group_id] = {
                int(layer): np.flatnonzero(layers == layer)
                for layer in np.unique(layers)
            }
            geometry[group_id] = _GroupGeometry(
                tuple(layer.layer_name for layer in group.layer_specs),
                tuple(map(int, layers)),
                tuple(map(int, sizes)),
            )
            writers[group_id] = (
                store.shard.head_shard,
                store.shard.dcp_shard,
                store.replica_index,
                store.replica_count,
            )

        digest = hashlib.sha256(repr(geometry).encode()).hexdigest()
        representative = rank.tp_rank == rank.pcp_rank == 0
        report = _RankReport(
            rank,
            socket.gethostname(),
            device_id,
            writers,
            digest,
            geometry if representative else None,
        )
        reports = _gather_reports(topology, report)
        self.metadata = self._build_metadata(layout, topology, reports)
        self.rows_by_layer = defaultdict(list)
        for bundle in self.metadata.bundles:
            if bundle.bundle_id >> 4 != rank.pp_rank:
                continue
            for index, layer in enumerate(bundle.layer_ids):
                members = {
                    gid: columns[gid][layer]
                    for gid in bundle.group_ids
                    if layer in columns[gid]
                }
                self.rows_by_layer[layer].append((bundle.bundle_id, index, members))

    @staticmethod
    def _build_metadata(
        layout: UCMKVCacheLayout, topology: ParallelTopology, reports: list[_RankReport]
    ) -> PipelineMetadata:
        by_stage = defaultdict(list)
        devices = defaultdict(list)
        for worker in sorted(reports, key=lambda report: report.rank):
            by_stage[worker.rank.pp_rank].append(worker)
            devices[worker.host].append(worker.device)
        for host, ids in devices.items():
            if len({i % len(ids) for i in ids}) != len(ids):
                raise ValueError(f"Cache2 device partitions collide on {host}: {ids}")

        bundles = []
        counts = [0] * (16 * topology.pp_size)
        stage_hosts = []
        max_size = 0
        fingerprint = hashlib.sha256(b"store_v1_layer_shard_v1")
        fingerprint.update(str(layout.spec.chunk_size).encode())
        for stage in range(topology.pp_size):
            workers = by_stage[stage]
            first = workers[0]
            if any(
                w.host != first.host or w.signature != first.signature for w in workers
            ):
                raise ValueError(f"PP{stage} requires one host and uniform KV geometry")
            stage_hosts.append(first.host)
            fingerprint.update(first.signature.encode())
            # Matching the ordered replica indices preserves dump_chunk_mask,
            # including the writer rotation by absolute chunk position.
            compatible = defaultdict(list)
            for group_id in first.geometry:
                policy = layout.spec.groups[group_id].restore_policy
                writer = tuple(w.writers[group_id] for w in workers)
                compatible[policy, writer].append(group_id)
            if len(compatible) > 16:
                raise ValueError(f"PP{stage} needs more than 16 pipeline bundles")
            for label, ((policy, writer), groups) in enumerate(compatible.items()):
                bundle_id = stage * 16 + label
                layer_bytes = defaultdict(int)
                for group_id in groups:
                    _, layers, sizes = first.geometry[group_id]
                    for layer, size in zip(layers, sizes, strict=True):
                        layer_bytes[layer] += size
                counts[bundle_id] = len(layer_bytes)
                max_size = max(max_size, max(layer_bytes.values()))
                shards = tuple(sorted({coords[:2] for coords in writer}))
                bundle = PipelineBundle(
                    bundle_id, policy, tuple(groups), tuple(sorted(layer_bytes)), shards
                )
                bundles.append(bundle)
                fingerprint.update(repr((bundle, writer)).encode())
        if not bundles:
            raise ValueError("UcmPipelineStore needs a persistent KV group")
        return PipelineMetadata(
            tuple(bundles),
            (max_size + 4095) // 4096 * 4096,
            tuple(counts[: bundles[-1].bundle_id + 1]),
            tuple(stage_hosts),
            fingerprint.hexdigest(),
        )

    def pack(
        self, batches: tuple[TransferBatch, ...], layer_id: int | None, max_rows: int
    ) -> tuple[PipelineBatch, ...]:
        """Pack matching group columns before splitting rows by matrix width."""
        by_group = defaultdict(list)
        for batch in batches:
            by_group[batch.group_id].append(batch)
        rows = defaultdict(list)
        layers = self.rows_by_layer if layer_id is None else (layer_id,)
        physical_keys = {}
        for layer in layers:
            for bundle_id, index, members in self.rows_by_layer.get(layer, ()):
                # State running and checkpoint are two rows for the same key.
                for targets in zip(*(by_group[gid] for gid in members), strict=True):
                    if bundle_id not in physical_keys:
                        logical = targets[0].ucm_keys
                        head, dcp = logical[0][-2:]
                        physical_keys[bundle_id] = append_shard_suffix(
                            logical, (head, dcp, bundle_id)
                        )
                    pointers = []
                    sizes = []
                    for target in targets:
                        cols = (
                            members[target.group_id]
                            if layer_id is None
                            else slice(None)
                        )
                        pointers.append(target.device_ptrs[:, cols])
                        sizes.append(target.byte_sizes[:, cols])
                    width = sum(matrix.shape[1] for matrix in pointers)
                    rows[width].append(
                        (
                            physical_keys[bundle_id],
                            index,
                            np.concatenate(pointers, axis=1),
                            np.concatenate(sizes, axis=1),
                        )
                    )
        result = []
        for parts in rows.values():
            keys = tuple(key for part in parts for key in part[0])
            indices = np.repeat([p[1] for p in parts], [len(p[0]) for p in parts])
            pointers = np.ascontiguousarray(np.concatenate([p[2] for p in parts]))
            sizes = np.ascontiguousarray(np.concatenate([p[3] for p in parts]))
            for start in range(0, len(keys), max_rows):
                section = slice(start, start + max_rows)
                result.append(
                    PipelineBatch(
                        keys[section],
                        indices[section],
                        pointers[section],
                        sizes[section],
                        int(sizes[section].sum()),
                    )
                )
        return tuple(result)
