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
"""Store V1 observers and asynchronous copies under Connector V2 jobs."""

from __future__ import annotations

import hashlib
import socket
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ucm.integration.vllm.cache_config import (
    configure_cache_capacity,
    configure_cache_numa,
)
from ucm.logger import init_logger

from .pipeline_store_layout import PipelineBatch, PipelineMetadata
from .store_client import JOB_ID_STRIDE, PreparedJob, StoreIOError, TransferTask

if TYPE_CHECKING:
    from ucm.store.ucmstore_v1 import Task

    from .protocol import RequestMetadata
    from .runtime import ParallelTopology, UCMRuntimeContext

logger = init_logger(__name__)


def _open_store(config):
    # Importing the pipeline binding loads its native library.
    from ucm.store.pipeline.connector import UcmPipelineStore

    return UcmPipelineStore(config)


def _store_config(
    context: UCMRuntimeContext, metadata: PipelineMetadata, device_id: int
) -> dict:
    host = socket.gethostname()
    topology = context.parallel_topology
    local_ranks = (
        metadata.stage_hosts.count(host) * topology.tp_size * topology.pcp_size
    )
    if not local_ranks:
        raise ValueError("UCM Scheduler must share a host with a PP stage")
    domain = f"{context.engine_id}_v2s1_dp{context.dp_index}_{host}"
    config = context.launch_config["store_config"].copy()
    config.update(
        unique_id=hashlib.sha256(domain.encode()).hexdigest()[:32],
        local_rank_size=local_ranks,
        device_id=device_id,
        shard_size=metadata.shard_size,
        block_size=metadata.block_size,
        shard_count_table=list(metadata.shard_count_table),
        tensor_size_list=[metadata.shard_size],
        cache_io_aggregation=False,
        posix_gc_enable=(
            device_id == -1
            and context.dp_index == 0
            and config.get("posix_gc_enable", True)
        ),
        storage_backends=[
            str(Path(path) / "v2_store_v1") for path in config["storage_backends"]
        ],
    )
    Path(config["storage_backends"][0]).mkdir(exist_ok=True)
    configure_cache_capacity(config)
    return config


class PipelineStoreSchedulerClient:
    """Route physical keys and return results in the original chunk-major order."""

    def __init__(self, context: UCMRuntimeContext, metadata: PipelineMetadata):
        config = _store_config(context, metadata, -1)
        local = _open_store(config)
        self._stores = [local]
        self._stage_store = tuple(
            int(host != socket.gethostname()) for host in metadata.stage_hosts
        )
        if any(self._stage_store):
            self._stores.append(
                _open_store(dict(config, store_pipeline="Posix", posix_gc_enable=False))
            )

    def _routes(self, keys: tuple[bytes, ...]):
        if len(self._stores) == 1:
            yield self._stores[0], range(len(keys)), keys
            return
        positions = ([], [])
        for index, key in enumerate(keys):
            positions[self._stage_store[key[-1] >> 4]].append(index)
        for store, indices in zip(self._stores, positions, strict=True):
            if indices:
                yield store, indices, [keys[i] for i in indices]

    def lookup(self, ucm_keys: tuple[bytes, ...]) -> tuple[bytes, bool]:
        hits = np.empty(len(ucm_keys), dtype=np.uint8)
        for store, indices, keys in self._routes(ucm_keys):
            hits[indices] = store.lookup(keys)
        return hits.tobytes(), False

    def lookup_on_prefix(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        end = len(ucm_keys)
        for store, indices, keys in self._routes(ucm_keys):
            first_miss = store.lookup_on_prefix(keys) + 1
            if first_miss < len(keys):
                end = min(end, indices[first_miss])
        return end - 1, False

    def lookup_on_reverse(self, ucm_keys: tuple[bytes, ...]) -> tuple[int, bool]:
        last = -1
        for store, indices, keys in self._routes(ucm_keys):
            hit = store.lookup_on_reverse(keys)
            if hit >= 0:
                last = max(last, indices[hit])
        return last, False

    def touch(self, ucm_keys: tuple[bytes, ...]) -> None:
        for store, _, keys in self._routes(ucm_keys):
            store.prefetch(keys)

    # Connector jobs still own the device pins. V1 has no admission windows.
    def prepare_load(self, ucm_keys: tuple[bytes, ...]) -> None:
        pass

    def prepare_dump(self, ucm_keys: tuple[bytes, ...]) -> bytes:
        return bytes([1]) * len(ucm_keys)

    def finish_load(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        pass

    def finish_dump(self, ucm_keys: tuple[bytes, ...], success: bool) -> None:
        pass

    def prepare_offload(self) -> tuple[bytes, ...]:
        return ()


class PipelineStoreWorkerClient:
    """One TransferTask per accepted Store task, including split bulk IO."""

    def __init__(
        self,
        context: UCMRuntimeContext,
        metadata: PipelineMetadata,
        device_id: int,
        device,
    ):
        config = _store_config(context, metadata, device_id)
        if device is not None:
            configure_cache_numa(config, device, device_id)
        self._store = _open_store(config)
        self._tasks: dict[int, tuple[TransferTask, Task]] = {}
        self._sub_job_ids = count(2, JOB_ID_STRIDE)
        # DumpQ pins all rows until the entire task has been gathered, and holds
        # them until Posix finishes. Keep half the rank's dumpable slots free so
        # back-to-back batches and concurrent hits do not starve Buffer::Get.
        ranks = config["local_rank_size"]
        slots = (config["cache_buffer_capacity_gb"] << 30) // metadata.shard_size
        reserved = config.get("cache_load_exclusive_buffer_number", 1024)
        usable = slots // ranks - (reserved + ranks - 1) // ranks
        self.max_rows = max(1, usable // 2)

    @staticmethod
    def sync_load_failures(
        requests: dict[str, RequestMetadata],
        failed: set[str],
        topology: ParallelTopology,
    ) -> None:
        # No cross-PP collective: downstream ranks may still be waiting for
        # intermediate tensors. Scheduler excludes these mixed saves for PP.
        if topology.pp_size > 1 or topology.world_size == 1:
            return
        mixed = [
            req.request_id
            for req in requests.values()
            if req.load_plans and req.dump_plans
        ]
        if not mixed:
            return
        import torch
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_pcp_group, get_tp_group

        flags = torch.tensor(
            [rid in failed for rid in mixed], dtype=torch.int32, device="cpu"
        )
        if topology.tp_size > 1:
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=get_tp_group().cpu_group)
        if topology.pcp_size > 1:
            dist.all_reduce(
                flags, op=dist.ReduceOp.MAX, group=get_pcp_group().cpu_group
            )
        failed.update(
            rid for rid, bad in zip(mixed, flags.tolist(), strict=True) if bad
        )

    def _submit(
        self,
        submit,
        job: PreparedJob,
        batches: tuple[PipelineBatch, ...],
        prerequisite_handle: int,
    ) -> TransferTask:
        (batch,) = batches
        task = TransferTask(job.job_id, next(self._sub_job_ids), prerequisite_handle)
        native = submit(
            batch.ucm_keys,
            batch.shard_indices,
            batch.device_ptrs,
            prerequisite_handle,
            tensor_sizes=batch.byte_sizes,
        )
        self._tasks[task.io_job_id] = task, native
        return task

    def load(self, job, transfer_batches, *, is_layerwise=False, prerequisite_handle=0):
        # Keep distribute_backend_load=False: State loads repeat (key, shard)
        # rows for running and checkpoint targets and rely on FIFO ordering.
        return self._submit(
            self._store.load_data, job, transfer_batches, prerequisite_handle
        )

    def dump(self, job, transfer_batches, *, is_layerwise=False, prerequisite_handle=0):
        return self._submit(
            self._store.dump_data, job, transfer_batches, prerequisite_handle
        )

    def _consume(self, task: TransferTask) -> None:
        _, native = self._tasks.pop(task.io_job_id)
        try:
            self._store.wait(native)
        except RuntimeError as exc:
            task.success = False
            raise StoreIOError(str(exc)) from exc
        task.success = True

    def wait(self, task: TransferTask) -> None:
        if task.success is None:
            self._consume(task)
        if not task.success:
            raise StoreIOError(f"Pipeline transfer {task.io_job_id} failed")

    def poll_finished(self) -> None:
        for task, native in tuple(self._tasks.values()):
            if self._store.check(native):
                try:
                    self._consume(task)
                except StoreIOError as exc:
                    # The Worker observes task.success when retiring the parent.
                    logger.error(
                        "UCM pipeline transfer %d (job %d) failed: %s",
                        task.io_job_id,
                        task.job_id,
                        exc,
                    )
                    continue

    def close(self) -> None:
        first_error = None
        for task, _ in tuple(self._tasks.values()):
            try:
                self.wait(task)
            except StoreIOError as exc:
                first_error = first_error or exc
        if first_error:
            raise first_error
