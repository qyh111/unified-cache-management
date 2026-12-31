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
"""Store V1 subclasses of Connector V2's scheduler and worker."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ucm.integration.vllm.request_hasher import RequestHasher

from .connector_scheduler import UCMConnectorScheduler
from .connector_worker import UCMConnectorWorker
from .pipeline_store_client import (
    PipelineStoreSchedulerClient,
    PipelineStoreWorkerClient,
)
from .pipeline_store_layout import PipelineBatch, PipelineStoreLayout

if TYPE_CHECKING:
    from .kv_cache_spec import RestorePolicy, UCMKVCacheSpec
    from .protocol import RequestMetadata, UCMConnectorMetadata
    from .runtime import UCMStorageHandshake
    from .store_client import TransferBatch


class PipelineConnectorScheduler(UCMConnectorScheduler):
    """Connector scheduler backed by Store V1 Cache|Posix."""

    _supports_offload: bool = False

    def _validate_worker_handshake(
        self, first: UCMStorageHandshake, worker: UCMStorageHandshake
    ) -> None:
        super()._validate_worker_handshake(first, worker)
        if worker.pipeline != first.pipeline:
            raise ValueError("Workers disagree on pipeline store layout")

    def _init_store_scheduler(
        self,
        first: UCMStorageHandshake,
        spec: UCMKVCacheSpec,
        shards_by_policy: dict[RestorePolicy, tuple[tuple[int, int, int], ...]],
    ):
        pipeline = first.pipeline
        if pipeline is None:
            raise ValueError("Pipeline connector handshake is missing layout metadata")
        store_scheduler = PipelineStoreSchedulerClient(self.context, pipeline)
        fingerprint = f"{self.context.fingerprint}:{pipeline.format_digest}"
        chunk_hasher = RequestHasher(fingerprint).make_request_block_hasher(
            spec.chunk_size,
            num_hash_lookahead_tokens=self.context.num_hash_lookahead_tokens,
        )
        return store_scheduler, pipeline.lookup_shards(), chunk_hasher

    def _should_skip_mixed_dump(self) -> bool:
        # A PP stage cannot wait for downstream loads inside a forward hook.
        # Decide before preparing any dump so skipped jobs never pin blocks.
        return self.parallel_topology.pp_size > 1


class PipelineConnectorWorker(UCMConnectorWorker):
    """Connector worker backed by Store V1 Cache|Posix."""

    _pipeline_layout: PipelineStoreLayout | None = None

    def _init_store_worker(self, device_id: int) -> None:
        self._pipeline_layout = PipelineStoreLayout(
            self.layout, self.parallel_topology, self._parallel_rank, device_id
        )
        metadata = self._pipeline_layout.metadata
        self._cache_block_size = metadata.block_size
        self._store_worker = PipelineStoreWorkerClient(
            self.context, metadata, device_id, self._device
        )

    def get_handshake_metadata(self) -> UCMStorageHandshake | None:
        handshake = super().get_handshake_metadata()
        if handshake is None or self._pipeline_layout is None:
            return handshake
        return replace(handshake, pipeline=self._pipeline_layout.metadata)

    def _transfer_groups(
        self, batches: tuple[TransferBatch, ...], layer_id: int | None
    ) -> tuple[tuple[PipelineBatch], ...]:
        # V1 combines different logical keys into a single physical row.
        packed = self._pipeline_layout.pack(
            batches, layer_id, self._store_worker.max_rows
        )
        return tuple((batch,) for batch in packed)

    def _after_drain_loads(self, connector_metadata: UCMConnectorMetadata) -> None:
        self._store_worker.sync_load_failures(
            connector_metadata.requests,
            self._step_failed_loads(),
            self.parallel_topology,
        )

    @property
    def supports_layer_dumps(self) -> bool:
        return self.use_layerwise and super().supports_layer_dumps

    def _should_defer_layer_dump(self, request_metadata: RequestMetadata) -> bool:
        return bool(request_metadata.load_plans)

    def _submit_deferred_dumps(self, connector_metadata: UCMConnectorMetadata) -> None:
        for request_metadata in connector_metadata.requests.values():
            if request_metadata.load_plans:
                self._submit_request_dumps(request_metadata)
