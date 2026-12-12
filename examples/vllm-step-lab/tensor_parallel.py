"""Read per-rank dimensions with a named worker extension."""

import json
import os
from pathlib import Path


class InspectRank:
    def read_qwen_dimensions(self):
        from vllm.distributed import get_tensor_model_parallel_rank

        attention = self.model_runner.get_model().model.layers[0].self_attn
        return dict(
            rank=get_tensor_model_parallel_rank(),
            heads=attention.num_heads,
            kv_heads=attention.num_kv_heads,
            head_dim=attention.head_dim,
            qkv=list(attention.qkv_proj.weight.shape),
            output=list(attention.o_proj.weight.shape),
        )


if __name__ == "__main__":
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=os.getenv("QWEN3_MODEL", "Qwen/Qwen3-0.6B"),
        tensor_parallel_size=2,
        worker_extension_cls="tensor_parallel.InspectRank",
        max_model_len=256,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.18,
        enable_prefix_caching=False,
        enforce_eager=True,
        async_scheduling=False,
        seed=0,
    )
    result = llm.generate(
        ["The capital of France is", "1, 2, 3, 4, 5,"],
        SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
        use_tqdm=False,
    )
    record = dict(
        ranks=llm.collective_rpc("read_qwen_dimensions"),
        outputs=[list(o.outputs[0].token_ids) for o in result],
    )
    Path("tp2.json").write_text(json.dumps(record, indent=2))
    llm.llm_engine.engine_core.shutdown(timeout=35)
    print("DONE", record)
