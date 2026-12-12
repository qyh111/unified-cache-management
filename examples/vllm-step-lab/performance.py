"""A short device trace and a separate series of uninstrumented engine steps."""

import gzip
import json
import shutil
from pathlib import Path
from time import perf_counter_ns

import torch
import torch_npu
from vllm import SamplingParams


def profile_request(llm, core):
    engine = llm.llm_engine
    params = SamplingParams(max_tokens=6, ignore_eos=True, temperature=0)
    prompt = "The capital of France is"

    def measure():
        llm.enqueue([prompt], params, use_tqdm=False)
        spans = []
        while engine.has_unfinished_requests():
            start = perf_counter_ns()
            engine.step()
            spans.append((perf_counter_ns() - start) / 1e6)
        return spans

    for _ in range(2):
        measure()
    samples = [measure() for _ in range(5)]
    Path("steps_ms.json").write_text(json.dumps(samples))

    # CPU ranges are nested. Never add a child to its inclusive parent.
    spans = []
    start_ns = 0

    def observe(obj, name):
        original = getattr(obj, name)

        def recorded(*args, **kwargs):
            begin = perf_counter_ns()
            result = original(*args, **kwargs)
            end = perf_counter_ns()
            spans.append(
                dict(
                    name=name,
                    start=(begin - start_ns) / 1e6,
                    end=(end - start_ns) / 1e6,
                )
            )
            return result

        setattr(obj, name, recorded)

    for name in ["schedule", "update_from_output"]:
        observe(core.scheduler, name)
    runner = core.model_executor.driver_worker.worker.model_runner
    for name in ["prepare_inputs", "prepare_attn", "execute_model", "sample_tokens"]:
        observe(runner, name)
    start_ns = perf_counter_ns()
    measure()
    host = list(spans)
    trace = Path("device_trace.json").absolute()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        measure()
        torch.npu.synchronize()
    prof.export_chrome_trace(str(trace))
    with trace.open("rb") as raw, gzip.open("device_trace.json.gz", "wb") as compressed:
        shutil.copyfileobj(raw, compressed)
    return dict(samples=samples, spans=host)
