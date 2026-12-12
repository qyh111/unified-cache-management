"""Single-process TP1 teaching probe. Tensor reads synchronize the device."""

import argparse
import inspect
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("sync", "async", "graph"))
parser.add_argument("--model", default=os.getenv("QWEN3_MODEL", "Qwen/Qwen3-0.6B"))
args = parser.parse_args()
steps = []
events = []
sources = {}
current = {}
pending = {}
prompts = ["The capital of France is", "1, 2, 3, 4, 5,"]
limits = [4, 4]


def location(method):
    method = inspect.unwrap(method)
    return [inspect.getfile(method), inspect.getsourcelines(method)[1]]


def counters(scheduler):
    return {
        key: [r.num_computed_tokens, r.num_in_flight_tokens, r.num_output_placeholders]
        for key, r in scheduler.requests.items()
    }


prepare = NPUModelRunner.prepare_inputs
attend = NPUModelRunner.prepare_attn
sample = NPUModelRunner.sample


def trace_schedule(self, *a, **kw):
    global current
    before = counters(self)
    out = schedule(self, *a, **kw)
    current = dict(
        step=len(steps) + 1,
        plan=dict(out.num_scheduled_tokens),
        finished=sorted(out.finished_req_ids),
        before=before,
    )
    steps.append(current)
    pending[id(out)] = current["step"]
    events.append(dict(event="schedule", step=current["step"], state=counters(self)))
    return out


def trace_update(self, scheduler_output, model_runner_output, *a, **kw):
    result = update(self, scheduler_output, model_runner_output, *a, **kw)
    step = pending.pop(id(scheduler_output))
    events.append(dict(event="update", step=step, state=counters(self)))
    return result


def trace_prepare(self, scheduler_output, batch_req_state, batch_desc, *a, **kw):
    batch = prepare(self, scheduler_output, batch_req_state, batch_desc, *a, **kw)
    n = batch.num_tokens
    current.update(
        ids=batch.input_ids[:n].tolist(),
        positions=batch.positions[:n].tolist(),
        reqs=list(batch.req_ids),
        starts=batch.query_start_loc[: batch.num_reqs + 1].tolist(),
        indices=batch.logits_indices.tolist(),
        mapping=batch.idx_mapping.tolist(),
        padded=int(batch.num_tokens_after_padding),
        mode=batch_desc.cg_mode.name,
    )
    return batch


def trace_attend(self, input_batch):
    blocks, slots = attend(self, input_batch)
    current.update(
        slots=slots[0, : input_batch.num_tokens].tolist(),
        blocks=blocks[0][: input_batch.num_reqs, 0].tolist(),
    )
    return blocks, slots


def trace_sample(self, hidden_states, input_batch, grammar_output):
    current["hidden"] = list(hidden_states.shape)
    return sample(self, hidden_states, input_batch, grammar_output)


llm = LLM(
    model=args.model,
    tensor_parallel_size=1,
    max_model_len=256,
    max_num_seqs=4,
    max_num_batched_tokens=256,
    gpu_memory_utilization=0.22,
    enforce_eager=args.mode != "graph",
    async_scheduling=args.mode == "async",
    enable_prefix_caching=False,
    seed=0,
)
engine = llm.llm_engine
core = engine.engine_core.engine_core
runner = core.model_executor.driver_worker.worker.model_runner
print("LAB", type(core.scheduler), type(runner), type(runner.sampler), flush=True)
assert isinstance(runner, NPUModelRunner)
runner_type = type(runner)
scheduler_type = type(core.scheduler)
schedule = scheduler_type.schedule
update = scheduler_type.update_from_output
for method in [schedule, update, prepare, attend, sample, NPUModelRunner.execute_model]:
    sources[method.__name__] = location(method)
scheduler_type.schedule = trace_schedule
scheduler_type.update_from_output = trace_update
runner_type.prepare_inputs = trace_prepare
runner_type.prepare_attn = trace_attend
runner_type.sample = trace_sample
sampler_type = type(runner.sampler)
call = sampler_type.__call__
sources["sampler"] = location(call)


def trace_logits(self, logits, input_batch, *a, **kw):
    current["logits"] = list(logits.shape)
    scores, ids = logits.float().topk(3, dim=-1)
    current.update(top=ids.tolist(), scores=scores.tolist())
    output = call(self, logits, input_batch, *a, **kw)
    current["sampled"] = output.sampled_token_ids.reshape(-1).tolist()
    return output


sampler_type.__call__ = trace_logits
tokenizer = llm.get_tokenizer()
for index, prompt in enumerate(prompts):
    llm.enqueue(
        [prompt],
        SamplingParams(temperature=0, max_tokens=limits[index], ignore_eos=True),
        use_tqdm=False,
    )
    if index == 0:
        engine.step()
outputs = llm.wait_for_completion(use_tqdm=False)
results = [
    dict(
        prompt=o.prompt,
        inputs=list(o.prompt_token_ids),
        outputs=list(o.outputs[0].token_ids),
        text=o.outputs[0].text,
    )
    for o in outputs
]
vocab = {}
for row in steps:
    if row["plan"]:
        for token in row["ids"] + sum(row["top"], []) + row["sampled"]:
            vocab[token] = tokenizer.decode([token])
config = runner.vllm_config
record = dict(
    mode=args.mode,
    steps=steps,
    events=events,
    results=results,
    vocab=vocab,
    versions={p: version(p) for p in ["vllm", "vllm-ascend", "torch", "torch-npu"]},
    sources=sources,
    model=args.model,
    block_size=config.cache_config.block_size,
    scheduler=scheduler_type.__name__,
    runner=runner_type.__name__,
    async_scheduling=config.scheduler_config.async_scheduling,
)
Path(args.mode + ".json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
engine.engine_core.shutdown()
print("DONE", results, flush=True)
