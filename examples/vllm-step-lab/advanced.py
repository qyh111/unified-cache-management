"""TP1 offline observations for the Ascend lessons. Use a separate process per mode."""

import argparse
import json
import os
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
import torch_npu
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["mtp", "reference", "batch", "profile"])
parser.add_argument(
    "--story",
    action="store_true",
    help="Use a non-repeating continuation and inspect Worker drafts.",
)
args = parser.parse_args()
mode = args.mode
hybrid = mode in ("mtp", "reference")
model = (
    os.getenv("QWEN35_MODEL", "Qwen/Qwen3.5-0.8B")
    if hybrid
    else os.getenv("QWEN3_MODEL", "Qwen/Qwen3-0.6B")
)
options = {}
if hybrid:
    options.update(
        dtype="bfloat16", mamba_ssm_cache_dtype="float32", language_model_only=True
    )
if mode == "mtp":
    options["speculative_config"] = {
        "method": "qwen3_5_mtp",
        "num_speculative_tokens": 1,
    }
llm = LLM(
    model=model,
    tensor_parallel_size=1,
    max_model_len=1024,
    max_num_seqs=4,
    max_num_batched_tokens=128 if mode == "batch" else 1024,
    gpu_memory_utilization=0.24,
    enforce_eager=True,
    async_scheduling=False,
    enable_chunked_prefill=True,
    enable_prefix_caching=False,
    seed=0,
    **options
)
client = llm.llm_engine.engine_core
core = client.engine_core
scheduler = core.scheduler
runner = core.model_executor.driver_worker.worker.model_runner
tokenizer = llm.get_tokenizer()
rows = []
meta = dict(
    mode=mode,
    model=model,
    runner=type(runner).__name__,
    scheduler=type(scheduler).__name__,
    steps=rows,
)
schedule = scheduler.schedule
update = scheduler.update_from_output


def trace_schedule(*args, **kwargs):
    before = {key: req.num_computed_tokens for key, req in scheduler.requests.items()}
    out = schedule(*args, **kwargs)
    scheduled = dict(out.num_scheduled_tokens)
    rows.append(
        dict(
            plan=scheduled,
            before=before,
            held={
                key: scheduler.requests[key].num_computed_tokens for key in scheduled
            },
            drafts=dict(out.scheduled_spec_decode_tokens),
        )
    )
    return out


def trace_update(scheduler_output, model_runner_output, *args, **kwargs):
    rows[-1]["emitted"] = dict(
        zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids)
    )
    result = update(scheduler_output, model_runner_output, *args, **kwargs)
    rows[-1]["after"] = {
        key: req.num_computed_tokens for key, req in scheduler.requests.items()
    }
    return result


def generate(prompts, limit):
    params = SamplingParams(temperature=0, max_tokens=limit, ignore_eos=True)
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return [
        dict(
            prompt=o.prompt,
            ids=list(o.prompt_token_ids),
            outputs=list(o.outputs[0].token_ids),
            text=o.outputs[0].text,
        )
        for o in outputs
    ]


def save():
    suffix = "_story" if args.story else ""
    Path(mode + suffix + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2)
    )


if mode != "profile":
    scheduler.schedule = trace_schedule
    scheduler.update_from_output = trace_update

if hybrid:
    prompt = "The capital of France is"
    if args.story:
        prompt = (
            "In a rain-soaked market, a clockmaker opened a tiny wooden box and found"
        )
        sample = runner.sample

        def trace_sample(hidden_states, input_batch, grammar_output):
            rows[-1]["worker_ids"] = input_batch.input_ids[
                : input_batch.num_tokens
            ].tolist()
            out, sampled, rejected = sample(hidden_states, input_batch, grammar_output)
            rows[-1]["rejected"] = int(rejected[0].item())
            rows[-1]["count"] = int(sampled[0].item())
            return out, sampled, rejected

        runner.sample = trace_sample
    meta["results"] = generate([prompt], 32)
    if mode == "mtp":
        meta["proposer"] = type(runner.speculator).__name__
    ids = set(meta["results"][0]["outputs"])
    for row in rows:
        ids.update(row.get("worker_ids", []))
        for draft in row["drafts"].values():
            ids.update(draft)
        for tokens in row["emitted"].values():
            ids.update(tokens)
    meta["vocab"] = {t: tokenizer.decode([t]) for t in ids if t >= 0}

if mode == "batch":
    meta["budget"] = runner.vllm_config.scheduler_config.max_num_batched_tokens
    meta["results"] = generate(
        [
            "The capital of France is",
            {"prompt_token_ids": [785, 6722, 315, 9625, 374] * 57},
            "The capital of Italy is",
        ],
        5,
    )
    save()
    from layers import measure_layers

    measure_layers(llm, runner)

if mode == "profile":
    from performance import profile_request

    meta.update(profile_request(llm, core))

save()
client.shutdown()
print("DONE", mode, len(rows))
