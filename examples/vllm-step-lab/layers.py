"""Observe the actual first attention layer, then replay its projection offline."""

import json
from pathlib import Path

import torch
import torch_npu
from vllm import SamplingParams


def compare(reference, reconstructed):
    diff = reconstructed - reference
    return dict(
        mae=diff.abs().mean().item(),
        peak=diff.abs().max().item(),
        relative_l2=(diff.norm() / reference.norm()).item(),
    )


def measure_layers(llm, runner):
    layer = runner.get_model().model.layers[0].self_attn
    captured = {}

    def attention_hook(module, args, output):
        captured["qkv"] = [x.detach().cpu().float() for x in args[:3]]
        captured["attention"] = output.detach().cpu().float()

    def project_hook(module, args, output):
        captured["x"] = args[0].detach().clone()
        captured["y"] = output[0].detach().cpu().float()

    hooks = [
        layer.attn.register_forward_hook(attention_hook),
        layer.qkv_proj.register_forward_hook(project_hook),
    ]
    output = llm.generate(
        ["The capital of France is"],
        SamplingParams(max_tokens=1, temperature=0),
        use_tqdm=False,
    )[0]
    for hook in hooks:
        hook.remove()
    q, k, v = [x.reshape(5, -1, 128).transpose(0, 1) for x in captured["qkv"]]
    observed = captured["attention"].reshape(5, 16, 128).transpose(0, 1)
    scores = q @ k.repeat_interleave(2, dim=0).transpose(-1, -2) / 128**0.5
    mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    weights = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)
    predicted = weights @ v.repeat_interleave(2, dim=0)
    attention = dict(
        tokens=list(output.prompt_token_ids),
        output=list(output.outputs[0].token_ids),
        shapes=[list(x.shape) for x in captured["qkv"]],
        weights=weights.tolist(),
        error=compare(observed, predicted),
    )
    Path("attention.json").write_text(json.dumps(attention, indent=2))

    x = captured["x"].contiguous()
    weight = layer.qkv_proj.weight.detach()
    if weight.shape[0] == x.shape[1]:
        weight = weight.T
    weight = weight.contiguous()
    original = captured["y"]
    assert list(weight.shape) == [4096, 1024]
    qx, sx = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    qw, sw = torch_npu.npu_dynamic_quant(weight, dst_type=torch.int8)
    w8 = (
        torch_npu.npu_quant_matmul(
            qx, qw.T, sw.flatten(), pertoken_scale=sx.flatten(), output_dtype=x.dtype
        )
        .cpu()
        .float()
    )
    weight_cpu = weight.cpu().float()
    x_float = x.cpu().float()
    x8 = qx.cpu().float() * sx.cpu().float().reshape(-1, 1)
    s4 = weight_cpu.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7
    w4 = (weight_cpu / s4).round().clamp(-7, 7) * s4
    k8 = k.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / 127
    restored = (k / k8).round() * k8
    result = dict(
        input=list(x.shape),
        weight=list(weight.shape),
        dtype=str(x.dtype),
        scale=sx.cpu().flatten().tolist(),
        baseline=compare(original, x_float @ weight_cpu.T),
        w8=compare(original, w8),
        w4=compare(original, x8 @ w4.T),
        k8=compare(k, restored),
    )
    Path("quant.json").write_text(json.dumps(result, indent=2))
    print("Layer errors", attention["error"], result)
