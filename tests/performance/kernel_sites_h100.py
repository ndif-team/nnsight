"""Fidelity and overhead of vLLM kernel sites for one kernel family on one model.

    python kernel_sites_h100.py fa    --repo unsloth/Meta-Llama-3.1-8B-Instruct [--long 16000 32000]
    python kernel_sites_h100.py mla   --repo deepseek-ai/DeepSeek-V2-Lite
    python kernel_sites_h100.py gdn   --repo Qwen/Qwen3.5-35B-A3B --tp 2
    python kernel_sites_h100.py mamba --repo nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
    python kernel_sites_h100.py moe   --repo Qwen/Qwen3.5-35B-A3B [--tp 2 [--ep]]
    python kernel_sites_h100.py <row> --repo ... --plain      # vLLM alone, same engine arguments

Each run prints one ``RESULT {json}`` line with:

* ``bitwise``: whether a request's logits and tokens are identical with and without site reads.
* ``fidelity``: the sites against an fp32 reference (per family, see the functions below).
* ``seconds``: wall time of `REQUESTS` requests of `NEW` tokens, without site reads and with one per step.

``--plain`` times the same requests on ``vllm.LLM`` with the arguments nnsight passes it.
"""

import argparse
import json
import statistics
import time

import torch

TEXT = "The Eiffel Tower is located in the city of Paris, and the Colosseum stands in Rome. " * 6
REQUESTS, NEW, REPEATS = 32, 32, 3

#: Per family: the vLLM layer class that holds the site, and engine arguments the family needs.
ROWS = {
    "fa": {"layer": "Attention", "engine": {}},
    "mla": {"layer": "MLAAttention", "engine": {"trust_remote_code": True}},
    # On Hopper vLLM picks FlashInfer's prefill, which keeps its chunk states; the sites read the Triton/FLA kernel.
    "gdn": {"layer": "QwenGatedDeltaNetAttention", "engine": {"additional_config": {"gdn_prefill_backend": "triton"}}},
    "mamba": {"layer": "MambaMixer2", "engine": {}},
    "moe": {"layer": "MoERunner", "engine": {}},
}


def prompts(tokenizer, count: int) -> list[list[int]]:
    """`count` different prompts of about 120 tokens, as token ids."""
    return [tokenizer(f"Note {index}. {TEXT}")["input_ids"][:120] for index in range(count)]


def envoy(model, name: str):
    """The envoy at a dotted module path."""
    found = model
    for part in name.split("."):
        found = found[int(part)] if part.isdigit() else getattr(found, part)
    return found


def names(model, kind: str) -> list[str]:
    """The paths of every module of class `kind`, in forward order."""
    return [name for name, module in model._module.named_modules() if type(module).__name__ == kind]


def modules(model, kind: str) -> list:
    """The envoys of every module of class `kind`, in forward order."""
    return [envoy(model, name) for name in names(model, kind)]


def read(row: str, module):
    """The one small slice a request reads per step when timing the queried case."""
    if row in ("fa", "mla"):
        return module.kernel.probs(query=-1, heads=0)
    if row in ("gdn", "mamba"):
        return module.kernel.chunk_states(chunks=-1, heads=0)
    return module.kernel.expert_activation(tokens=-1, slot=0)


def cosine(value: torch.Tensor, expected: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(value.double().flatten(), expected.double().flatten(), dim=0))


def bitwise(model, row: str, picked: list, ids: list[int]) -> dict:
    """Run one request three times: twice without site reads and once with a read per picked module per step."""

    def run(sites: bool):
        with model.trace(ids, temperature=0.0, max_tokens=4) as tracer:
            logits = list().save()
            tokens = list().save()
            for _ in tracer.iter[:4]:
                if sites:
                    for module in picked:
                        read(row, module)
                logits.append(model.logits.clone())
                tokens.append(model.samples.item())
        return [value.cpu() for value in logits], list(tokens)

    (first, tokens), (again, _), (queried, queried_tokens) = run(False), run(False), run(True)
    return {
        "repeat_identical": all(torch.equal(a, b) for a, b in zip(first, again)),
        "queried_identical": all(torch.equal(a, b) for a, b in zip(first, queried)),
        "tokens_identical": tokens == queried_tokens,
        "max_logit_difference": max(float((a.float() - b.float()).abs().max()) for a, b in zip(first, queried)),
    }


def attention(model, picked: list, ids: list[int]) -> list[dict]:
    """Last query row at a prefill and a decode step: ``probs`` against the float64 softmax of the fp32 ``scores``."""
    with model.trace(ids, temperature=0.0, max_tokens=2) as tracer:
        rows = list().save()
        for step in tracer.iter[:2]:
            for index, module in enumerate(picked):
                kernel = module.kernel
                scores, probs, lse = kernel.scores(query=-1), kernel.probs(query=-1), kernel.lse(query=-1)
                expected = torch.softmax(scores.double(), -1)
                rows.append(
                    {
                        "module": index,
                        "step": "prefill" if step == 0 else "decode",
                        "keys": probs.shape[-1],
                        "kind": probs.provenance.kind,
                        "max_error": float((probs.double() - expected).abs().max()),
                        "cosine": cosine(probs, expected),
                        "lse_error": float((lse.double() - torch.logsumexp(scores.double(), -1)).abs().max()),
                        "row_sum_error": float((probs.double().sum(-1) - 1).abs().max()),
                    }
                )
    return list(rows)


def long_context(model, module, tokenizer, length: int) -> dict:
    """Read the last query row of every head over a `length`-token prompt, at the prefill step and the next decode step."""
    ids = (tokenizer(TEXT)["input_ids"] * (length // 100 + 1))[:length]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with model.trace(ids, temperature=0.0, max_tokens=2) as tracer:
        steps = list().save()
        for _ in tracer.iter[:2]:
            steps.append((module.kernel.probs(query=-1).clone(), module.kernel.scores(query=-1).clone()))
    seconds = time.perf_counter() - start
    result = {"tokens": length, "trace_seconds": seconds}
    for name, (probs, scores) in zip(("prefill", "decode"), steps):
        expected = torch.softmax(scores.double(), -1)
        heads, keys = probs.shape
        result[name] = {
            "shape": [heads, keys],
            "slice_megabytes": probs.numel() * probs.element_size() / 2**20,
            "full_matrix_gigabytes": heads * keys * keys * 4 / 2**30,
            "max_error": float((probs.double() - expected).abs().max()),
            "cosine": cosine(probs, expected),
        }
    return result


def recurrent(model, picked: list, ids: list[int], tokens: list[int]) -> list[dict]:
    """State after token ``t`` of a long prompt against the kernel's final state of the prompt cut after ``t``.

    The second is the kernel's own export. The first is the kernel's export when ``t`` ends a chunk, and
    otherwise the reader's fp32 recurrence from the chunk's entering state.
    """
    with model.trace(ids, temperature=0.0, max_tokens=1):
        whole = list().save()
        chunks = list().save()
        for module in picked:
            whole.append(module.kernel.states(tokens=tokens).clone())
            chunks.append(module.kernel.chunk_states().shape[0])
    rows = []
    for position, token in enumerate(tokens):
        with model.trace(ids[: token + 1], temperature=0.0, max_tokens=1):
            final = list().save()
            for module in picked:
                final.append(module.kernel.chunk_states(chunks=-1).clone())
        for index, (value, expected) in enumerate(zip(whole, final)):
            value, expected = value[position].double().cpu(), expected.double().cpu()
            rows.append(
                {
                    "module": index,
                    "token": token,
                    "chunks_in_prompt": chunks[index] - 1,
                    "relative_error": float((value - expected).abs().max() / expected.abs().max()),
                    "cosine": cosine(value, expected),
                }
            )
    return rows


def experts(model, picked: list, gates: list, ids: list[int]) -> list[dict]:
    """On one rank: activation and down-projection rows against fp32 products with the layer's own weights.

    `gates` are the routers beside the `picked` experts modules.
    """
    with model.trace(ids, temperature=0.0, max_tokens=1):
        rows = list().save()
        for index, (module, gate) in enumerate(zip(picked, gates)):
            # The last 16 tokens: the reference gathers one full weight matrix per (token, expert) pair.
            last = slice(-16, None)
            x = module.inputs[1]["hidden_states"][last].float()
            router_logits = gate.output[0][last].float()
            kernel = module.kernel
            given, activation, output = kernel.expert_input(tokens=last), kernel.expert_activation(tokens=last), kernel.expert_output(tokens=last)
            kinds = (activation.provenance.kind, output.provenance.kind)
            # vLLM routes on bf16 scores, so the fp32 order of a token's experts can differ from the kernel's slots.
            # The reference rows are computed for the token's top experts and two more, and each kernel slot is
            # compared with the candidate it is closest to; a slot holding another expert's row has an error near 1.
            top_k = activation.shape[1]
            candidates = torch.softmax(router_logits, -1).topk(top_k + 2, dim=-1).indices
            w13, w2 = module.routed_experts.w13_weight.data, module.routed_experts.w2_weight.data
            gate, up = torch.einsum("th,tcih->tci", x, w13[candidates].float()).chunk(2, dim=-1)
            every_activation = torch.nn.functional.silu(gate) * up
            every_output = torch.einsum("tci,tchi->tch", every_activation, w2[candidates].float())
            distance = (activation.float().unsqueeze(2) - every_activation.unsqueeze(1)).abs().amax(-1)  # [tokens, slot, candidate]
            match = distance.argmin(-1)
            tokens = torch.arange(x.shape[0], device=x.device).unsqueeze(1)
            expected_activation, expected_output = every_activation[tokens, match], every_output[tokens, match]
            rows.append(
                {
                    "module": index,
                    "tokens": x.shape[0],
                    "slots": top_k,
                    "distinct_experts_per_token": bool((match.sort(-1).values.diff(dim=-1) > 0).all()),
                    "kinds": kinds,
                    "input_identical": bool((given.float() == x.unsqueeze(1)).all()),
                    "activation_relative_error": float(((activation.float() - expected_activation).abs().amax(-1) / expected_activation.abs().amax(-1)).max()),
                    "activation_cosine": cosine(activation, expected_activation),
                    "output_relative_error": float(((output.float() - expected_output).abs().amax(-1) / expected_output.abs().amax(-1)).max()),
                    "output_cosine": cosine(output, expected_output),
                }
            )
    return list(rows)


def experts_across_ranks(model, picked: list, ids: list[int], path: str, ranks: int) -> list[dict]:
    """The first layer's rows on one rank (written to `path`) against the same rows assembled from several ranks."""
    with model.trace(ids, temperature=0.0, max_tokens=1):
        kernel = picked[0].kernel
        activation = kernel.expert_activation().clone().save()
        output = kernel.expert_output().float().save()
    activation, output = activation.float().cpu(), output.cpu()
    if ranks == 1:
        torch.save({"activation": activation, "output": output}, path)
        return []
    one = torch.load(path)
    # The layer's input differs in its last bits with the rank count, and vLLM routes on bf16 scores, so a token's
    # experts can sit in other slots, or differ at the edge of the top k. Each slot is compared with the one-rank
    # slot of the same token it is closest to.
    distance = (activation.unsqueeze(2) - one["activation"].unsqueeze(1)).abs().amax(-1)  # [tokens, slot, one-rank slot]
    match = distance.argmin(-1)
    tokens = torch.arange(activation.shape[0]).unsqueeze(1)
    scale = one["activation"].abs().amax(-1)[tokens, match]
    same = distance.amin(-1) / scale < 0.1
    rows = [{"slots": int(same.numel()), "slots_with_the_same_expert": int(same.sum()), "slots_in_one_rank_order": int((match == torch.arange(match.shape[1])).sum())}]
    for name, value in (("activation", activation), ("output", output)):
        expected = one[name][tokens, match]
        rows.append(
            {
                "site": name,
                "shape": list(value.shape),
                "relative_error": float(((value - expected).abs().amax(-1) / expected.abs().amax(-1))[same].max()),
                "cosine": cosine(value[same], expected[same]),
            }
        )
    return rows


def timed(run) -> float:
    run()
    seconds = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("row", choices=sorted(ROWS))
    parser.add_argument("--repo", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--long", type=int, nargs="*", default=[])
    parser.add_argument("--memory", type=float, default=0.9)
    parser.add_argument("--one-rank-file", default="/scratch/tmp/kernel-h100/experts_one_rank.pt")
    args = parser.parse_args()

    row = ROWS[args.row]
    length = max([4096, *(value + 64 for value in args.long)])
    engine = {
        **row["engine"],
        "tensor_parallel_size": args.tp,
        "gpu_memory_utilization": args.memory,
        "max_model_len": length,
        "max_num_batched_tokens": max(length, REQUESTS * 160),
    }
    if args.ep:
        engine["enable_expert_parallel"] = True
    result = {"row": args.row, "repo": args.repo, "tp": args.tp, "ep": args.ep, "gpu": torch.cuda.get_device_name(0)}

    if args.plain:
        from vllm import LLM, SamplingParams

        # The arguments nnsight's eager engine passes vLLM (modeling/vllm/vllm.py).
        llm = LLM(model=args.repo, enforce_eager=True, enable_chunked_prefill=False, enable_prefix_caching=False, **engine)
        batch = [{"prompt_token_ids": ids} for ids in prompts(llm.get_tokenizer(), REQUESTS)]
        params = SamplingParams(temperature=0.0, max_tokens=NEW)
        result["seconds"] = {"vllm": timed(lambda: llm.generate(batch, params, use_tqdm=False))}
        print("RESULT", json.dumps(result))
        return

    from nnsight.modeling.vllm import VLLM

    model = VLLM(args.repo, dispatch=True, **engine)
    every = modules(model, row["layer"])
    picked = [every[0], every[len(every) // 2], every[-1]]
    batch = prompts(model.tokenizer, REQUESTS)
    ids = batch[0]
    result["sites"] = len(every)
    result["bitwise"] = bitwise(model, args.row, picked, ids)

    if args.row in ("fa", "mla"):
        result["fidelity"] = attention(model, picked, ids)
        if args.row == "mla":
            # A prompt past 512 tokens runs through the prefill kernel; a shorter one through the decode kernel.
            result["fidelity_prefill_kernel"] = attention(model, picked, (ids * 6)[:600])
        result["long_context"] = [long_context(model, picked[1], model.tokenizer, value) for value in args.long]
    elif args.row in ("gdn", "mamba"):
        result["fidelity"] = recurrent(model, picked[:2], (ids * 3)[:300], [36, 63, 100, 127, 200, 255, 299])
    elif args.tp == 1:
        found = names(model, row["layer"])
        chosen = [found[0], found[len(found) // 2], found[-1]]
        # The router is the ``gate`` module beside the experts module.
        gates = [envoy(model, name.rsplit(".", 1)[0] + ".gate") for name in chosen]
        result["fidelity"] = experts(model, picked, gates, ids)
    if args.row == "moe":
        result["across_ranks"] = experts_across_ranks(model, every, ids, args.one_rank_file, args.tp)

    def run(sites: bool):
        with model.trace(temperature=0.0, max_tokens=NEW) as tracer:
            for request in batch:
                with tracer.invoke(request):
                    if sites:
                        for _ in tracer.iter[:NEW]:
                            read(args.row, picked[1])

    result["seconds"] = {"unqueried": timed(lambda: run(False)), "queried": timed(lambda: run(True))}
    print("RESULT", json.dumps(result))


if __name__ == "__main__":
    main()
