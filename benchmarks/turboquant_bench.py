# Copyright © 2026

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx

from mlx_lm import load, stream_generate
from mlx_lm.models.cache import KVCache, TurboQuantKVCache, make_prompt_cache

DEFAULT_MODEL = "mlx-community/Qwen3.5-27B-4bit"
DEFAULT_OUTPUT = Path(__file__).with_name("turboquant_results.json")
MEMORY_CONTEXTS = [1024, 4096, 8192, 16384, 32768]
QUALITY_PROMPTS = [
    "Explain quantum entanglement in simple terms.",
    "Write a Python function to find the longest palindrome substring.",
    "Translate to French: The weather is beautiful today and I would like to go for a walk.",
    "What are the main differences between TCP and UDP protocols?",
    "Continue this story: The old lighthouse keeper noticed something unusual on the horizon.",
]
SPEED_PROMPT = (
    "Write a detailed analysis of the economic impacts of renewable energy "
    "adoption in developing nations."
)


def _tokenize(tokenizer, text, *, add_special_tokens=True):
    try:
        tokens = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        tokens = tokenizer.encode(text)
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    return list(tokens)


def _prepare_prompt(tokenizer, prompt):
    if isinstance(prompt, str) and getattr(tokenizer, "has_chat_template", False):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def _make_prompt_tokens(tokenizer, target_len: int) -> mx.array:
    filler = "TurboQuant benchmark filler text about long-context reasoning. "
    tokens = []
    multiplier = 1
    while len(tokens) < target_len:
        tokens = _tokenize(
            tokenizer,
            filler * max(multiplier, target_len // 16 + 8),
            add_special_tokens=True,
        )
        multiplier *= 2
    return mx.array(tokens[:target_len], dtype=mx.uint32)


def _prefill_cache(model, prompt: mx.array, prefill_step_size: int = 2048):
    prompt_cache = make_prompt_cache(model)
    remaining = prompt
    while remaining.size > 0:
        n_to_process = min(prefill_step_size, remaining.size)
        model(remaining[:n_to_process][None], cache=prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        remaining = remaining[n_to_process:]
        mx.clear_cache()
    return prompt_cache


def _convert_to_turboquant(prompt_cache, bits: int):
    for i, cache in enumerate(prompt_cache):
        if isinstance(cache, KVCache) and not cache.empty():
            prompt_cache[i] = cache.to_turboquant(bits=bits)
    return prompt_cache


def _sum_nbytes(prompt_cache):
    return sum(cache.nbytes for cache in prompt_cache)


def _run_generation(model, tokenizer, prompt, **kwargs):
    prompt = _prepare_prompt(tokenizer, prompt)
    text = ""
    last = None
    start = time.perf_counter()
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        text += response.text
        last = response
    elapsed = time.perf_counter() - start
    generated_tokens = 0 if last is None else last.generation_tokens
    return text, generated_tokens, elapsed


def _memory_benchmark(model, tokenizer, bits: int, contexts):
    results = {}
    for ctx_len in contexts:
        print(f"[memory] context={ctx_len}", flush=True)
        prompt = _make_prompt_tokens(tokenizer, ctx_len)
        prompt_cache = _prefill_cache(model, prompt)
        mem_std = _sum_nbytes(prompt_cache)
        prompt_cache = _convert_to_turboquant(prompt_cache, bits)
        mem_tq = _sum_nbytes(prompt_cache)
        results[str(ctx_len)] = {
            "std_mb": round(mem_std / 1e6, 3),
            "tq_mb": round(mem_tq / 1e6, 3),
            "ratio": round(mem_std / mem_tq, 4),
        }
        del prompt_cache
        del prompt
        gc.collect()
        mx.clear_cache()
    return results


def _speed_benchmark(model, tokenizer, bits: int, max_tokens: int):
    print(f"[speed] max_tokens={max_tokens}", flush=True)
    _, std_tokens, std_time = _run_generation(
        model,
        tokenizer,
        SPEED_PROMPT,
        max_tokens=max_tokens,
    )
    _, tq_tokens, tq_time = _run_generation(
        model,
        tokenizer,
        SPEED_PROMPT,
        max_tokens=max_tokens,
        kv_bits=bits,
        kv_cache_type="turboquant",
    )
    std_tok_s = 0.0 if std_time == 0 else std_tokens / std_time
    tq_tok_s = 0.0 if tq_time == 0 else tq_tokens / tq_time
    return {
        "std_tok_s": round(std_tok_s, 4),
        "tq_tok_s": round(tq_tok_s, 4),
        "slowdown_factor": round(tq_time / std_time, 4) if std_time else None,
    }


def _quality_benchmark(model, tokenizer, bits: int, max_tokens: int):
    results = {}
    for i, prompt in enumerate(QUALITY_PROMPTS, start=1):
        print(f"[quality] prompt={i}", flush=True)
        std_text, _, _ = _run_generation(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens,
        )
        tq_text, _, _ = _run_generation(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens,
            kv_bits=bits,
            kv_cache_type="turboquant",
        )
        std_tokens = _tokenize(tokenizer, std_text, add_special_tokens=False)
        tq_tokens = _tokenize(tokenizer, tq_text, add_special_tokens=False)
        min_len = min(len(std_tokens), len(tq_tokens))
        if min_len == 0:
            agreement = 0.0
        else:
            agreement = sum(
                a == b for a, b in zip(std_tokens[:min_len], tq_tokens[:min_len])
            ) / min_len
        results[f"prompt_{i}"] = {
            "token_agreement": round(agreement, 4),
            "std_first_100": std_text[:100],
            "tq_first_100": tq_text[:100],
        }
        gc.collect()
        mx.clear_cache()
    return results


def _needle_benchmark(model, tokenizer, bits: int, max_tokens: int):
    print(f"[needle] max_tokens={max_tokens}", flush=True)
    needle = "The secret code is TURBOQUANT-7742."
    haystack = "This is filler text about various topics. " * 500
    prompt = (
        f"{haystack[:2000]}\n{needle}\n{haystack[2000:]}\n\n"
        "What is the secret code mentioned earlier?"
    )
    std_text, _, _ = _run_generation(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
    )
    tq_text, _, _ = _run_generation(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
        kv_bits=bits,
        kv_cache_type="turboquant",
    )
    return {
        "std_found": needle.split()[-1].rstrip(".") in std_text,
        "tq_found": needle.split()[-1].rstrip(".") in tq_text,
    }


def _unit_metrics(bits: int):
    mx.random.seed(0)
    cache = TurboQuantKVCache(bits=bits)
    B, H, S, D = 1, 4, 32, 256
    keys = mx.random.normal((B, H, S, D))
    values = mx.random.normal((B, H, S, D))
    k_out, v_out = cache.update_and_fetch(keys, values)
    mx.eval(k_out, v_out)
    k_mse = mx.mean((keys - k_out) ** 2).item()
    v_mse = mx.mean((values - v_out) ** 2).item()
    k_var = mx.var(keys).item()

    append_cache = TurboQuantKVCache(bits=bits)
    append_cache.update_and_fetch(
        mx.random.normal((1, 4, 10, 256)),
        mx.random.normal((1, 4, 10, 256)),
    )
    append_cache.update_and_fetch(
        mx.random.normal((1, 4, 5, 256)),
        mx.random.normal((1, 4, 5, 256)),
    )

    trim_cache = TurboQuantKVCache(bits=bits)
    trim_cache.update_and_fetch(
        mx.random.normal((1, 4, 30, 256)),
        mx.random.normal((1, 4, 30, 256)),
    )
    trimmed = trim_cache.trim(10)

    empty_cache = TurboQuantKVCache(bits=bits)
    compressed_cache = TurboQuantKVCache(bits=bits)
    compressed_cache.update_and_fetch(
        mx.random.normal((1, 4, 100, 256)),
        mx.random.normal((1, 4, 100, 256)),
    )
    full_size = 2 * 1 * 4 * 100 * 256 * mx.float16.size

    return {
        "roundtrip_mse": round(max(k_mse, v_mse), 6),
        "cache_append_correct": append_cache.offset == 15,
        "offset_tracking_correct": cache.offset == 32,
        "trim_correct": trimmed == 10 and trim_cache.offset == 20,
        "empty_cache_works": empty_cache.empty(),
        "nbytes_reports_compressed": compressed_cache.nbytes < full_size,
        "relative_roundtrip_mse": round(max(k_mse / k_var, v_mse / k_var), 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark TurboQuantKVCache.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model repo or path.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path to write turboquant_results.json.",
    )
    parser.add_argument("--bits", type=int, default=3, help="TurboQuant bit width.")
    parser.add_argument(
        "--memory-contexts",
        type=int,
        nargs="*",
        default=MEMORY_CONTEXTS,
        help="Context lengths to benchmark for memory.",
    )
    parser.add_argument(
        "--speed-max-tokens",
        type=int,
        default=200,
        help="Maximum generation tokens for the speed benchmark.",
    )
    parser.add_argument(
        "--quality-max-tokens",
        type=int,
        default=150,
        help="Maximum generation tokens for each quality benchmark prompt.",
    )
    parser.add_argument(
        "--needle-max-tokens",
        type=int,
        default=50,
        help="Maximum generation tokens for the needle-in-a-haystack benchmark.",
    )
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    print(f"[load] model={args.model}", flush=True)

    results = {
        "model": args.model,
        "head_dim": 256,
        "n_kv_heads": 4,
        "n_attention_layers": 16,
        "n_total_layers": 64,
        "turboquant_bits": args.bits,
        "memory": _memory_benchmark(model, tokenizer, args.bits, args.memory_contexts),
        "speed": _speed_benchmark(model, tokenizer, args.bits, args.speed_max_tokens),
        "quality": _quality_benchmark(
            model,
            tokenizer,
            args.bits,
            args.quality_max_tokens,
        ),
        "needle_test": _needle_benchmark(
            model,
            tokenizer,
            args.bits,
            args.needle_max_tokens,
        ),
        "unit_tests": _unit_metrics(args.bits),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
