"""Compare perplexity between standard KVCache and TurboQuant KVCache."""

import math
import time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, KVCache

MODEL = "mlx-community/Qwen3.5-27B-4bit"
PREFILL_TOKENS = 128  # Prefill this many tokens before measuring perplexity

TEST_TEXT = """The Industrial Revolution, which began in Britain in the late 18th century, fundamentally transformed manufacturing processes through the introduction of machine-based production. Water power and steam power replaced manual labor, leading to unprecedented increases in productivity. The textile industry was among the first to adopt these new methods, with inventions such as the spinning jenny and the power loom revolutionizing cloth production.

def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

The quantum mechanical model of the atom describes electrons not as particles orbiting a nucleus, but as probability distributions called orbitals. The Heisenberg uncertainty principle states that we cannot simultaneously know both the exact position and momentum of an electron. This wave-particle duality is a fundamental feature of quantum mechanics.

SELECT u.name, COUNT(o.id) as order_count, SUM(o.total) as total_spent
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
WHERE o.created_at >= DATE_SUB(NOW(), INTERVAL 30 DAY)
GROUP BY u.id
HAVING total_spent > 1000
ORDER BY total_spent DESC;

In 1969, Apollo 11 successfully landed humans on the Moon for the first time. Neil Armstrong and Buzz Aldrin walked on the lunar surface while Michael Collins orbited above. The mission demonstrated the extraordinary capabilities of human engineering and marked a pivotal moment in the Space Race between the United States and the Soviet Union."""


def compute_perplexity(model, tokenizer, text, cache_type="standard", kv_bits=3):
    tokens = mx.array(tokenizer.encode(text))
    n_tokens = len(tokens)

    cache = make_prompt_cache(model)

    # Step 1: prefill first PREFILL_TOKENS without measuring loss (same for all)
    prefill_size = min(PREFILL_TOKENS, n_tokens // 2)
    model(tokens[:prefill_size][None], cache=cache)
    mx.eval([c.state for c in cache])

    # Step 2: optionally convert cache
    if cache_type == "turboquant":
        for i, c in enumerate(cache):
            if isinstance(c, KVCache) and not c.empty():
                cache[i] = c.to_turboquant(bits=kv_bits)

    # Step 3: evaluate perplexity on remaining tokens
    total_nll = 0.0
    n_evaluated = 0
    chunk_size = 256
    idx = prefill_size

    while idx < n_tokens - 1:
        end = min(idx + chunk_size, n_tokens - 1)
        chunk = tokens[idx:end]
        targets = tokens[idx + 1 : end + 1]

        logits = model(chunk[None], cache=cache)
        mx.eval([c.state for c in cache])

        log_probs = logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True)
        token_log_probs = log_probs[mx.arange(len(targets)), targets]
        nll = -mx.sum(token_log_probs).item()
        total_nll += nll
        n_evaluated += len(targets)
        idx = end

    perplexity = math.exp(total_nll / n_evaluated)
    return perplexity, n_evaluated


def main():
    print(f"Loading model: {MODEL}")
    model, tokenizer = load(MODEL)
    n_tokens = len(tokenizer.encode(TEST_TEXT))
    print(f"Test text: {n_tokens} tokens, evaluating after first {PREFILL_TOKENS}\n")

    results = {}
    for label, ctype, bits in [
        ("Standard (f16 cache)", "standard", None),
        ("TurboQuant 3-bit", "turboquant", 3),
        ("TurboQuant 4-bit", "turboquant", 4),
    ]:
        mx.clear_cache()
        print(f"Running {label}...")
        t0 = time.time()
        ppl, n = compute_perplexity(model, tokenizer, TEST_TEXT, ctype, bits or 3)
        elapsed = time.time() - t0
        results[label] = (ppl, n, elapsed)
        print(f"  Perplexity: {ppl:.4f} ({n} tokens, {elapsed:.1f}s)")

    baseline = results["Standard (f16 cache)"][0]
    print("\n" + "=" * 60)
    print("PERPLEXITY COMPARISON")
    print("=" * 60)
    print(f"{'Method':<25} {'PPL':>8} {'Delta':>10} {'Rel %':>8}")
    print("-" * 60)
    for label, (ppl, n, t) in results.items():
        delta = ppl - baseline
        rel = (ppl / baseline - 1) * 100
        tag = "baseline" if delta == 0 else f"{delta:+.4f}"
        print(f"{label:<25} {ppl:>8.4f} {tag:>10} {rel:>+7.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
