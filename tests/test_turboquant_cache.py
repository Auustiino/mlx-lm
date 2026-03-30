# Copyright © 2026

import tempfile

import mlx.core as mx

from mlx_lm.generate import maybe_compress_kv_cache
from mlx_lm.models.cache import KVCache, TurboQuantKVCache, load_prompt_cache, save_prompt_cache


def test_roundtrip_error():
    cache = TurboQuantKVCache(bits=3)
    B, H, S, D = 1, 4, 32, 256
    keys = mx.random.normal((B, H, S, D))
    values = mx.random.normal((B, H, S, D))
    k_out, v_out = cache.update_and_fetch(keys, values)
    mx.eval(k_out, v_out)

    k_mse = mx.mean((keys - k_out) ** 2).item()
    v_mse = mx.mean((values - v_out) ** 2).item()
    k_var = mx.var(keys).item()

    assert k_mse / k_var < 0.10
    assert v_mse / k_var < 0.10


def test_incremental_append():
    cache = TurboQuantKVCache(bits=3)
    B, H, D = 1, 4, 256

    k1 = mx.random.normal((B, H, 10, D))
    v1 = mx.random.normal((B, H, 10, D))
    k_out, v_out = cache.update_and_fetch(k1, v1)
    mx.eval(k_out, v_out)
    assert k_out.shape == (B, H, 10, D)
    assert cache.offset == 10

    k2 = mx.random.normal((B, H, 5, D))
    v2 = mx.random.normal((B, H, 5, D))
    k_out, v_out = cache.update_and_fetch(k2, v2)
    mx.eval(k_out, v_out)
    assert k_out.shape == (B, H, 15, D)
    assert v_out.shape == (B, H, 15, D)
    assert cache.offset == 15


def test_offset_and_mask():
    cache = TurboQuantKVCache(bits=3)
    B, H, D = 1, 4, 256

    k = mx.random.normal((B, H, 20, D))
    v = mx.random.normal((B, H, 20, D))
    cache.update_and_fetch(k, v)
    assert cache.offset == 20

    k1 = mx.random.normal((B, H, 1, D))
    v1 = mx.random.normal((B, H, 1, D))
    cache.update_and_fetch(k1, v1)
    assert cache.offset == 21
    assert cache.make_mask(1, return_array=False, window_size=None) is None


def test_trim():
    cache = TurboQuantKVCache(bits=3)
    B, H, D = 1, 4, 256

    k = mx.random.normal((B, H, 30, D))
    v = mx.random.normal((B, H, 30, D))
    cache.update_and_fetch(k, v)

    trimmed = cache.trim(10)
    assert trimmed == 10
    assert cache.offset == 20

    k1 = mx.random.normal((B, H, 1, D))
    v1 = mx.random.normal((B, H, 1, D))
    k_out, v_out = cache.update_and_fetch(k1, v1)
    mx.eval(k_out, v_out)
    assert k_out.shape == (B, H, 21, D)
    assert v_out.shape == (B, H, 21, D)


def test_empty():
    cache = TurboQuantKVCache(bits=3)
    assert cache.empty()

    k = mx.random.normal((1, 4, 5, 256))
    v = mx.random.normal((1, 4, 5, 256))
    cache.update_and_fetch(k, v)
    assert not cache.empty()


def test_nbytes_compressed():
    cache = TurboQuantKVCache(bits=3)
    B, H, S, D = 1, 4, 100, 256

    k = mx.random.normal((B, H, S, D))
    v = mx.random.normal((B, H, S, D))
    cache.update_and_fetch(k, v)
    mx.eval(cache.state)

    full_size = 2 * B * H * S * D * mx.float16.size
    assert cache.nbytes < full_size


def test_kvcache_to_turboquant():
    std = KVCache()
    B, H, D = 1, 4, 256
    k = mx.random.normal((B, H, 50, D))
    v = mx.random.normal((B, H, 50, D))
    std.update_and_fetch(k, v)
    mx.eval(std.keys, std.values)

    tq = std.to_turboquant(bits=3)
    assert tq.offset == 50
    assert not tq.empty()

    k2 = mx.random.normal((B, H, 1, D))
    v2 = mx.random.normal((B, H, 1, D))
    k_out, v_out = tq.update_and_fetch(k2, v2)
    mx.eval(k_out, v_out)
    assert k_out.shape == (B, H, 51, D)
    assert v_out.shape == (B, H, 51, D)


def test_make_mask():
    cache = TurboQuantKVCache(bits=3)
    B, H, D = 1, 4, 256
    k = mx.random.normal((B, H, 20, D))
    v = mx.random.normal((B, H, 20, D))
    cache.update_and_fetch(k, v)
    assert cache.make_mask(1, return_array=False, window_size=None) is None


def test_save_load_turboquant():
    cache = TurboQuantKVCache(bits=3)
    B, H, D = 1, 4, 256
    k = mx.random.normal((B, H, 12, D))
    v = mx.random.normal((B, H, 12, D))
    cache.update_and_fetch(k, v)

    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
        save_prompt_cache(tmp.name, [cache])
        loaded = load_prompt_cache(tmp.name)[0]

    assert isinstance(loaded, TurboQuantKVCache)
    assert loaded.offset == cache.offset
    assert loaded.turboquant_bits == cache.turboquant_bits
    assert loaded.nbytes == cache.nbytes

    k2 = mx.random.normal((B, H, 1, D))
    v2 = mx.random.normal((B, H, 1, D))
    k_out, v_out = loaded.update_and_fetch(k2, v2)
    mx.eval(k_out, v_out)
    assert k_out.shape == (B, H, 13, D)
    assert v_out.shape == (B, H, 13, D)


def test_generate_hook_converts_to_turboquant():
    cache = [KVCache()]
    k = mx.random.normal((1, 4, 10, 256))
    v = mx.random.normal((1, 4, 10, 256))
    cache[0].update_and_fetch(k, v)

    maybe_compress_kv_cache(
        cache,
        kv_cache_type="turboquant",
        quantized_kv_start=0,
        kv_group_size=64,
        kv_bits=3,
    )

    assert isinstance(cache[0], TurboQuantKVCache)
    assert cache[0].offset == 10
