"""Run against falconrs --server, with an optional port argument."""
from concurrent.futures import ThreadPoolExecutor
from server import request

prompts = ["Hello", "A test", "Once upon a time", "The capital of France is"]


def complete(i):
    return request("/v1/completions", prompt=prompts[i % 4], max_tokens=3)["choices"][0]["text"]


expected = [complete(i) for i in range(4)]
with ThreadPoolExecutor(max_workers=68) as pool:
    outputs = list(pool.map(complete, range(68)))
assert outputs == expected * 17
print("68 concurrent requests matched isolated completions")
