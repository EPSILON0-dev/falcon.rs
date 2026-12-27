"""Measure native SSE throughput on a running falconrs server."""
import concurrent.futures
import json
import statistics
import sys
import threading
import time
import urllib.request

port, streams, limit = map(int, sys.argv[1:])
barrier = threading.Barrier(streams)


def generate(i):
    payload = dict(prompt=f"Chapter {100+i}: Once upon a time", n_predict=limit, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    barrier.wait()
    start = time.perf_counter()
    first = None
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = json.loads(line[5:])
            now = time.perf_counter()
            if data["stop"]:
                return start, first, now, data["tokens_predicted"]
            if first is None:
                first = now
    raise RuntimeError("Incomplete response")


with concurrent.futures.ThreadPoolExecutor(streams) as pool:
    results = list(pool.map(generate, range(streams)))
elapsed = max(r[2] for r in results) - min(r[0] for r in results)
total = sum(r[3] for r in results)
rates = [(count-1)/(end-first) for _,first,end,count in results if count > 1]
ttft = [first-start for start,first,_,_ in results if first is not None]
print(f"{streams} requests, {total} tokens in {elapsed:.3f}s including prefill")
print(f"aggregate {total/elapsed:.2f} tok/s, per stream {total/elapsed/streams:.2f} tok/s")
if rates:
    print(f"decode tok/s min {min(rates):.2f} median {statistics.median(rates):.2f} max {max(rates):.2f}")
if ttft:
    print(f"first token median {statistics.median(ttft):.3f}s max {max(ttft):.3f}s")
