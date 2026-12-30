"""Run with a CUDA build of falconrs: python3 tests/gpu_failure.py target/release/falconrs
Starts a server whose GPU result downloads fail once a file exists (a stand-in
libcuda.so.1 built with gcc; every other call goes to the real driver) and checks
what running and later requests get."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SHIM = r"""
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>
typedef int (*Copy)(void *, unsigned long long, size_t);
int cuMemcpyDtoH_v2(void *to, unsigned long long from, size_t bytes) {
    if (access(getenv("FAIL_GPU"), F_OK) == 0) return 700;
    return ((Copy)dlsym(dlopen(REAL, RTLD_NOW), "cuMemcpyDtoH_v2"))(to, from, bytes);
}
"""
PORT = 20000 + os.getpid() % 20000


def build_shim(folder):
    listed = subprocess.check_output(["/sbin/ldconfig", "-p"], text=True)
    real = next(line.split()[-1] for line in listed.splitlines()
                if "libcuda.so.1 " in line and "x86-64" in line)

    def gcc(out, source, *args):
        subprocess.run(["gcc", "-shared", "-fPIC", "-x", "c", "-", "-x", "none", "-o", out, *args],
                       input=source, text=True, check=True, cwd=folder)

    # The shim must depend on the real library by path, not by the name it takes,
    # so that the driver's other symbols are found through it.
    gcc("stub.so", "", f"-Wl,-soname={real}")
    gcc("libcuda.so.1", SHIM, f'-DREAL="{real}"', "-Wl,-soname=libcuda.so.1",
        "-Wl,--no-as-needed", "./stub.so", "-ldl")


def request(path, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data,
                                 {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=20)
    except urllib.error.HTTPError as error:
        return error


def complete(stream):
    return request("/completion", prompt="Once upon a time", n_predict=-1, stream=stream)


with tempfile.TemporaryDirectory() as folder:
    build_shim(folder)
    trigger = os.path.join(folder, "fail")
    env = dict(os.environ, LD_LIBRARY_PATH=folder, FAIL_GPU=trigger)
    server = subprocess.Popen([sys.argv[1], "--turbo", "--server", "--batch-size", "2",
                               "--server-port", str(PORT)], env=env)
    try:
        while True:
            assert server.poll() is None, "server did not start"
            try:
                assert request("/health").status == 200
                break
            except urllib.error.URLError:
                time.sleep(0.2)
        with ThreadPoolExecutor() as pool:
            running = complete(True)
            running.readline()
            # One more takes the second slot or waits for it, the rest queue.
            others = [pool.submit(complete, False) for _ in range(4)]
            open(trigger, "w").close()
            events = running.read().decode().split("\n\n")
            statuses = [other.result().status for other in others]
        assert '"error"' in events[-2], events[-2]
        assert statuses == [503] * 4, statuses
        assert request("/health").status == 503
        assert complete(False).status == 503
        assert server.poll() is None
    finally:
        server.kill()
        server.wait()
print("GPU failure test passed")
