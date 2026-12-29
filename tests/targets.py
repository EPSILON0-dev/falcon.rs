#!/usr/bin/env python3
"""targets.py [BINARY]: the CUDA target cascade, without other hardware.

A wrapper named clang++ comes first on PATH and, for chosen --cuda-gpu-arch
values, fails or writes PTX that the driver rejects. Needs an NVIDIA GPU of
compute capability 12.0 and clang++ on PATH.
"""
import os
import shutil
import subprocess
import sys
import tempfile

BINARY = sys.argv[1] if len(sys.argv) > 1 else "target/release/falconrs"
WRAPPER = """#!{python}
import os, sys
args = sys.argv[1:]
arch = next(a.split("_", 1)[1] for a in args if a.startswith("--cuda-gpu-arch="))
listed = lambda name: arch in os.environ.get(name, "").split()
if listed("UNSUPPORTED"):
    sys.exit("clang++: error: unsupported CUDA gpu architecture: sm_" + arch)
if listed("BROKEN"):
    sys.exit("kernels.cu:1:1: error: made up for the test")
if listed("REJECTED"):
    with open(args[args.index("-o") + 1], "w") as ptx:
        ptx.write("not PTX")
    sys.exit()
os.execv({clang!r}, [{clang!r}, *args])
"""
ALL = "75 80 86 89 90 100 120"


def run(path, extra=(), **fail):
    args = [BINARY, "--runtime", "cuda", "--context-length", "64", *extra, "Say hello."]
    env = dict(os.environ, PATH=path, **fail)
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=300)


def expect(result, ok, *present, absent=()):
    assert (result.returncode == 0) == ok, result.stderr
    for text in present:
        assert text in result.stderr, f"no {text!r} in:\n{result.stderr}"
    for text in absent:
        assert text not in result.stderr, f"{text!r} in:\n{result.stderr}"


with tempfile.TemporaryDirectory() as tmp:
    wrapper = os.path.join(tmp, "clang++")
    with open(wrapper, "w") as f:
        f.write(WRAPPER.format(python=sys.executable, clang=shutil.which("clang++")))
    os.chmod(wrapper, 0o700)
    path = tmp + os.pathsep + os.environ["PATH"]

    normal = run(path)
    expect(normal, True, absent=["retrying", "using kernels"])
    print("first choice: ok")

    older = run(path, UNSUPPORTED="120")
    expect(older, True, "does not support sm_120", "retrying with sm_100",
           "using kernels built for sm_100")
    assert older.stdout == normal.stdout, older.stdout
    print("unsupported by clang++: ok")

    rejected = run(path, REJECTED="120 100")
    expect(rejected, True, "the driver rejected the sm_120 PTX", "CUDA_ERROR_",
           "using kernels built for sm_90")
    assert rejected.stdout == normal.stdout, rejected.stdout
    print("rejected by the driver: ok")

    oldest = run(path, BROKEN="80 86 89 90 100 120")
    expect(oldest, True, "compilation for sm_80 failed", "using kernels built for sm_75")
    assert oldest.stdout == normal.stdout, oldest.stdout
    print("down to sm_75: ok")

    expect(run(path, UNSUPPORTED=ALL), False, "retrying with sm_75",
           "does not support sm_75", absent=["using kernels"])
    print("no target left: ok")

    expect(run(path, ["--cuda-mxfp8"], UNSUPPORTED="120a"), False,
           "does not support sm_120a", absent=["retrying"])
    print("mxfp8 never falls back: ok")

    empty = os.path.join(tmp, "empty")
    os.mkdir(empty)
    expect(run(empty), False, "needs clang++ on PATH", absent=["retrying"])
    print("no clang++: ok")
