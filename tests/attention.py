"""Numeric test of the CUDA attention kernels, on the output before Q8 quantization.

    python tests/attention.py [--kernel FILE] [--ref FILE]

Needs Python 3, numpy, an NVIDIA GPU (libcuda) and clang++ on PATH.

The kernel source, by default kernels/cuda/falcon.cu, is compiled as src/cuda.rs
does for --turbo, with store_activation replaced by a raw float store. Its
rotary kernel fills the K/V cache and rotates q. The attention kernel, and
attention_split + attention_merge with several split counts, run for fp16 and
int8 KV and contexts 8192, 260 and 37. attention_rope and attention_rope_split,
which do rotary's work themselves, get the unrotated q and an erased cache entry
for the current position. A run fails unless every row
  - is finite,
  - has bit-identical output from all of these kernels,
  - is within an absolute error of 1e-4 of float64 attention over the cached
    K/V in the cases random, peaked and uniform. The case large, with scores up
    to +-1000, is judged at 1e-3: FP32 itself is only good to about 3e-4 there
    (reordering the dot product alone moves the outputs that much).

The -inf cases use n = 129 (tiles of 128 and 1 positions) and finite inputs
whose dot product overflows: all scores of the tail tile, of the first tile or
of both are -inf. Such positions must get no weight, and a head with no other
positions must give zeros.

--ref FILE also runs another kernel source with the same kernel signatures and
reports the rows whose output differs from it in any bit (not a failure).
"""
import argparse
import ctypes as C
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kernels/cuda/falcon.cu")
HEADS, HEAD, KV_WIDTH, BLOCK = 8, 64, 128, 128
SLOTS = 16
CONTEXTS = [8192, 260, 37]
LENGTHS = [1, 2, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257, 384, 385,
           511, 513, 1000, 4096, 4097, 8000, 8191]  # and the context itself
SPLITS = [2, 8, 64]
CASES = ["random", "peaked", "uniform", "large"]  # by slot % 4
TOLERANCE = dict(random=1e-4, peaked=1e-4, uniform=1e-4, large=1e-3)


CUDA = C.CDLL("libcuda.so.1")


def call(name, *args):
    code = getattr(CUDA, name)(*args)
    if code:
        raise RuntimeError(f"{name}: CUDA error {code}")


class Buffer:
    """Device memory, freed with the CUDA context."""

    def __init__(self, size):
        self.address, self.size = C.c_uint64(), size
        call("cuMemAlloc_v2", C.byref(self.address), C.c_size_t(size))
        self.fill(0)

    def fill(self, byte):
        call("cuMemsetD8_v2", self.address, byte, C.c_size_t(self.size))

    def put(self, array):
        array = np.ascontiguousarray(array)
        assert array.nbytes <= self.size
        call("cuMemcpyHtoD_v2", self.address, array.ctypes.data_as(C.c_void_p), C.c_size_t(array.nbytes))

    def get(self, *shape):
        array = np.empty(shape, np.float32)
        assert array.nbytes <= self.size
        call("cuMemcpyDtoH_v2", array.ctypes.data_as(C.c_void_p), self.address, C.c_size_t(array.nbytes))
        return array


def compile_kernel(path, arch, context, int8):
    with open(path) as file:
        source = file.read()
    # Keep the FP32 value that store_activation would quantize.
    store = "DEVICE void store_activation(float v, int i, char *out, float *scales, size_t row = ROW) {"
    assert store in source, f"{path}: store_activation has changed, adapt {__file__}"
    source = source.replace(store, store + "\n    ((float *)out)[row * ActivationStride + i] = v;\n    return;")
    # Row strides and sizes come from the source's own constants. rotary steps
    # its q, k and v by one row each.
    rotary = source.split("KERNEL void rotary(", 1)[1].split("\nKERNEL ", 1)[0]
    layout = [re.search(rf"\b{name} \+= ROW \* (\w+);", rotary)[1] for name in "qkv"]
    layout += ["ActivationStride", "KV_STRIDE"]
    body = "".join(f"    out[{i}] = {value};\n" for i, value in enumerate(layout))
    # launch runs a full block; one thread writes.
    source += f"\nKERNEL void test_layout(int *out) {{\n    if (reg_tid_x() != 0)\n        return;\n{body}}}\n"
    with tempfile.TemporaryDirectory() as directory:
        cu, ptx = os.path.join(directory, "kernel.cu"), os.path.join(directory, "kernel.ptx")
        with open(cu, "w") as file:
            file.write(source)
        subprocess.run(
            ["clang++", "-O3", "-ffp-contract=off", "-x", "cuda", "--cuda-device-only",
             "-nocudainc", "-nocudalib", "-S", f"--cuda-gpu-arch=sm_{arch}", "-DFP16_PROJ=0",
             "-DTENSOR=1", "-DASYNC_LOAD=0", "-DSTATE_BITS=8", "-DFAST_NORM=1",
             f"-DCONTEXT={context}", f"-DKV_INT8={int(int8)}", cu, "-o", ptx], check=True)
        with open(ptx, "rb") as file:
            return file.read() + b"\0"


class Kernels:
    """One compiled source with its buffers."""

    def __init__(self, path, arch, context, int8):
        with open(path) as file:
            source = file.read()
        self.has_rope = "void attention_rope(" in source
        self.blocked = int8 and "kv_codes(" in source  # the INT8 cache layout in blocks
        self.context = context
        self.module = C.c_void_p()
        call("cuModuleLoadData", C.byref(self.module), compile_kernel(path, arch, context, int8))
        self.kv_stride = 0
        layout = Buffer(5 * 4)
        self.launch("test_layout", 1, 1, layout)
        self.q_stride, self.k_stride, self.v_stride, self.out_stride, kv_stride = (
            layout.get(5).view(np.int32).tolist())
        self.kv_stride = kv_stride
        self.meta = Buffer(SLOTS * 5 * 4)
        self.q = Buffer(SLOTS * self.q_stride * 4)
        self.k = Buffer(SLOTS * self.k_stride * 4)
        self.v = Buffer(SLOTS * self.v_stride * 4)
        self.keys = Buffer(SLOTS * context * kv_stride * 2)
        self.values = Buffer(SLOTS * context * kv_stride * 2)
        self.out = Buffer(SLOTS * self.out_stride * 4)
        self.scales = Buffer(SLOTS * self.out_stride // 32 * 4)
        # 66 floats per tile and head are used; allow for more.
        self.partials = Buffer(SLOTS * HEADS * ((context + 127) // 128) * 128 * 4)
        self.table = Buffer(context * HEAD * 4)
        self.table.put(rope(context))

    def launch(self, name, grid_x, grid_y, *buffers):
        function = C.c_void_p()
        call("cuModuleGetFunction", C.byref(function), self.module, name.encode())
        params = (C.c_void_p * len(buffers))(*[C.addressof(b.address) for b in buffers])
        call("cuLaunchKernel", function, grid_x, grid_y, 1, BLOCK, 1, 1, 0, None, params, None)

    def rotary(self, slots, positions, q, k, v):
        """Cache k and v of one position per row and rotate q. Returns the rotated q."""
        rows = len(slots)
        self.meta.put(np.array([[7, p, s, rows] for p, s in zip(positions, slots)], np.int32))
        for buffer, data, stride in [(self.q, q, self.q_stride), (self.k, k, self.k_stride),
                                     (self.v, v, self.v_stride)]:
            padded = np.full((rows, stride), np.nan, np.float32)  # reading past a row shows
            padded[:, :data.shape[1]] = data
            buffer.put(padded)
        self.launch("rotary", 2, rows, self.table, self.meta, self.q, self.k, self.v, self.keys, self.values)
        return self.q.get(rows, self.q_stride)[:, :q.shape[1]].reshape(rows, HEADS, HEAD)

    def entry(self, index):
        """The (offset, size) byte ranges of one position of a cache."""
        if not self.blocked:
            return [(index * self.kv_stride * 2, self.kv_stride * 2)]
        # Blocks of 16 positions: the codes by head, then the scales by head.
        block, i = divmod(index, 16)
        base = block * 16 * self.kv_stride * 2
        return [(base + (g * 16 + i) * 64, 64) for g in range(2)] + [
            (base + 16 * 128 + (g * 16 + i) * 2, 2) for g in range(2)]

    def rope_attention(self, slots, positions, q, splits):
        """attention_rope after a rotary of the same rows, k and v: it gets q
        unrotated and has to write the current K/V itself."""
        rows = len(slots)
        padded = np.full((rows, self.q_stride), np.nan, np.float32)
        padded[:, :q.shape[1]] = q
        self.q.put(padded)
        for slot, position in zip(slots, positions):
            for buffer in [self.keys, self.values]:
                for offset, size in self.entry(slot * self.context + position):
                    call("cuMemsetD8_v2", C.c_uint64(buffer.address.value + offset), 0xFF,
                         C.c_size_t(size))
        self.out.fill(0xFF)
        self.partials.fill(0xFF)
        if not splits:
            self.launch("attention_rope", 2, rows, self.meta, self.q, self.keys, self.values, self.out,
                        self.scales, self.table, self.k, self.v)
        else:
            self.launch("attention_rope_split", 2 * splits, rows, self.meta, self.q, self.keys,
                        self.values, self.partials, self.table, self.k, self.v)
            self.launch("attention_merge", 2, rows, self.meta, self.partials, self.out, self.scales)
        return self.out.get(rows, self.out_stride)[:, :HEADS * HEAD].reshape(rows, HEADS, HEAD)

    def fill(self, slots, k, v):
        """k, v: [position, slot, 128]."""
        zero = np.zeros((len(slots), HEADS * HEAD))
        for position in range(len(k)):
            self.rotary(slots, [position] * len(slots), zero, k[position], v[position])

    def attention(self, rows, splits):
        """splits = 0: the single kernel. Uses the meta and q of the last rotary."""
        self.out.fill(0xFF)  # NaN: output or partials left unwritten show
        self.partials.fill(0xFF)
        if not splits:
            self.launch("attention", 2, rows, self.meta, self.q, self.keys, self.values, self.out, self.scales)
        else:
            self.launch("attention_split", 2 * splits, rows, self.meta, self.q, self.keys, self.values,
                        self.partials)
            self.launch("attention_merge", 2, rows, self.meta, self.partials, self.out, self.scales)
        return self.out.get(rows, self.out_stride)[:, :HEADS * HEAD].reshape(rows, HEADS, HEAD)


# ---------------------------------------------------------------- reference maths

def rope(context):
    """The rotation table of Engine::setup."""
    i = np.arange(HEAD // 2, dtype=np.float32)
    angle = np.arange(context, dtype=np.float32)[:, None] * np.power(np.float32(1e11), -i / 32)[None, :]
    return np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def rotate(x, table):
    """The FP32 rotation of the kernels, operation by operation."""
    c, s, a, b = table[..., :32], table[..., 32:], x[..., :32], x[..., 32:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def unrotate(target, table):
    """FP32 input that rotate() turns into (nearly) `target`."""
    c, s = table[..., :32].astype(np.float64), table[..., 32:].astype(np.float64)
    a, b = target[..., :32], target[..., 32:]
    return np.concatenate([a * c + b * s, b * c - a * s], axis=-1).astype(np.float32)


def cached(x, int8):
    """x [..., 64] as the kernels read it back from the KV cache."""
    if not int8:
        return x.astype(np.float16).astype(np.float32)
    scale = np.max(np.abs(x), axis=-1, keepdims=True) / np.float32(127)
    y = x / np.where(scale == 0, np.float32(1), scale)
    rounded = np.floor(np.abs(y))
    rounded += (np.abs(y) - rounded >= np.float32(0.5))  # ties away from zero
    b = np.clip(np.where(y < 0, -rounded, rounded), -128, 127).astype(np.float32)
    return b * scale.astype(np.float16).astype(np.float32)


def exact(keys, values, q):
    """float64 attention of one row: keys, values [n, 2, 64], q [8, 64] -> [8, 64]."""
    out = np.zeros((HEADS, HEAD))
    if len(keys):
        for h in range(HEADS):
            score = keys[:, h // 4].astype(np.float64) @ q[h].astype(np.float64) / 8
            p = np.exp(score - score.max())
            out[h] = p / p.sum() @ values[:, h // 4].astype(np.float64)
    return out


# ---------------------------------------------------------------- test data

class Data:
    """K and V of SLOTS streams, and queries that probe them."""

    def __init__(self, context, lengths, int8):
        self.rng = np.random.default_rng([context, int8])
        self.context = context
        self.table = rope(context)
        # Positions that "peaked" queries can pick out, one private channel each.
        special = dict.fromkeys(d for d in [0, 127, 128, 255, 256] + [n - 1 for n in lengths] if d < context)
        self.axis = {d: a for a, d in enumerate(list(special)[:56])}
        # Keys as designed for the space after rotation: [position, slot, kv head, 64].
        design = np.empty((context, SLOTS, 2, HEAD))
        for slot in range(SLOTS):
            case = CASES[slot % 4]
            x = self.rng.standard_normal((context, 2, HEAD))
            if case == "peaked":
                x[:, :, :len(self.axis)] = 0
                for d, a in self.axis.items():
                    x[d, :, a] = 8
            elif case == "uniform":  # the same key everywhere, exact in FP16
                x = self.rng.integers(-64, 65, (2, HEAD)) / 32
            elif case == "large":
                x[:, :, 0] = 10 + 0.1 * x[:, :, 0]
            design[:, slot] = x
        table = self.table[:, None, None, :]
        k = unrotate(design, table)
        self.k = k.reshape(context, SLOTS, KV_WIDTH)
        self.v = (self.rng.standard_normal((context, SLOTS, KV_WIDTH)) * 1.5).astype(np.float32)
        self.keys = cached(rotate(k, table), int8)
        self.values = cached(self.v.reshape(k.shape), int8)

    def query(self, slot, n):
        """The rotated q wanted for one row: [8, 64]."""
        case = CASES[slot % 4]
        q = self.rng.standard_normal((HEADS, HEAD))
        if case == "random":
            q *= np.array([1, 3, 6, 3, 1, 3, 6, 3])[:, None]
        elif case == "peaked":
            q *= 0.5
            q[:, :len(self.axis)] = 0
            peaks = [(0, 30), (n - 1, 30), (127, 30), (128, 30), (255, 30), (256, 30),
                     (n - 1, 12), (0, 12)]
            for h, (d, score) in enumerate(peaks):
                if d in self.axis:
                    q[h, self.axis[d]] = score  # K = 8 there, so the score is q * 8 / 8
        elif case == "uniform":
            q *= 2
            q[0] = 0
        else:  # scores around +300, -300, +-1000 and very wide spreads
            z, q = q, np.zeros_like(q)
            q[0, 0], q[1, 0] = 240, -240
            q[2], q[3] = 20 * z[2], 100 * z[3]
            q[4], q[5] = 3 * z[4], 3 * z[5]
            q[4, 0], q[5, 0] = 240, -240
            q[6, 0], q[7, 0] = 800, -800
        return q


# ---------------------------------------------------------------- checks

class Checker:
    def __init__(self):
        self.rows, self.failures, self.worst = 0, [], {}
        self.ref_rows = self.ref_differ = 0

    def row(self, label, case, outputs, want, tolerance):
        """outputs: the single kernel's result, then one per split count."""
        self.rows += 1
        errors = [float(np.abs(out - want).max()) for out in outputs]  # NaN stays NaN
        self.worst[case] = max([self.worst.get(case, 0.0)] + [e if np.isfinite(e) else np.inf for e in errors])
        paths = ["single"] + [f"split {s}" for s in SPLITS]
        paths += ["rope"] + [f"rope split {s}" for s in SPLITS]
        wrong = [f"{path} {e:.1e}" for path, e in zip(paths, errors) if not e < tolerance]
        differ = [path for path, out in zip(paths, outputs) if out.tobytes() != outputs[0].tobytes()]
        if wrong:
            self.failures.append(f"{label}: error over {tolerance:.0e}: {', '.join(wrong)}")
        elif differ:
            self.failures.append(f"{label}: {', '.join(differ)} differ from the single kernel")


def batch(kernels, data, rows, checker, label):
    """rows = [(slot, n)], distinct slots."""
    slots, positions = [s for s, _ in rows], [n - 1 for _, n in rows]
    target = np.stack([data.query(slot, n) for slot, n in rows])
    q_in = unrotate(target, data.table[positions][:, None, :]).reshape(len(rows), -1)
    results = []
    for kernel in kernels:
        # Rewrites position n - 1 of each cache with the same K and V.
        q = kernel.rotary(slots, positions, q_in, data.k[positions, slots], data.v[positions, slots])
        outputs = [kernel.attention(len(rows), s) for s in [0] + SPLITS]
        if kernel.has_rope:
            outputs += [kernel.rope_attention(slots, positions, q_in, s) for s in [0] + SPLITS]
        results.append((q, outputs))
    q, outputs = results[0]
    for r, (slot, n) in enumerate(rows):
        case = CASES[slot % 4]
        want = exact(data.keys[:n, slot], data.values[:n, slot], q[r])
        checker.row(f"{label} slot={slot} n={n} {case}", case, [out[r] for out in outputs], want,
                    TOLERANCE[case])
        for _, ref in results[1:]:
            checker.ref_rows += 1
            checker.ref_differ += outputs[0][r].tobytes() != ref[0][r].tobytes()


def minus_infinity(kernel, data, int8, checker, label):
    """Whole tiles of -inf scores at n = 129, from finite q and K."""
    n, slots = 129, [0, 1, 2]
    names = ["empty tail tile", "empty first tile", "all tiles empty"]
    empty = np.zeros((n, 3), bool)
    empty[128, 0] = empty[:128, 1] = empty[:, 2] = True
    # Channels 31 and 63 form one rotation pair. K is 0 there except -8 in channel
    # 31 where the score must be -inf: 1e38 * -8 overflows.
    design = data.rng.standard_normal((n, 3, 2, HEAD))
    design[..., 31] = np.where(empty, -8, 0)[:, :, None]
    design[..., 63] = 0
    table = data.table[:n, None, None, :]
    k = unrotate(design, table)
    keys = cached(rotate(k, table), int8)
    v = data.v[:n, :3]
    values = cached(v.reshape(k.shape), int8)
    k = k.reshape(n, 3, KV_WIDTH)
    kernel.fill(slots, k, v)
    target = data.rng.standard_normal((3, HEADS, HEAD))
    target[..., 31], target[..., 63] = 1e38, 0
    q_in = unrotate(target, data.table[n - 1]).reshape(3, -1)
    q = kernel.rotary(slots, [n - 1] * 3, q_in, k[n - 1], v[n - 1])
    outputs = [kernel.attention(3, s) for s in [0] + SPLITS]
    if kernel.has_rope:
        outputs += [kernel.rope_attention(slots, [n - 1] * 3, q_in, s) for s in [0] + SPLITS]
    for r in range(3):
        with np.errstate(over="ignore"):
            assert np.isneginf(q[r, :, 31] * keys[empty[:, r], r][:, np.arange(HEADS) // 4, 31]).all()
        keep = ~empty[:, r]
        want = exact(keys[keep, r], values[keep, r], q[r])
        checker.row(f"{label} {names[r]}", "-inf", [out[r] for out in outputs], want, 1e-4)


def check(args, arch, context, int8):
    lengths = [n for n in LENGTHS if n < context] + [context]
    data = Data(context, lengths, int8)
    paths = [args.kernel] + ([args.ref] if args.ref else [])
    kernels = [Kernels(path, arch, context, int8) for path in paths]
    for kernel in kernels:
        kernel.fill(list(range(SLOTS)), data.k, data.v)
    checker = Checker()
    for i, n in enumerate(lengths):
        first = 4 * (i % (SLOTS // 4))
        batch(kernels, data, [(first + j, n) for j in range(4)], checker, "")
    # Mixed batches: many lengths and permuted slots in one launch.
    for trial in range(6):
        slots = data.rng.permutation(SLOTS).tolist()
        if trial % 2:  # arbitrary lengths
            ns = data.rng.integers(1, context + 1, SLOTS).tolist()
        else:
            ns = data.rng.permutation(np.resize(lengths, max(SLOTS, len(lengths))))[:SLOTS].tolist()
        batch(kernels, data, list(zip(slots, ns)), checker, f"mixed{trial}")
        # Fewer rows than slots: row != slot and another grid.
        part = int(data.rng.integers(1, SLOTS))
        batch(kernels, data, list(zip(slots[:part], ns[::-1][:part])), checker, f"partial{trial}")
    if context >= 129:
        minus_infinity(kernels[0], data, int8, checker, "n=129")
    return checker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", default=KERNEL, help="source to test")
    parser.add_argument("--ref", help="another source to compare bits with")
    args = parser.parse_args()
    call("cuInit", 0)
    device, major, minor = C.c_int(), C.c_int(), C.c_int()
    call("cuDeviceGet", C.byref(device), 0)
    call("cuDeviceGetAttribute", C.byref(major), 75, device)
    call("cuDeviceGetAttribute", C.byref(minor), 76, device)
    # The newest target of src/cuda.rs that the device runs.
    arch = max(a for a in [75, 80, 86, 89, 90, 100, 120] if a <= 10 * major.value + minor.value)
    failures = 0
    for context in CONTEXTS:
        for int8 in [False, True]:
            gpu = C.c_void_p()
            call("cuCtxCreate_v2", C.byref(gpu), 0, device)
            checker = check(args, arch, context, int8)
            call("cuCtxDestroy_v2", gpu)
            name = f"context={context} {'int8' if int8 else 'fp16'}"
            errors = "  ".join(f"{case} {error:.1e}" for case, error in checker.worst.items())
            compared = f"  differ from ref: {checker.ref_differ}/{checker.ref_rows}" if args.ref else ""
            print(f"{name:18} {checker.rows} rows, {len(checker.failures)} failed; {errors}{compared}")
            for failure in checker.failures[:8]:
                print(f"  {failure}")
            failures += len(checker.failures)
    print(f"attention test FAILED: {failures} rows" if failures else "Attention test passed")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
