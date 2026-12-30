// Compile with CONTEXT and KV_INT8 defined to match the host allocations.
#ifndef CONTEXT
#define CONTEXT 2048
#endif
#ifndef KV_INT8
#define KV_INT8 0
#endif
// --cuda-mxfp8: a kernel reads (MX_IN) or writes (MX_OUT) e4m3 values with one
// ue8m0 (power of two) scale byte per 32 of them instead of Q8 with FP32 scales.
#ifndef MX_IN
#define MX_IN 0
#endif
#ifndef MX_OUT
#define MX_OUT 0
#endif
#define DEVICE static __attribute__((device)) inline
#define KERNEL extern "C" __attribute__((global))
// For bodies shared by several kernels: a real call would cost registers.
#define INLINE __attribute__((always_inline))
typedef __SIZE_TYPE__ size_t;
typedef unsigned short half;
DEVICE unsigned reg_tid_x() {
    unsigned x;
    asm("mov.u32 %0, %%tid.x;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_tid_y() {
    unsigned x;
    asm("mov.u32 %0, %%tid.y;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_cta_x() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_cta_y() {
    unsigned x;
    asm("mov.u32 %0, %%ctaid.y;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_ntid_x() {
    unsigned x;
    asm("mov.u32 %0, %%ntid.x;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_ntid_y() {
    unsigned x;
    asm("mov.u32 %0, %%ntid.y;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_ncta_x() {
    unsigned x;
    asm("mov.u32 %0, %%nctaid.x;" : "=r"(x));
    return x;
}
DEVICE unsigned reg_ncta_y() {
    unsigned x;
    asm("mov.u32 %0, %%nctaid.y;" : "=r"(x));
    return x;
}
DEVICE size_t get_global_id(int d) {
    return d ? reg_cta_y() * reg_ntid_y() + reg_tid_y() : reg_cta_x() * reg_ntid_x() + reg_tid_x();
}
DEVICE size_t get_global_size(int d) {
    return d ? reg_ncta_y() * reg_ntid_y() : reg_ncta_x() * reg_ntid_x();
}
DEVICE float fabs(float a) {
    float x;
    asm("abs.f32 %0, %1;" : "=f"(x) : "f"(a));
    return x;
}
DEVICE float fmax(float a, float b) {
    float x;
    asm("max.f32 %0, %1, %2;" : "=f"(x) : "f"(a), "f"(b));
    return x;
}
DEVICE float sqrt(float a) {
    float x;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(x) : "f"(a));
    return x;
}
DEVICE float exp(float a) {
    float x;
    asm("ex2.approx.f32 %0, %1;" : "=f"(x) : "f"(a * 1.4426950408889634f));
    return x;
}
DEVICE float log1p(float a) {
    if (fabs(a) < 0.001f)
        return a - a * a * 0.5f + a * a * a / 3.f;
    float x;
    asm("lg2.approx.f32 %0, %1;" : "=f"(x) : "f"(1.f + a));
    return x * 0.6931471805599453f;
}
DEVICE float round(float a) {
    float x;
    float v = fabs(a);
    asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(x) : "f"(v));
    x += (v - x >= 0.5f);
    return a < 0.f ? -x : x;
}
DEVICE char convert_char_sat(float a) {
    return (char)(int)(a < -128.f ? -128.f : a > 127.f ? 127.f : a);
}
DEVICE float vload_half(size_t i, const half *p) {
    float x;
    unsigned short v = p[i];
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(v));
    return x;
}
DEVICE void vstore_half(float x, size_t i, half *p) {
    unsigned short v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x));
    p[i] = v;
}

// Falcon H1 Tiny dimensions. Engine::setup allocates the corresponding buffers.
constexpr int ModelWidth = 512, VocabSize = 32768, FfnWidth = 768;
constexpr int HeadWidth = 64, QueriesPerKv = 4, KvWidth = 2 * HeadWidth;
constexpr int KvHeads = 2, QueryHeads = KvHeads * QueriesPerKv;

// SSM input projection: [gate | convolution input | per-head deltas].
// Convolution output: [x | B | C]. Each channel has StateSize recurrent values.
constexpr int Channels = 768, ChannelsPerHead = 32, StateSize = 64;
constexpr int GateWidth = Channels, BOffset = Channels, COffset = BOffset + StateSize;
constexpr int ConvWidth = COffset + StateSize, DeltaOffset = GateWidth + ConvWidth;
constexpr int SsmInputWidth = DeltaOffset + Channels / ChannelsPerHead;
#ifndef STATE_BITS
#define STATE_BITS 32
#endif
constexpr int StateBytes = StateSize * STATE_BITS / 8;
constexpr int StateScales = STATE_BITS == 4 ? 4 : 1;
constexpr int QuantizedStateBytes = StateBytes + StateScales * sizeof(float);

// One projection per layer writes [q | k | v | SSM input] for every row. Each
// consumer gets a pointer to its part and steps over the whole row.
constexpr int ProjectionStride = ModelWidth + 2 * KvWidth + SsmInputWidth;

// Packed activations use the widest input stride, even for narrow projections.
// A word is a 32-bit register containing four signed bytes or two FP16 values.
constexpr int ActivationStride = FfnWidth, ScalesPerRow = ActivationStride / 32;
constexpr int Q8WordsPerRow = ActivationStride / 4, HalfWordsPerRow = ActivationStride / 2;
constexpr int WarpSize = 32, TileRows = 16, TileCols = 8;

// ROW indexes compact scratch space. Slot survives batch reordering.
enum MetaField { Token, Position, Slot, BatchSize, MetaWidth };
// meta = [token, position, persistent slot, batch size] for each dense row.
#define ROW get_global_id(1)
#define HEAD_WORDS (KV_INT8 ? HeadWidth / 2 + 1 : HeadWidth)
#define KV_STRIDE (2 * HEAD_WORDS)
#define KV_OFFSET ((size_t)meta[Slot] * CONTEXT * KV_STRIDE)
#if KV_INT8
// An INT8 head is 64 signed bytes and a half scale. Positions are numbered
// slot * CONTEXT + position over all slots and grouped in blocks. A block holds
// the codes of its positions, one head after the other, then their scales in the
// same order. So codes are 16-byte aligned for any CONTEXT, a position takes
// KV_STRIDE half words and a CTA reads whole 1 KiB runs of its own head's codes.
// Alternating the heads by position was 14% slower at long context.
constexpr int KvBlock = 16; // Engine::setup rounds the cache up to whole blocks
constexpr int KvCodes = HeadWidth / 2; // half words of codes per head
constexpr int KvBlockWords = KvBlock * KV_STRIDE;
DEVICE size_t kv_codes(size_t position, int group) {
    return position / KvBlock * KvBlockWords + (group * KvBlock + position % KvBlock) * KvCodes;
}
DEVICE size_t kv_scale(size_t position, int group) {
    return position / KvBlock * KvBlockWords + KvBlock * KvHeads * KvCodes + group * KvBlock +
           position % KvBlock;
}
#endif

DEVICE float silu(float x) {
    return x / (1.f + exp(-x));
}

// Inverse of Engine::matrix in src/cuda.rs. Each tile has eight token
// rows. Store the first half of every row before the second half.
template <int K> DEVICE int embedding_offset(int token, int channel) {
    constexpr int halfK = K / 2;
    int tile = (channel / K) * VocabSize + token / TileCols * TileCols;
    int halfTile = channel % K / halfK;
    return tile * K + (halfTile * TileCols + token % TileCols) * halfK + channel % halfK;
}

DEVICE void do_embed(size_t row, int i, const int *meta, const char *q, const float *d, float *x) {
    meta += row * MetaWidth;
    x += row * ModelWidth;
    int token = meta[Token];
#if FP16_PROJ
    int idx = embedding_offset<16>(token, i);
    x[i] = vload_half(idx, (const half *)q);
#else
#if TENSOR
    int offset = embedding_offset<32>(token, i);
#else
    int offset = ((i / 4) * VocabSize + token) * 4 + i % 4;
#endif
    x[i] = q[offset] * d[(i / 32) * VocabSize + token];
#endif
}
KERNEL void embed(const int *__restrict__ meta, const char *__restrict__ q,
                  const float *__restrict__ d, float *__restrict__ x) {
    do_embed(ROW, get_global_id(0), meta, q, d, x);
}

// Where the Q8 byte and the block scale of a row's channel go. For the tensor
// core 8 rows share a tile per block, [half of the block][row][16 bytes], so
// that the lanes of a warp load an mma operand from 128 consecutive bytes, not
// from 8 rows 768 bytes apart. Scales are [block][row % 8][row / 8] per 16 rows,
// the pair that a lane needs for its two rows.
DEVICE size_t activation_byte(size_t row, int i) {
#if TENSOR
    return row / 8 * 8 * ActivationStride + i / 32 * 256 + i % 32 / 16 * 128 + row % 8 * 16 + i % 16;
#else
    return row * ActivationStride + i;
#endif
}
DEVICE size_t activation_scale(size_t row, int i) {
#if TENSOR
    return row / TileRows * TileRows * ScalesPerRow + i / 32 * TileRows + row % 8 * 2 +
           row % TileRows / 8;
#else
    return row * ScalesPerRow + i / 32;
#endif
}

#if MX_IN || MX_OUT
// MXFP8 keeps activation_byte for its e4m3 bytes. Its scale bytes are
// [four blocks][row % 8][row / 8][block % 4] per 16 rows: a word holds four
// blocks of a row, and a warp loads the words of its 16 rows from 64 bytes.
DEVICE size_t activation_scale_byte(size_t row, int i) {
    return row / TileRows * TileRows * ScalesPerRow + i / 128 * 4 * TileRows + row % 8 * 8 +
           row % TileRows / 8 * 4 + i / 32 % 4;
}
#endif

// Each aligned warp owns one complete Q8 block. Channel i belongs to the row of
// the block unless the caller, whose blocks cover several rows, says otherwise.
DEVICE void store_activation(float v, int i, char *out, float *scales, size_t row = ROW) {
#if FP16_PROJ
    vstore_half(v, row * ActivationStride + i, (half *)out);
#else
    float peak = fabs(v);
    for (int mask = 16; mask; mask /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(peak), "r"(mask));
        peak = fmax(peak, other);
    }
#if MX_OUT
    // The smallest power of two that keeps the peak within e4m3's largest value,
    // 448 = 1.75 * 2^8: the addition carries into the exponent above 1.75.
    unsigned bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(peak));
    int sf = (int)((bits + 0x1fffff) >> 23) - 8;
    sf = sf < 0 ? 0 : sf > 253 ? 253 : sf;
    float inverse; // 2^(127 - sf)
    asm("mov.b32 %0, %1;" : "=f"(inverse) : "r"((254 - sf) << 23));
    if (!(i % 32))
        ((unsigned char *)scales)[activation_scale_byte(row, i)] = sf;
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(v * inverse));
    out[activation_byte(row, i)] = (char)pair;
#else
    float scale = peak / 127.f;
    if (!(i % 32))
        scales[activation_scale(row, i)] = scale;
    out[activation_byte(row, i)] = scale == 0 ? 0 : convert_char_sat(round(v / scale));
#endif
#endif
}

// One CTA per sequence. Apply pending residuals before normalization.
// Each thread owns a channel and stages x in shared memory, where one warp sums
// the squares in a fixed FP32 order. A thread per channel matters: the divisions
// of store_activation kept the four warps of a 128-thread block busy for longer
// than its loads took.
KERNEL void norm_pack(float *__restrict__ x, const float *__restrict__ w,
                      const float *__restrict__ left, const float *__restrict__ right, int mode,
                      char *__restrict__ out, float *__restrict__ scales) {
    __attribute__((shared)) static float staged[ModelWidth];
    __attribute__((shared)) static float inv;
    x += ROW * ModelWidth;
    int i = reg_tid_x();
    float v = x[i], weight = w[i];
    if (mode) {
        int k = ROW * ModelWidth + i;
        v += mode == 2 ? left[k] + right[k] : left[k];
        x[i] = v;
    }
    staged[i] = v;
    asm volatile("bar.sync 0;" ::: "memory");
    if (i < 32) {
        float sum = 0;
#if FAST_NORM
        // Fast mode uses a warp reduction, changing the FP32 addition order.
        for (int j = reg_tid_x(); j < ModelWidth; j += 32)
            sum += staged[j] * staged[j];
        for (int mask = 16; mask; mask /= 2) {
            float other;
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
                : "=f"(other)
                : "f"(sum), "r"(mask));
            sum += other;
        }
#else
        for (int j = 0; j < ModelWidth; ++j)
            sum += staged[j] * staged[j];
#endif
        if (!i)
            inv = 1.f / sqrt(sum / float(ModelWidth) + 1e-5f);
    }
    asm volatile("bar.sync 0;" ::: "memory");
    store_activation(v * inv * weight, i, out, scales);
}

// The gemm kernels serve few rows. There a kernel lasts about as long as one
// thread needs for its weight loads, so an output column is split over one
// thread per 32-column block of K, which spreads the loads over many SMs.
// A CTA computes Cols neighbouring columns (at least 8, a whole 32-byte sector
// of each weight row) for up to four rows, reusing each weight word across them.
// Thread t handles block t / Cols and leaves the block's FP32 terms in shared
// memory, where they are added in block order.

// The row count is in global memory, so a kernel loads its weights before it
// reads it: a branch on the count would hold them back.
struct Words {
    int w[8];
};

INLINE DEVICE Words load_words(const int *q, int stride, int col, int b) {
    Words words;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        words.w[j] = q[(8 * b + j) * stride + col];
    return words;
}

template <int Cols, int Rows>
INLINE DEVICE void split_terms(const Words &words, const float *d, const int *a, const float *s,
                               int stride, int base, int col, int b, float (*terms)[4 * Cols]) {
    int c = reg_tid_x() % Cols;
    int sum[Rows] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            int v = a[(base + r) * Q8WordsPerRow + b * 8 + j];
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(sum[r]) : "r"(words.w[j]), "r"(v));
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        terms[b][r * Cols + c] = sum[r] * d[b * stride + col] * s[(base + r) * ScalesPerRow + b];
}

template <int Blocks, int Cols>
DEVICE float add_terms(const float (*terms)[4 * Cols], int i) {
    float acc = 0;
#pragma unroll
    for (int b = 0; b < Blocks; ++b)
        acc += terms[b][i];
    return acc;
}

constexpr int SplitCols = 8;

// Four streams per CTA, padding only the last tile. A tile with one stream,
// as in single-prompt generation, skips the other three.
template <int Blocks>
DEVICE void gemm_blocks(const int *q, const float *d, const int *a, const float *s, float *y,
                        const int *meta, int stride, float (*terms)[4 * SplitCols]) {
    int t = reg_tid_x(), col = reg_cta_x() * SplitCols + t % SplitCols, b = t / SplitCols;
    Words words = load_words(q, stride, col, b);
    int base = ROW * 4, count = meta[BatchSize] - base;
    if (count == 1)
        split_terms<SplitCols, 1>(words, d, a, s, stride, base, col, b, terms);
    else
        split_terms<SplitCols, 4>(words, d, a, s, stride, base, col, b, terms);
    asm volatile("bar.sync 0;" ::: "memory");
    int r = t / SplitCols;
    if (r < 4 && r < count)
        y[(base + r) * stride + col] = add_terms<Blocks, SplitCols>(terms, t);
}

#define GEMM_KERNEL(blocks)                                                                        \
    KERNEL void gemm##blocks(const int *__restrict__ q, const float *__restrict__ d,               \
                             const int *__restrict__ a, const float *__restrict__ s,               \
                             float *__restrict__ y, const int *__restrict__ meta, int stride) {    \
        __attribute__((shared)) static float terms[blocks][4 * SplitCols];                         \
        gemm_blocks<blocks>(q, d, a, s, y, meta, stride, terms);                                   \
    }
GEMM_KERNEL(16)
GEMM_KERNEL(24)

// The FFN up and gate projections, followed by swiglu. The weight rows are
// [up | gate]. A block computes both for the same 32 channels, one Q8 block, and
// packs their product for the next projection, so neither needs an FP32 buffer.
// Its threads are split between the two projections, and warp r packs row r.
constexpr int SwigluBlocks = 16;

KERNEL __attribute__((launch_bounds(2 * SwigluBlocks * WarpSize))) void
gemm_swiglu16(const int *__restrict__ q, const float *__restrict__ d, const int *__restrict__ a,
              const float *__restrict__ s, char *__restrict__ out, float *__restrict__ scales,
              const int *__restrict__ meta, int stride) {
    // The terms of up, then those of gate.
    __attribute__((shared)) static float terms[2 * SwigluBlocks][4 * WarpSize];
    int t = reg_tid_x(), col = reg_cta_x() * WarpSize + t % WarpSize, part = t / WarpSize;
    int projection = part / SwigluBlocks, b = part % SwigluBlocks;
    int column = projection * (stride / 2) + col;
    float(*own)[4 * WarpSize] = terms + projection * SwigluBlocks;
    Words words = load_words(q, stride, column, b);
    int base = ROW * 4, count = meta[BatchSize] - base;
    if (count == 1)
        split_terms<WarpSize, 1>(words, d, a, s, stride, base, column, b, own);
    else
        split_terms<WarpSize, 4>(words, d, a, s, stride, base, column, b, own);
    asm volatile("bar.sync 0;" ::: "memory");
    int r = part;
    if (r < 4 && r < count)
        store_activation(add_terms<SwigluBlocks, WarpSize>(terms, t) *
                             silu(add_terms<SwigluBlocks, WarpSize>(terms + SwigluBlocks, t)),
                         col, out, scales, base + r);
}

#if TENSOR
#if ASYNC_LOAD
DEVICE void stage(int *dst, const int *src, int lane) {
    if (lane < 16) {
        unsigned long long addr;
        asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(dst + lane * 4));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)addr),
                     "l"(src + lane * 4)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif
// The scales of a lane's two rows, loaded together.
typedef float Scales __attribute__((ext_vector_type(2)));
#if MX_IN
// One block of 32 e4m3 columns, added to z. The scales of its 16 rows come from byte Byte of
// sa: lane 4g holds row g's and lane 4g + 1 row g + 8's. Lane 4g holds column g's.
#define MX_MMA(Byte)                                                                               \
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"               \
        ".f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "         \
        "%10, {" #Byte ",0}, %11, {" #Byte ",0};"                                                  \
        : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])                                           \
        : "r"(x[0]), "r"(x[8 * Q8WordsPerRow]), "r"(x[32]), "r"(x[8 * Q8WordsPerRow + 32]),        \
          "r"(w[0]), "r"(w[32]), "r"(sa), "r"(sb))
#endif
// A warp multiplies 16 streams by 8 output channels. With Q8 operands it applies
// both FP32 scales after each 32-element integer dot product; FP16 operands have
// none, and e4m3 operands are scaled inside the instruction.
// Blocks is a constant so that the loop unrolls fully. Its loads can then
// overlap across blocks, while the accumulation order stays the same.
// A group of four lanes owns eight columns on two rows, eight rows apart.
// Registers 0/1 hold the first row, 2/3 the second.
template <int Blocks>
INLINE DEVICE void tensor_sums(const int *q, const float *d, const int *a, const float *s,
                               int stride, int row, int col, float (&acc)[4]) {
    int lane = reg_tid_x() % 32, rowInHalf = lane / 4, columnPair = lane % 4;
#if ASYNC_LOAD
    __attribute__((shared, aligned(16))) static int tiles[4][2][64];
    int (*buf)[64] = tiles[reg_tid_x() / 32];
    stage(buf[0], q + col * 8, lane);
#endif
#if FP16_PROJ
#pragma unroll
    for (int b = 0; b < Blocks * 2; b++) {
        const int *x = a + (row + rowInHalf) * HalfWordsPerRow + b * 8 + columnPair;
        const int *w = q + (b * stride + col) * 8 + lane;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(x[0]), "r"(x[8 * HalfWordsPerRow]), "r"(x[4]), "r"(x[8 * HalfWordsPerRow + 4]),
              "r"(w[0]), "r"(w[32]));
    }
#elif MX_IN
    // The scale bytes of four blocks share a word, per activation row and per
    // weight column.
    static_assert(Blocks % 4 == 0, "scale words cover four blocks");
    // The word of activation_scale_byte: lanes 4g and 4g + 1 get rows g and g + 8.
    const unsigned *rowScales =
        (const unsigned *)s + row * (ScalesPerRow / 4) + 2 * rowInHalf + (columnPair & 1);
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        const int *x = a + row * Q8WordsPerRow + b * 64 + lane;
        const int *w = q + (b * stride + col) * 8 + lane;
        unsigned sa = rowScales[b / 4 * TileRows];
        unsigned sb = ((const unsigned *)d)[b / 4 * stride + col + rowInHalf];
        // Accumulating in the instruction (z as the next block's input) makes
        // the driver issue one block's loads at a time: 40 registers instead of
        // up to 160, about 30% slower at 64 rows and 40% at 1. Start from zero and add.
        float z[4] = {};
        if (b % 4 == 0)
            MX_MMA(0);
        else if (b % 4 == 1)
            MX_MMA(1);
        else if (b % 4 == 2)
            MX_MMA(2);
        else
            MX_MMA(3);
#pragma unroll
        for (int i = 0; i < 4; i++)
            acc[i] += z[i];
    }
#else
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        // The tiles of activation_byte: eight rows below follow 8 rows later,
        // the second half of the block 32 words later.
        const int *x = a + row * Q8WordsPerRow + b * 64 + lane;
#if ASYNC_LOAD
        if (b + 1 < Blocks)
            stage(buf[(b + 1) % 2], q + ((b + 1) * stride + col) * 8, lane);
        if (b + 1 < Blocks)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        const int *w = buf[b % 2] + lane;
#else
        const int *w = q + (b * stride + col) * 8 + lane;
#endif
        int z[4];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
            : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
            : "r"(x[0]), "r"(x[8 * Q8WordsPerRow]), "r"(x[32]), "r"(x[8 * Q8WordsPerRow + 32]),
              "r"(w[0]), "r"(w[32]));
        Scales rows = *(const Scales *)(s + row * ScalesPerRow + b * TileRows + 2 * rowInHalf);
#pragma unroll
        for (int i = 0; i < 4; i++)
            acc[i] += z[i] * d[b * stride + col + 2 * columnPair + i % 2] * rows[i / 2];
    }
#endif
}

template <int Blocks>
DEVICE void tensor_blocks(const int *q, const float *d, const int *a, const float *s, float *y,
                          const int *meta, int stride) {
    int lane = reg_tid_x() % 32, rowInHalf = lane / 4, columnPair = lane % 4;
    int col = get_global_id(0) / WarpSize * TileCols;
    if (col >= stride)
        return;
    int row = ROW * TileRows;
    float acc[4] = {};
    tensor_sums<Blocks>(q, d, a, s, stride, row, col, acc);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = row + rowInHalf + i / 2 * 8;
        if (r < meta[BatchSize])
            y[r * stride + col + 2 * columnPair + i % 2] = acc[i];
    }
}

// Projections are specialized by their number of 32-column blocks, a constant
// that lets the loops unroll fully. Engine::gemm picks the entry point by name.
#define PROJECTION_KERNEL(kind, blocks)                                                            \
    KERNEL void kind##blocks(const int *__restrict__ q, const float *__restrict__ d,               \
                             const int *__restrict__ a, const float *__restrict__ s,               \
                             float *__restrict__ y, const int *__restrict__ meta, int stride) {    \
        kind##_blocks<blocks>(q, d, a, s, y, meta, stride);                                        \
    }

PROJECTION_KERNEL(tensor, 16)
PROJECTION_KERNEL(tensor, 24)

// As gemm_swiglu16: the four warps of a block cover 32 channels, one Q8 block,
// of 16 rows. They exchange the products through shared memory, where each warp
// then packs four rows.
KERNEL void tensor_swiglu16(const int *__restrict__ q, const float *__restrict__ d,
                            const int *__restrict__ a, const float *__restrict__ s,
                            char *__restrict__ out, float *__restrict__ scales,
                            const int *__restrict__ meta, int stride) {
    __attribute__((shared)) static float staged[TileRows][WarpSize];
    int warp = reg_tid_x() / 32, lane = reg_tid_x() % 32;
    int rowInHalf = lane / 4, columnPair = lane % 4;
    int channel = reg_cta_x() * WarpSize, row = ROW * TileRows;
    float up[4] = {}, gate[4] = {};
    tensor_sums<16>(q, d, a, s, stride, row, channel + warp * TileCols, up);
    tensor_sums<16>(q, d, a, s, stride, row, stride / 2 + channel + warp * TileCols, gate);
    // Only rows of the batch are staged. The condition also matters for speed: with
    // it the driver (595) lets the block loads overlap, using 255 registers instead
    // of 70. Without it, up to about 100 rows, this kernel was slower than separate
    // up, gate and swiglu kernels, since the weights come from DRAM.
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = rowInHalf + i / 2 * 8;
        if (row + r < meta[BatchSize])
            staged[r][warp * TileCols + 2 * columnPair + i % 2] = up[i] * silu(gate[i]);
    }
    asm volatile("bar.sync 0;" ::: "memory");
    for (int r = warp; r < TileRows; r += 4)
        if (row + r < meta[BatchSize])
            store_activation(staged[r][lane], channel + lane, out, scales, row + r);
}

#endif
#if KV_INT8
// One warp quantizes one head: lane l holds channels l and l + 32.
DEVICE void pack_head(half *cache, size_t position, int group, float lo, float hi) {
    int lane = reg_tid_x() % 32;
    float peak = fmax(fmax(0.f, fabs(lo)), fabs(hi));
    for (int mask = 16; mask; mask /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(peak), "r"(mask));
        peak = fmax(peak, other);
    }
    float scale = peak / 127.f;
    if (!lane)
        vstore_half(scale, kv_scale(position, group), cache);
    float denom = scale == 0 ? 1.f : scale;
    char *codes = (char *)(cache + kv_codes(position, group));
    codes[lane] = convert_char_sat(round(lo / denom));
    codes[lane + 32] = convert_char_sat(round(hi / denom));
}
#endif

KERNEL void rotary(const float *__restrict__ table, const int *__restrict__ meta,
                   float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
                   half *__restrict__ keys, half *__restrict__ values) {
    meta += ROW * MetaWidth;
    q += ROW * ProjectionStride;
    k += ROW * ProjectionStride;
    v += ROW * ProjectionStride;
#if !KV_INT8
    keys += KV_OFFSET;
    values += KV_OFFSET;
#endif
    int i = get_global_id(0), j = i / 32 * HeadWidth + i % 32, pos = meta[Position];
    float c = table[pos * HeadWidth + i % 32], s = table[pos * HeadWidth + 32 + i % 32];
    float a = q[j], b = q[j + 32];
    q[j] = a * c - b * s;
    q[j + 32] = a * s + b * c;
#if KV_INT8
    // Four warps: the rotated keys of both heads, then their values.
    if (i < 2 * KvHeads * WarpSize) {
        int warp = i / WarpSize, group = warp % KvHeads, lane = i % WarpSize;
        size_t position = (size_t)meta[Slot] * CONTEXT + pos;
        const float *x = (warp < KvHeads ? k : v) + group * HeadWidth;
        float lo = x[lane], hi = x[lane + 32];
        if (warp < KvHeads)
            pack_head(keys, position, group, lo * c - hi * s, lo * s + hi * c);
        else
            pack_head(values, position, group, lo, hi);
    }
#else
    if (i < HeadWidth) {
        int p = pos * KvWidth + j;
        vstore_half(k[j] * c - k[j + 32] * s, p, keys);
        vstore_half(k[j] * s + k[j + 32] * c, p + 32, keys);
        vstore_half(v[j], p, values);
        vstore_half(v[j + 32], p + 32, values);
    }
#endif
}

// Attention works on fixed tiles of positions. Each tile is reduced on its own to
// a partial softmax and the partials are folded in position order, so a result
// does not depend on the batch or on which blocks compute the tiles.
constexpr int Tile = 128;
static_assert(Tile == QueriesPerKv * WarpSize, "one thread per position, one warp per query head");

// A CTA serves the query heads that share one cached head. It loads that head for
// one position per thread, as vectors issued together so that they overlap.
// Read from and written over half memory, hence may_alias.
typedef unsigned Chunk __attribute__((ext_vector_type(4), may_alias));
constexpr int Chunks = HeadWidth / (KV_INT8 ? 16 : 8);
// A cached head of one position, as loaded.
struct Head {
    Chunk x[Chunks];
#if KV_INT8
    half scale;
#endif
};
// A view of four neighbouring floats of TileMemory.q, hence may_alias.
typedef float Float4 __attribute__((ext_vector_type(4), may_alias));

struct TileMemory {
    // The four query heads, interleaved. Scalars, so that each thread stores its
    // own, aligned so that score_position can load a channel as one vector.
    __attribute__((aligned(16))) float q[HeadWidth][QueriesPerKv];
    float scores[QueriesPerKv][Tile];
    // Values as cached: two signed bytes in each half, or two halves in each word.
    Chunk values[Tile][Chunks];
#if KV_INT8
    float scales[Tile];
#endif
};

// The softmax of one query head over a range of positions. Each lane of the
// head's warp holds two value channels.
struct Partial {
    float peak, total, sum[2];
};

DEVICE Partial no_positions() {
    return {-__builtin_inff(), 0.f, {0.f, 0.f}};
}

// For INT8, cache is the whole buffer and position counts over all slots. For
// FP16, cache starts at the head of the slot's first position.
#if KV_INT8
typedef size_t KvPosition;
#else
typedef int KvPosition;
#endif
DEVICE void load_head(Head &head, const half *cache, KvPosition position, int group) {
#if KV_INT8
    const half *src = cache + kv_codes(position, group);
    head.scale = cache[kv_scale(position, group)];
#else
    const half *src = cache + position * KV_STRIDE;
#endif
#pragma unroll
    for (int j = 0; j < Chunks; ++j)
        head.x[j] = ((const Chunk *)src)[j];
}

DEVICE float from_half(unsigned short bits) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

#if KV_INT8
// The two bytes of channels 2j and 2j + 1.
DEVICE half pair_bits(const Chunk (&x)[Chunks], int j) {
    return x[j / 8][j / 2 % 4] >> (j % 2 * 16);
}

DEVICE void byte_pair(half bits, float scale, float &even, float &odd) {
    even = (signed char)(bits & 255) * scale;
    odd = (signed char)(bits >> 8) * scale;
}
#endif

// Channels 2j and 2j + 1 of a loaded head.
DEVICE void head_pair(const Head &head, int j, float &even, float &odd) {
#if KV_INT8
    byte_pair(pair_bits(head.x, j), from_half(head.scale), even, odd);
#else
    unsigned bits = head.x[j / 4][j % 4];
    even = from_half(bits);
    odd = from_half(bits >> 16);
#endif
}

DEVICE void stage_values(TileMemory &m, int t, const Head &head) {
#pragma unroll
    for (int j = 0; j < Chunks; ++j)
        m.values[t][j] = head.x[j];
#if KV_INT8
    m.scales[t] = from_half(head.scale);
#endif
}

DEVICE void staged_pair(const TileMemory &m, int t, int j, float &even, float &odd) {
#if KV_INT8
    byte_pair(pair_bits(m.values[t], j), m.scales[t], even, odd);
#else
    unsigned bits = m.values[t][j / 4][j % 4];
    even = from_half(bits);
    odd = from_half(bits >> 16);
#endif
}

// Score one position against the four query heads.
DEVICE void score_position(TileMemory &m, int t, const Head &key) {
    float dot[QueriesPerKv] = {};
#pragma unroll
    for (int j = 0; j < HeadWidth / 2; ++j) {
        float k[2];
        head_pair(key, j, k[0], k[1]);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            Float4 q = *(const Float4 *)m.q[2 * j + c];
#pragma unroll
            for (int h = 0; h < QueriesPerKv; ++h)
                dot[h] += q[h] * k[c];
        }
    }
#pragma unroll
    for (int h = 0; h < QueriesPerKv; ++h)
        m.scores[h][t] = dot[h] / 8.f;
}

// Run by the warp of one query head over the staged scores and values.
DEVICE Partial reduce_tile(TileMemory &m, int warp, int count) {
    int lane = reg_tid_x() % 32;
    float *scores = m.scores[warp];
    Partial part = no_positions();
    for (int t = lane; t < count; t += 32)
        part.peak = fmax(part.peak, scores[t]);
    for (int mask = 16; mask; mask /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
            : "=f"(other)
            : "f"(part.peak), "r"(mask));
        part.peak = fmax(part.peak, other);
    }
    // Where every score is -inf, -inf - -inf would be NaN. Subtracting 0 instead
    // gives weights of 0, that is no_positions(); NaN scores still give NaN.
    float base = part.peak == -__builtin_inff() ? 0.f : part.peak;
    for (int t = lane; t < count; t += 32) {
        scores[t] = exp(scores[t] - base);
        part.total += scores[t];
    }
    for (int mask = 16; mask; mask /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
            : "=f"(other)
            : "f"(part.total), "r"(mask));
        part.total += other;
    }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    // Load a block of positions ahead so the loads overlap; add in position order.
    constexpr int Block = 8;
    int t = 0;
    for (; t + Block <= count; t += Block) {
        float p[Block], even[Block], odd[Block];
#pragma unroll
        for (int i = 0; i < Block; ++i) {
            p[i] = scores[t + i];
            staged_pair(m, t + i, lane, even[i], odd[i]);
        }
#pragma unroll
        for (int i = 0; i < Block; ++i) {
            part.sum[0] += p[i] * even[i];
            part.sum[1] += p[i] * odd[i];
        }
    }
    for (; t < count; ++t) {
        float even, odd;
        staged_pair(m, t, lane, even, odd);
        part.sum[0] += scores[t] * even;
        part.sum[1] += scores[t] * odd;
    }
    return part;
}

// The only way partials are combined: always in position order. A partial with
// total 0 has no position with any weight, and its peak may be -inf.
DEVICE void fold(Partial &all, const Partial &next) {
    if (next.total == 0.f)
        return;
    if (all.total == 0.f) {
        all = next;
        return;
    }
    float peak = fmax(all.peak, next.peak);
    float kept = exp(all.peak - peak), added = exp(next.peak - peak);
    all.total = all.total * kept + next.total * added;
#pragma unroll
    for (int c = 0; c < 2; ++c)
        all.sum[c] = all.sum[c] * kept + next.sum[c] * added;
    all.peak = peak;
}

// Split launches pass partials through VRAM, one per row, query head and tile:
// the value sums by channel, then the peak and the total.
constexpr int PartialFloats = HeadWidth + 2;
constexpr int MaxTiles = (CONTEXT + Tile - 1) / Tile;

DEVICE float *partials_of(float *partials, int h) {
    return partials + (size_t)(ROW * QueryHeads + h) * MaxTiles * PartialFloats;
}

DEVICE void write_partial(const Partial &part, float *dst) {
    int lane = reg_tid_x() % 32;
    dst[2 * lane] = part.sum[0];
    dst[2 * lane + 1] = part.sum[1];
    if (!lane) {
        dst[HeadWidth] = part.peak;
        dst[HeadWidth + 1] = part.total;
    }
}

DEVICE Partial read_partial(const float *src) {
    int lane = reg_tid_x() % 32;
    return {src[HeadWidth], src[HeadWidth + 1], {src[2 * lane], src[2 * lane + 1]}};
}

// Normalize, then regroup the channels for store_activation, which packs one
// warp of consecutive outputs. stage is a shared array of the warp. A head whose
// scores are all -inf attends to nothing and gets zeros, not 0 / 0.
DEVICE void store_head(const Partial &all, int h, float *stage, char *out, float *scales) {
    int lane = reg_tid_x() % 32;
    float total = all.total == 0.f ? 1.f : all.total;
    stage[2 * lane] = all.sum[0] / total;
    stage[2 * lane + 1] = all.sum[1] / total;
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    float lo = stage[lane], hi = stage[lane + 32];
    store_activation(lo, h * HeadWidth + lane, out, scales);
    store_activation(hi, h * HeadWidth + lane + 32, out, scales);
}

// A CTA serves one (row, cached head): every thread scores one position of a tile
// for the four query heads, then warp h reduces head h. The next tile is loaded
// while the current one is reduced. With Split, several CTAs share the tiles of a
// cached head and leave the partials for attention_merge; otherwise one CTA
// folds them itself and writes the output.
//
// With Rotate the block also does the work of rotary for its heads: it rotates its
// queries while staging them and, if it reads the current position, caches that
// key and value first. The few-row path saves a launch per layer this way.
struct Rope {
    const float *table, *k, *v;
};

template <bool Split, bool Rotate>
DEVICE void attend(TileMemory &memory, const int *meta, const float *q, const half *keys,
                   const half *values, float *partials, char *out, float *scales, Rope rope) {
    meta += ROW * MetaWidth;
    int t = reg_tid_x(), warp = t / 32, group = reg_cta_x() % KvHeads;
    int n = meta[Position] + 1, head = group * QueriesPerKv;
    int first = 0, last = (n + Tile - 1) / Tile;
    if (Split) {
        int part = reg_cta_x() / KvHeads, parts = reg_ncta_x() / KvHeads, tiles = last;
        first = tiles * part / parts;
        last = tiles * (part + 1) / parts;
        if (first == last)
            return;
        partials = partials_of(partials, head + warp);
    }
#if KV_INT8
    KvPosition start = (size_t)meta[Slot] * CONTEXT;
#else
    KvPosition start = 0;
    keys += KV_OFFSET + group * HEAD_WORDS;
    values += KV_OFFSET + group * HEAD_WORDS;
#endif
    q += ROW * ProjectionStride + head * HeadWidth;
    if (Rotate) {
        const float *angle = rope.table + (n - 1) * HeadWidth;
        for (int i = t; i < QueriesPerKv * HeadWidth; i += Tile) {
            int channel = i % HeadWidth, pair = i - channel / 32 * 32;
            float a = q[pair], b = q[pair + 32];
            float c = angle[channel % 32], s = angle[32 + channel % 32];
            memory.q[channel][i / HeadWidth] = channel < 32 ? a * c - b * s : a * s + b * c;
        }
        if (last * Tile >= n) {
            const float *k = rope.k + ROW * ProjectionStride + group * HeadWidth;
            const float *v = rope.v + ROW * ProjectionStride + group * HeadWidth;
#if KV_INT8
            // As in rotary: warp 0 packs the rotated key, warp 1 the value.
            if (t < 2 * WarpSize) {
                int lane = t % WarpSize;
                float c = angle[lane], s = angle[lane + 32];
                const float *x = t < WarpSize ? k : v;
                float lo = x[lane], hi = x[lane + 32];
                size_t position = start + n - 1;
                if (t < WarpSize)
                    pack_head((half *)keys, position, group, lo * c - hi * s, lo * s + hi * c);
                else
                    pack_head((half *)values, position, group, lo, hi);
            }
#else
            half *key = (half *)keys + (n - 1) * KV_STRIDE;
            half *value = (half *)values + (n - 1) * KV_STRIDE;
            if (t < 32) {
                float c = angle[t], s = angle[t + 32];
                vstore_half(k[t] * c - k[t + 32] * s, t, key);
                vstore_half(k[t] * s + k[t + 32] * c, t + 32, key);
                vstore_half(v[t], t, value);
                vstore_half(v[t + 32], t + 32, value);
            }
#endif
        }
    } else {
        for (int i = t; i < QueriesPerKv * HeadWidth; i += Tile)
            memory.q[i % HeadWidth][i / HeadWidth] = q[i];
    }
    // Also makes the cached key and value visible to the thread that loads them.
    asm volatile("bar.sync 0;" ::: "memory");

    Head key, value;
    int position = first * Tile + t;
    if (position < n) {
        load_head(key, keys, start + position, group);
        load_head(value, values, start + position, group);
    }
    Partial all = no_positions();
    for (int tile = first; tile < last; ++tile) {
        int count = n - tile * Tile < Tile ? n - tile * Tile : Tile;
        if (t < count) {
            score_position(memory, t, key);
            stage_values(memory, t, value);
        }
        position += Tile;
        if (tile + 1 < last && position < n) {
            load_head(key, keys, start + position, group);
            load_head(value, values, start + position, group);
        }
        asm volatile("bar.sync 0;" ::: "memory");
        Partial part = reduce_tile(memory, warp, count);
        if (Split)
            write_partial(part, partials + tile * PartialFloats);
        else
            fold(all, part);
        asm volatile("bar.sync 0;" ::: "memory");
    }
    if (!Split)
        store_head(all, head + warp, memory.scores[warp], out, scales);
}

KERNEL void attention(const int *__restrict__ meta, const float *__restrict__ q,
                      const half *__restrict__ keys, const half *__restrict__ values,
                      char *__restrict__ out, float *__restrict__ scales) {
    __attribute__((shared)) static TileMemory memory;
    attend<false, false>(memory, meta, q, keys, values, nullptr, out, scales, {});
}

KERNEL void attention_rope(const int *__restrict__ meta, const float *__restrict__ q,
                           half *__restrict__ keys, half *__restrict__ values,
                           char *__restrict__ out, float *__restrict__ scales,
                           const float *__restrict__ table, const float *__restrict__ k,
                           const float *__restrict__ v) {
    __attribute__((shared)) static TileMemory memory;
    attend<false, true>(memory, meta, q, keys, values, nullptr, out, scales, {table, k, v});
}

// The grid holds KvHeads blocks per split in x.
KERNEL void attention_split(const int *__restrict__ meta, const float *__restrict__ q,
                            const half *__restrict__ keys, const half *__restrict__ values,
                            float *__restrict__ partials) {
    __attribute__((shared)) static TileMemory memory;
    attend<true, false>(memory, meta, q, keys, values, partials, nullptr, nullptr, {});
}

KERNEL void attention_rope_split(const int *__restrict__ meta, const float *__restrict__ q,
                                 half *__restrict__ keys, half *__restrict__ values,
                                 float *__restrict__ partials, const float *__restrict__ table,
                                 const float *__restrict__ k, const float *__restrict__ v) {
    __attribute__((shared)) static TileMemory memory;
    attend<true, true>(memory, meta, q, keys, values, partials, nullptr, nullptr, {table, k, v});
}

// One CTA per (row, cached head), warp h folding the partials of head h.
KERNEL void attention_merge(const int *__restrict__ meta, float *__restrict__ partials,
                            char *__restrict__ out, float *__restrict__ scales) {
    __attribute__((shared)) static float stage[QueriesPerKv][HeadWidth];
    meta += ROW * MetaWidth;
    int warp = reg_tid_x() / 32, h = reg_cta_x() * QueriesPerKv + warp;
    int tiles = (meta[Position] + Tile) / Tile;
    const float *src = partials_of(partials, h);
    Partial all = no_positions();
    // Load a block of partials ahead so the loads overlap; fold in tile order.
    constexpr int Block = 8;
    for (int first = 0; first < tiles; first += Block) {
        Partial part[Block];
#pragma unroll
        for (int i = 0; i < Block; ++i)
            if (first + i < tiles)
                part[i] = read_partial(src + (first + i) * PartialFloats);
#pragma unroll
        for (int i = 0; i < Block; ++i)
            if (first + i < tiles)
                fold(all, part[i]);
    }
    store_head(all, h, stage[warp], out, scales);
}

KERNEL void conv(const int *__restrict__ meta, const float *__restrict__ input,
                 float *__restrict__ history, const float *__restrict__ w,
                 const float *__restrict__ bias, float *__restrict__ out) {
    meta += ROW * MetaWidth;
    input += ROW * ProjectionStride;
    out += ROW * ConvWidth;
    history += meta[Slot] * ConvWidth * 4;
    int i = get_global_id(0);
    history += i * 4;
    for (int j = 0; j < 3; ++j)
        history[j] = meta[Position] ? history[j + 1] : 0.f;
    history[3] = input[GateWidth + i];
    float sum = 0;
    for (int j = 0; j < 4; ++j)
        sum += history[j] * w[i * 4 + j];
    out[i] = silu(sum + bias[i]);
}
#if STATE_BITS <= 8
typedef signed char State;
// Four chunks per channel in [chunk][channel] order for contiguous warp loads.
// INT4 uses the symmetric range -7..7 and stores two signed nibbles per byte.
constexpr int ChunkValues = 16, StateChunks = StateSize / ChunkValues;
constexpr int PerWord = 32 / STATE_BITS, SignBit = 1 << (STATE_BITS - 1);
constexpr int StateMax = SignBit - 1, StateMask = 2 * SignBit - 1;
typedef unsigned StateChunk __attribute__((ext_vector_type(ChunkValues / PerWord)));

// The values of one chunk before quantization, from its slice of B. Both passes
// of mamba compute them here, so they get the same bits.
DEVICE void next_values(StateChunk chunk, float factor, float drive, const float *b,
                        float (&v)[ChunkValues]) {
#pragma unroll
    for (int j = 0; j < ChunkValues; ++j) {
        unsigned bits = chunk[j / PerWord] >> (j % PerWord * STATE_BITS);
        int value = int((bits & StateMask) ^ SignBit) - SignBit;
        v[j] = factor * value + drive * b[j];
    }
}
#elif STATE_BITS == 16
typedef half State;
#else
typedef float State;
#endif
KERNEL void mamba(const int *__restrict__ meta, const float *__restrict__ input,
                  const float *__restrict__ xbc, State *__restrict__ state,
                  const float *__restrict__ bias, const float *__restrict__ a,
                  const float *__restrict__ d, char *__restrict__ out, float *__restrict__ scales) {
    meta += ROW * MetaWidth;
    input += ROW * ProjectionStride;
    xbc += ROW * ConvWidth;

    int i = get_global_id(0), h = i / ChannelsPerHead;
    float t = input[DeltaOffset + h] + bias[h];
    float delta = fmax(t, 0.f) + log1p(exp(-fabs(t)));
    float decay = exp(delta * a[h]), sum = 0;
#if STATE_BITS <= 8
    // INT4 uses a separate FP32 scale for each group of 16, INT8 one per channel.
    state += meta[Slot] * Channels * QuantizedStateBytes;
    float *scale = (float *)(state + Channels * StateBytes) + i;
    StateChunk *chunks = (StateChunk *)state + i;
    StateChunk old[StateChunks];
#pragma unroll
    for (int n = 0; n < StateChunks; ++n)
        old[n] = chunks[n * Channels];
    // B and C are the same for every channel: the 128 threads of a block stage one copy.
    __attribute__((shared)) static float bc[2 * StateSize];
    bc[reg_tid_x()] = xbc[BOffset + reg_tid_x()];
    asm volatile("bar.sync 0;" ::: "memory");
    float drive = delta * xbc[i];
    constexpr int group = StateChunks / StateScales;
#pragma unroll
    for (int g = 0; g < StateScales; ++g) {
        float &group_scale = scale[g * Channels];
        float factor = meta[Position] ? decay * group_scale : 0.f;
        // Two passes: the first finds the peak and the output, the second computes the
        // values again and quantizes them. The compilers keep only part of the first
        // pass in registers; making them recompute all of it was slower.
        float peak = 0.f;
#pragma unroll
        for (int n = g * group; n < (g + 1) * group; ++n) {
            float v[ChunkValues];
            next_values(old[n], factor, drive, bc + n * ChunkValues, v);
#pragma unroll
            for (int j = 0; j < ChunkValues; ++j) {
                peak = fmax(peak, fabs(v[j]));
                sum += v[j] * bc[StateSize + n * ChunkValues + j];
            }
        }
        group_scale = peak / StateMax;
        float inv = peak == 0.f ? 0.f : float(StateMax) / peak;
#pragma unroll
        for (int n = g * group; n < (g + 1) * group; ++n) {
            float v[ChunkValues];
            next_values(old[n], factor, drive, bc + n * ChunkValues, v);
            StateChunk packed = {};
#pragma unroll
            for (int j = 0; j < ChunkValues; ++j) {
                int val;
                asm("cvt.rni.s32.f32 %0, %1;" : "=r"(val) : "f"(v[j] * inv));
                packed[j / PerWord] |= (unsigned(val) & StateMask) << (j % PerWord * STATE_BITS);
            }
            chunks[n * Channels] = packed;
        }
    }
#else
    state += meta[Slot] * Channels * StateSize;
    for (int j = 0; j < StateSize; ++j) {
        int k = j * Channels + i;
#if STATE_BITS == 16
        float next = (meta[Position] ? decay * vload_half(k, state) : 0.f) +
                     delta * xbc[i] * xbc[BOffset + j];
        vstore_half(next, k, state);
        sum += next * xbc[COffset + j];
#else
        state[k] = (meta[Position] ? decay * state[k] : 0.f) + delta * xbc[i] * xbc[BOffset + j];
        sum += state[k] * xbc[COffset + j];
#endif
    }
#endif
    store_activation((sum + xbc[i] * d[h]) * silu(input[i]), i, out, scales);
}

// Four warps per stream. Equal logits select the last index.
// Rows are 16-byte aligned, so each thread loads four neighbouring logits at once.
// NaN never wins; a row holding only NaN selects index 0.
typedef float LogitBlock __attribute__((ext_vector_type(4)));
KERNEL void greedy(const float *__restrict__ logits, int *__restrict__ result,
                   int *__restrict__ meta) {
    constexpr int Lanes = sizeof(LogitBlock) / sizeof(float), Stride = 128 * Lanes;
    logits += ROW * VocabSize;
    int lane = reg_tid_x(), best = 0;
    float high = -__builtin_inff();
#pragma unroll 16
    for (int i = lane * Lanes; i < VocabSize; i += Stride) {
        LogitBlock v = *(const LogitBlock *)(logits + i);
#pragma unroll
        for (int c = 0; c < Lanes; ++c)
            if (v[c] >= high) {
                high = v[c];
                best = i + c;
            }
    }
    for (int delta = 16; delta; delta /= 2) {
        float v;
        int idx;
        asm("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(v) : "f"(high), "r"(delta));
        asm("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(idx) : "r"(best), "r"(delta));
        if (v > high || (v == high && idx > best)) {
            high = v;
            best = idx;
        }
    }
    __attribute__((shared)) static float peaks[4];
    __attribute__((shared)) static int winners[4];
    if (!(lane % 32)) {
        peaks[lane / 32] = high;
        winners[lane / 32] = best;
    }
    asm volatile("bar.sync 0;" ::: "memory");
    if (!lane) {
        for (int w = 1; w < 4; ++w) {
            int idx = winners[w];
            float v = peaks[w];
            if (v > high || (v == high && idx > best)) {
                high = v;
                best = idx;
            }
        }
        // The metadata tail holds one private step counter per active row.
        // No other block reads this row until the next kernel launch.
        int width = meta[BatchSize];
        int step = meta[width * MetaWidth + ROW]++;
        result[step * width + ROW] = best;
        meta[ROW * MetaWidth + Token] = best;
        meta[ROW * MetaWidth + Position]++;
    }
}
