// Device pointers uploaded once by Engine::setup.
struct Matrix {
    const int *q;
    const float *d;
};
struct Layer {
    const float *norm;
    half *keys, *values;
    float *history;
    const float *conv_w, *conv_b;
    State *state;
    const float *dt, *decay, *skip, *ffn_norm;
    Matrix qkv, input, att_out, m_out, up_gate, down;
};
static_assert(sizeof(Layer) == 23 * 8, "layer pointer layout");

DEVICE void barrier() { asm volatile("bar.sync 0;" ::: "memory"); }

DEVICE float dot(Matrix w, const int *a, const float *s, int blocks, int stride, int col) {
    float acc = 0;
    for (int b = 0; b < blocks; ++b) {
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k = b * 8 + j;
            int word = w.q[k * stride + col];
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(word), "r"(a[k]));
        }
        acc += sum * w.d[b * stride + col] * s[b];
    }
    return acc;
}

template <int Cols, int Rows>
DEVICE void project(Matrix w, const int *a, const float *s, float (&out)[Rows]) {
    for (int i = reg_tid_x(); i < Rows; i += BlockSize)
        out[i] = dot(w, a, s, Cols / 32, Rows, i);
}

#define SHARED __attribute__((shared)) static
KERNEL void megakernel(int *meta, int *result, const int *embedding, const float *scale,
                       const float *rope, const Layer *layers, const float *final_norm,
                       float *scores, int sample) {
    SHARED float x[512], qkv[768], input[1688], xbc[896], att[512], m[512], up[1536], down[512];
    SHARED int packed[Q8WordsPerRow];
    SHARED float s[ScalesPerRow];
    char *a = (char *)packed;
    int row = reg_cta_y(), lane = reg_tid_x();
    int *info = meta + row * MetaWidth;
    scores += row * 8 * CONTEXT;
    for (int i = lane; i < ModelWidth; i += BlockSize)
        do_embed(0, i, info, (const char *)embedding, scale, x);

    for (int l = 0; l < 24; ++l) {
        const Layer &w = layers[l];
        norm_pack(x, w.norm, down, down, l != 0, a, s);
        barrier();
        project<512>(w.qkv, packed, s, qkv);
        project<512>(w.input, packed, s, input);
        barrier();
        rotary(rope, info, qkv, w.keys, w.values, lane);
        barrier();
        attention(info, qkv, w.keys, w.values, scores, a, s);
        barrier();
        project<512>(w.att_out, packed, s, att);
        for (int i = lane; i < ConvWidth; i += BlockSize)
            conv(info, input, w.history, w.conv_w, w.conv_b, xbc, i);
        barrier();
        for (int i = lane; i < Channels; i += BlockSize)
            mamba(info, input, xbc, w.state, w.dt, w.decay, w.skip, a, s, i);
        barrier();
        project<768>(w.m_out, packed, s, m);
        // Each thread consumes its own residual columns before norm_pack's barrier.
        norm_pack(x, w.ffn_norm, att, m, 2, a, s);
        barrier();
        project<512>(w.up_gate, packed, s, up);
        barrier();
        for (int i = lane; i < FfnWidth; i += BlockSize)
            swiglu(up, a, s, i);
        barrier();
        project<768>(w.down, packed, s, down);
    }
    if (!sample)
        return;
    norm_pack(x, final_norm, down, down, 1, a, s);
    barrier();
    // Reduce directly from registers, without materializing the vocabulary in VRAM.
    SHARED float highs[BlockSize];
    SHARED int ids[BlockSize];
    float high = -__builtin_inff();
    int best = lane;
    for (int i = lane; i < VocabSize; i += BlockSize) {
        float v = dot({embedding, scale}, packed, s, 16, VocabSize, i);
        if (v >= high) {
            high = v;
            best = i;
        }
    }
    highs[lane] = high;
    ids[lane] = best;
    barrier();
    if (!lane) {
        for (int i = 1; i < BlockSize; ++i) {
            if (highs[i] > high || (highs[i] == high && ids[i] > best)) {
                high = highs[i];
                best = ids[i];
            }
        }
        int width = meta[BatchSize];
        int step = meta[width * MetaWidth + row]++;
        result[step * width + row] = best;
        info[Token] = best;
        info[Position]++;
    }
}
