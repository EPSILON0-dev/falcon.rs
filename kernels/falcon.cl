// meta = [token, position, persistent slot, batch size] for each dense row.
// VNNI projections use dimension 0 for stream tiles. Other kernels use ROW.
#define ROW get_global_id(1)
#define KV_OFFSET (meta[2] * CONTEXT * 128)
#pragma OPENCL FP_CONTRACT OFF
float silu(float x) { return x / (1.f + exp(-x)); }

kernel void embed(global const int *meta, global const char *q, global const float *d,
                  global float *x) {
    meta += ROW * 4;
    x += ROW * 512;
    int i = get_global_id(0), j = (meta[0] / 8) * 512 + i, lane = meta[0] % 8;
#if VNNI
    int block = meta[0] / 16 * 16 + i / 32;
    x[i] = ((int)(uchar)q[block * 512 + (i % 32) / 4 * 64 + meta[0] % 16 * 4 + i % 4] - 128) *
           d[block * 16 + meta[0] % 16];
#else
    x[i] = q[j * 8 + lane] * d[(j / 32) * 8 + lane];
#endif
}

#if VNNI
inline void pack(float16 u, float16 v, global char *a, global float *s, int b) {
    float16 m = max(fabs(u), fabs(v));
    float8 m8 = max(m.lo, m.hi);
    float4 m4 = max(m8.lo, m8.hi);
    float2 m2 = max(m4.lo, m4.hi);
    float scale = max(m2.x, m2.y) / 127.f;
    s[b] = scale;
    float denom = scale == 0.f ? 1.f : scale;
    char16 lo = convert_char16_sat(round(u / denom)), hi = convert_char16_sat(round(v / denom));
    vstore16(lo, 2 * b, a);
    vstore16(hi, 2 * b + 1, a);
    int16 p = convert_int16(lo) + convert_int16(hi);
    int8 p8 = p.lo + p.hi;
    int4 p4 = p8.lo + p8.hi;
    // Preserve the signed integer correction as bits beside the 24 scales.
    s[b + 24] = as_float(-128 * (p4.x + p4.y + p4.z + p4.w));
}

kernel void norm_pack(global float *x, global const float *w, global const float *left,
                      global const float *right, int mode, global char *a, global float *s) {
    x += ROW * 512;
    left += ROW * 512;
    right += ROW * 512;
    float16 sum = 0;
    for (int i = 0; i < 32; ++i) {
        float16 z = vload16(i, x);
        if (mode) {
            float16 add = vload16(i, left);
            if (mode == 2)
                add += vload16(i, right);
            z += add;
            vstore16(z, i, x);
        }
        sum += z * z;
    }
    float8 v = sum.lo + sum.hi;
    float4 u = v.lo + v.hi;
    float inv = 1.f / sqrt(((u.x + u.y) + (u.z + u.w)) / 512.f + 1e-5f);
    for (int i = 0; i < 16; ++i)
        pack(vload16(2 * i, x) * inv * vload16(2 * i, w),
             vload16(2 * i + 1, x) * inv * vload16(2 * i + 1, w), a + ROW * 768, s + ROW * 48, i);
}

kernel void gate_pack(global const float *up, global char *a, global float *s) {
    global const float *gate = up + 768;
    int b = get_global_id(0), j = ROW * 96 + b * 2;
    float16 l = vload16(j, gate), h = vload16(j + 1, gate);
    pack(vload16(j, up) * (l / (1.f + exp(-l))), vload16(j + 1, up) * (h / (1.f + exp(-h))),
         a + ROW * 768, s + ROW * 48, b);
}
#else
kernel void rms(global const float *x, global const float *w, global float *y) {
    x += ROW * 512;
    y += ROW * 512;
    float sum = 0;
    for (int j = 0; j < 512; ++j)
        sum += x[j] * x[j];
    float inv = 1.f / sqrt(sum / 512.f + 1e-5f);
    for (int i = 0; i < 512; ++i)
        y[i] = x[i] * inv * w[i];
}

#endif
kernel void quantize(global const float *x, global char *a, global float *s) {
    x += ROW * get_global_size(0) * 32;
    a += ROW * 768;
    s += ROW * (VNNI ? 48 : 24);
    int b = get_global_id(0);
#if VNNI
    pack(vload16(2 * b, x), vload16(2 * b + 1, x), a, s, b);
#else
    float peak = 0;
    for (int i = 0; i < 32; ++i)
        peak = fmax(peak, fabs(x[b * 32 + i]));
    float scale = peak / 127.f;
    s[b] = scale;
    for (int i = 0; i < 32; ++i)
        a[b * 32 + i] = (scale == 0 ? 0 : convert_char_sat(round(x[b * 32 + i] / scale)));
#endif
}

#if VNNI
// PoCL x86: 16 output lanes, 8 streams per work item.
inline void dot_tile(global const char *restrict q, global const float *restrict d,
                     global const char *restrict a, global const float *restrict s, int blocks,
                     global float *restrict y, global const int *meta, size_t col, size_t stride) {
    size_t base = get_global_id(0) * 8, count = meta[3] - base;
    float16 acc[8] = {0};
    for (size_t b = 0; b < blocks; ++b) {
        size_t k = col * blocks + b;
        int16 sums[8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
            sums[r] = (int16)as_int(s[(base + r) * 48 + b + 24]);
#pragma unroll 4
        for (size_t j = 0; j < 8; ++j) {
            int16 weights = vload16(k * 8 + j, (global const int *)q);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                global const int *x = ((global const int *)a) + (base + r) * 192 + b * 8 + j;
                __asm__("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(sums[r]) : "v"(weights), "m"(*x));
            }
        }
        float16 scale = vload16(k, d);
#pragma unroll
        for (int r = 0; r < 8; ++r)
            acc[r] = fma(convert_float16(sums[r]) * scale, s[(base + r) * 48 + b], acc[r]);
    }
    for (int r = 0; r < 8 && r < count; ++r) {
        global float *dst = y + (base + r) * stride + col * 16;
        if (col * 16 + 16 > stride)
            vstore8(acc[r].lo, 0, dst);
        else
            vstore16(acc[r], 0, dst);
    }
}
kernel void gemm(global const char *restrict q, global const float *restrict d,
                 global const char *restrict a, global const float *restrict s, int blocks,
                 global float *restrict y, global const int *meta) {
    size_t stride = get_global_size(1) * 16;
    // The combined Q/K/V/SSM projection has an eight-lane tail.
    dot_tile(q, d, a, s, blocks, y, meta, get_global_id(1), stride == 2464 ? 2456 : stride);
}

kernel void outputs(global const char *q, global const float *d, global const char *a,
                    global const float *s, global float *att, global const char *w,
                    global const float *sc, global const char *x, global const float *xs,
                    global float *m, global const int *meta) {
    size_t i = get_global_id(1);
    if (i < 32)
        dot_tile(q, d, a, s, 16, att, meta, i, 512);
    else
        dot_tile(w, sc, x, xs, 24, m, meta, i - 32, 512);
}
#else
// 4 streams x 8 outputs per work item. Keep the integer accumulation
// within one Q8 block, then apply both scales before the next block.
kernel void gemm(global const char *restrict q, global const float *restrict d,
                 global const char *restrict a, global const float *restrict s, int blocks,
                 global float *restrict y, global const int *meta) {
    int col = get_global_id(0), stride = get_global_size(0);
    int base = ROW * 4, count = meta[3] - base;
    float8 acc[4] = {0};
    for (int b = 0; b < blocks; ++b) {
        int k = col * blocks + b;
        int8 sums[4] = {0};
        // The common case has no per-element bounds checks.
        if (count >= 4) {
#pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                int8 weights = convert_int8(vload8(k * 32 + j, q));
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sums[r] += weights * (int)a[(base + r) * 768 + b * 32 + j];
            }
        } else {
            for (int r = 0; r < count; ++r) {
                int8 sum = 0;
#pragma unroll 4
                for (int j = 0; j < 32; ++j)
                    sum +=
                        convert_int8(vload8(k * 32 + j, q)) * (int)a[(base + r) * 768 + b * 32 + j];
                sums[r] = sum;
            }
        }
        float8 scale = vload8(k, d);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < count)
                acc[r] += convert_float8(sums[r]) * scale * s[(base + r) * 24 + b];
    }
    for (int r = 0; r < 4 && r < count; ++r)
        vstore8(acc[r], (base + r) * stride + col, y);
}

#endif
#if VNNI
// Two KV heads per stream. Each serves four independent queries.
inline void attend_pack(int group, global const float *table, global const int *meta,
                        global const float *q, global half *keys, global half *values,
                        global float *scores, global char *a, global float *s) {
    meta += ROW * 4;
    int pos = meta[1];
    keys += KV_OFFSET + group * 64;
    values += KV_OFFSET + group * 64;
    table += pos * 64;
    q += ROW * 2456;
    global const float *k = q + 512, *v = q + 640;
    int kv = group * 4;
    for (int i = 0; i < 2; ++i) {
        float16 c = vload16(i, table), sn = vload16(i + 2, table);
        float16 u = vload16(kv + i, k), w = vload16(kv + i + 2, k);
        vstore_half16(u * c - w * sn, pos * 8 + i, keys);
        vstore_half16(u * sn + w * c, pos * 8 + i + 2, keys);
        vstore_half16(vload16(kv + i, v), pos * 8 + i, values);
        vstore_half16(vload16(kv + i + 2, v), pos * 8 + i + 2, values);
    }
    scores += (ROW * 2 + group) * CONTEXT;
    for (int h = group * 4; h < group * 4 + 4; ++h) {
        float16 query[4];
        int off = h * 4;
        for (int i = 0; i < 2; ++i) {
            float16 c = vload16(i, table), sn = vload16(i + 2, table);
            float16 u = vload16(off + i, q), w = vload16(off + i + 2, q);
            query[i] = u * c - w * sn;
            query[i + 2] = u * sn + w * c;
        }
        float peak = -INFINITY, total = 0;
        for (int t = 0; t <= pos; ++t) {
            float16 partial = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                partial += query[i] * vload_half16(t * 8 + i, keys);
            float8 p8 = partial.lo + partial.hi;
            float4 p4 = p8.lo + p8.hi;
            scores[t] = ((p4.x + p4.y) + (p4.z + p4.w)) / 8.f;
            peak = fmax(peak, scores[t]);
        }
        for (int t = 0; t <= pos; ++t) {
            scores[t] = exp(scores[t] - peak);
            total += scores[t];
        }
        float16 sum[4] = {0};
        for (int t = 0; t <= pos; ++t) {
            float prob = scores[t] / total;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sum[i] += prob * vload_half16(t * 8 + i, values);
        }
        pack(sum[0], sum[1], a + ROW * 768, s + ROW * 48, h * 2);
        pack(sum[2], sum[3], a + ROW * 768, s + ROW * 48, h * 2 + 1);
    }
}
#else
kernel void rotary(global const float *table, global const int *meta, global float *q,
                   global const float *k, global const float *v, global half *keys,
                   global half *values) {
    meta += ROW * 4;
    q += ROW * 512;
    k += ROW * 128;
    v += ROW * 128;
    keys += KV_OFFSET;
    values += KV_OFFSET;
    int i = get_global_id(0), j = i / 32 * 64 + i % 32, pos = meta[1];
    float c = table[pos * 64 + i % 32], s = table[pos * 64 + 32 + i % 32];
    float a = q[j], b = q[j + 32];
    q[j] = a * c - b * s;
    q[j + 32] = a * s + b * c;
    if (i < 64) {
        int p = pos * 128 + j;
        vstore_half(k[j] * c - k[j + 32] * s, p, keys);
        vstore_half(k[j] * s + k[j + 32] * c, p + 32, keys);
        vstore_half(v[j], p, values);
        vstore_half(v[j + 32], p + 32, values);
    }
}

// Each head shares its softmax across the 64 value channels.
kernel void attention(global const int *meta, global const float *q, global const half *keys,
                      global float *scores) {
    meta += ROW * 4;
    q += ROW * 512;
    keys += KV_OFFSET;
    int h = get_global_id(0), n = meta[1] + 1;
    int offset = h / 4 * 64;
    scores += (ROW * 8 + h) * CONTEXT;
    float peak = -INFINITY, total = 0;
    for (int t = 0; t < n; ++t) {
        float sum = 0;
        for (int i = 0; i < 64; ++i)
            sum += q[h * 64 + i] * vload_half(t * 128 + offset + i, keys);

        scores[t] = sum / 8.f;
        peak = fmax(peak, scores[t]);
    }
    for (int t = 0; t < n; ++t) {
        scores[t] = exp(scores[t] - peak);
        total += scores[t];
    }
    for (int t = 0; t < n; ++t)
        scores[t] /= total;
}

kernel void weighted_values(global const int *meta, global const half *values,
                            global const float *scores, global float *y) {
    meta += ROW * 4;
    values += KV_OFFSET;
    int i = get_global_id(0), h = i / 64;
    scores += (ROW * 8 + h) * CONTEXT;
    float sum = 0;
    for (int t = 0; t <= meta[1]; ++t)
        sum += scores[t] * vload_half(t * 128 + h / 4 * 64 + i % 64, values);
    y[ROW * 512 + i] = sum;
}

#endif
#if !VNNI
kernel void conv(global const int *meta, global const float *input, global float *history,
                 global const float *w, global const float *bias, global float *out) {
    meta += ROW * 4;
    input += ROW * 1688;
    out += ROW * 896;
    history += meta[2] * 896 * 4;
    int i = get_global_id(0);
    history += i * 4;
    for (int j = 0; j < 3; ++j)
        history[j] = meta[1] ? history[j + 1] : 0.f;
    history[3] = input[768 + i];
    float sum = 0;
    for (int j = 0; j < 4; ++j)
        sum += history[j] * w[i * 4 + j];
    out[i] = silu(sum + bias[i]);
}
#endif
#if VNNI
// One work item per stream. FP16 state storage, FP32 updates and readout.
// The first token ignores all prior state, including reused slots.
kernel void mixer(global const int *meta, global const float *input, global float *xbc,
                  global float *history, global const float *w, global const float *conv_bias,
                  global const float *table, global half *keys, global half *values,
                  global float *scores, global char *att_x, global float *att_s,
                  global half *restrict state, global const float *bias, global const float *a,
                  global const float *d, global char *packed_x, global float *scales) {
    for (int g = 0; g < 2; ++g)
        attend_pack(g, table, meta, input, keys, values, scores, att_x, att_s);
    meta += ROW * 4;
    input += ROW * 2456 + 768;
    xbc += ROW * 896;
    history += meta[2] * 896 * 4;
    // The three prior inputs stay in place until their ring entry expires.
    int pos = meta[1];
    for (int i = 0; i < 56; ++i) {
        float16 sum = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int age = 3 - j;
            if (pos >= age)
                sum += vload16(((pos - age) & 3) * 56 + i, history) * vload16(j * 56 + i, w);
        }
        float16 x = vload16(48 + i, input);
        vstore16(x, (pos & 3) * 56 + i, history);
        sum += x * vload16(168 + i, w);
        sum += vload16(i, conv_bias);
        vstore16(sum / (1.f + exp(-sum)), i, xbc);
    }
    state += meta[2] * 48 * 64 * 16;
    for (int h = 0; h < 24; ++h) {
        int i = h * 2;
        float t = input[1664 + h] + bias[h];
        float delta = fmax(t, 0.f) + log1p(exp(-fabs(t)));
        float decay = exp(delta * a[h]);
        float16 x = vload16(i, xbc), dx = x * delta, sum = 0;
        float16 z = vload16(i + 1, xbc), dz = z * delta, sum2 = 0;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float16 prev = meta[1] ? vload_half16(j * 2, state) : (float16)0;
            float16 prev2 = meta[1] ? vload_half16(j * 2 + 1, state) : (float16)0;
            float16 next = decay * prev + dx * xbc[768 + j];
            float16 next2 = decay * prev2 + dz * xbc[768 + j];
            vstore_half16(next, j * 2, state);
            vstore_half16(next2, j * 2 + 1, state);
            sum += next * xbc[832 + j];
            sum2 += next2 * xbc[832 + j];
        }
        float16 gate = vload16(i, input), gate2 = vload16(i + 1, input);
        pack((sum + x * d[h]) * (gate / (1.f + exp(-gate))),
             (sum2 + z * d[h]) * (gate2 / (1.f + exp(-gate2))), packed_x + ROW * 768,
             scales + ROW * 48, h);
        state += 2048;
    }
}
#else
kernel void mamba(global const int *meta, global const float *input, global const float *xbc,
                  global float *state, global const float *bias, global const float *a,
                  global const float *d, global float *y) {
    meta += ROW * 4;
    input += ROW * 1688;
    xbc += ROW * 896;
    y += ROW * 768;
    state += meta[2] * 768 * 64;
    int i = get_global_id(0), h = i / 32;
    float t = input[1664 + h] + bias[h];
    float delta = fmax(t, 0.f) + log1p(exp(-fabs(t)));
    float decay = exp(delta * a[h]), sum = 0;
    for (int j = 0; j < 64; ++j) {
        int k = j * 768 + i;
        state[k] = (meta[1] ? decay * state[k] : 0.f) + delta * xbc[i] * xbc[768 + j];
        sum += state[k] * xbc[832 + j];
    }
    y[i] = (sum + xbc[i] * d[h]) * silu(input[i]);
}

#endif
kernel void residual(global float *x, global const float *a, global const float *m) {
    x += ROW * 512;
    a += ROW * 512;
    m += ROW * 512;
    int i = get_global_id(0);
    x[i] += a[i] + m[i];
}
kernel void swiglu(global float *up, global const float *gate) {
    up += ROW * 768;
    gate += ROW * 768;
    int i = get_global_id(0);
    up[i] *= silu(gate[i]);
}
kernel void add_down(global float *x, global const float *down) {
    x += ROW * 512;
    down += ROW * 512;
    int i = get_global_id(0);
    x[i] += down[i];
}
kernel void greedy(global const float *logits, global int *result) {
    logits += ROW * 32768;
    result += ROW;
    int best = 0;
    for (int i = 1; i < 32768; ++i)
        if (logits[i] >= logits[best])
            best = i;
    result[0] = best;
}
