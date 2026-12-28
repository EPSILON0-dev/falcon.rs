// meta = [token, position, persistent slot, batch size] for each dense row.
// VNNI projections use dimension 0 for stream tiles. Other kernels use ROW.
#define ROW get_global_id(1)
#define HEAD_WORDS (KV_INT8 ? 33 : 64)
#define KV_STRIDE (2 * HEAD_WORDS)
#define KV_OFFSET (meta[2] * CONTEXT * KV_STRIDE)
#pragma OPENCL FP_CONTRACT OFF
float silu(float x) { return x / (1.f + exp(-x)); }

inline void do_embed(size_t row, int i, global const int *meta, global const char *q,
                     global const float *d, global float *x) {
    meta += row * 4;
    x += row * 512;
    int j = (meta[0] / 8) * 512 + i, lane = meta[0] % 8;
#if VNNI
    int block = meta[0] / 16 * 16 + i / 32;
    x[i] = ((int)(uchar)q[block * 512 + (i % 32) / 4 * 64 + meta[0] % 16 * 4 + i % 4] - 128) *
           d[block * 16 + meta[0] % 16];
#else
    x[i] = q[j * 8 + lane] * d[(j / 32) * 8 + lane];
#endif
}
kernel void embed(global const int *meta, global const char *q, global const float *d,
                  global float *x) {
    do_embed(ROW, get_global_id(0), meta, q, d, x);
}

#if VNNI
// Interleave four-byte activation words across eight streams. Each VNNI
// instruction reads one word, and all eight broadcasts share a cache line.
inline global char *activation_row(global char *a, size_t row) {
    return a + (row / 8) * (8 * 768) + (row % 8) * 4;
}
inline void pack(float16 u, float16 v, global char *a, global float *s, int b) {
    float16 m = max(fabs(u), fabs(v));
    float8 m8 = max(m.lo, m.hi);
    float4 m4 = max(m8.lo, m8.hi);
    float2 m2 = max(m4.lo, m4.hi);
    float scale = max(m2.x, m2.y) / 127.f;
    s[b*16] = scale;
    float denom = scale == 0.f ? 1.f : scale;
    char16 lo = convert_char16_sat(round(u / denom)), hi = convert_char16_sat(round(v / denom));
    global int *dst = (global int *)a + b * 64;
    int4 l = as_int4(lo), h = as_int4(hi);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j * 8] = l[j];
        dst[(j + 4) * 8] = h[j];
    }
    int4 sums = 0;
    int4 ones = 0x01010101;
    __asm__("vpdpbusd %2,%1,%0" : "+v"(sums): "v"(ones),"v"(l));
    __asm__("vpdpbusd %2,%1,%0" : "+v"(sums): "v"(ones),"v"(h));
    int4 p4=sums;

    // Preserve the signed integer correction as bits beside the 24 scales.
    s[b*16+8] = as_float(-128 * (p4.x + p4.y + p4.z + p4.w));
}

inline void do_norm_pack(size_t row, global float *x, global const float *w,
                         global const float *left, global const float *right, int mode,
                         global char *a, global float *s) {
    x += row * 512;
    left += row * 512;
    right += row * 512;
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
             vload16(2 * i + 1, x) * inv * vload16(2 * i + 1, w), activation_row(a, row),
             s + (row/8)*384 + (row%8), i);
}
kernel void norm_pack(global float *x, global const float *w, global const float *left,
                      global const float *right, int mode, global char *a, global float *s) {
    do_norm_pack(ROW, x, w, left, right, mode, a, s);
}

inline void do_gate_pack(size_t row, int b, global const float *up, global char *a,
                         global float *s) {
    global const float *gate = up + 768;
    int j = row * 96 + b * 2;
    float16 l = vload16(j, gate), h = vload16(j + 1, gate);
    pack(vload16(j, up) * (l / (1.f + exp(-l))), vload16(j + 1, up) * (h / (1.f + exp(-h))),
         activation_row(a, row), s + (row/8)*384 + (row%8), b);
}
kernel void gate_pack(global const float *up, global char *a, global float *s) {
    do_gate_pack(ROW, get_global_id(0), up, a, s);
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
#if VNNI
    a = activation_row(a, ROW);
#else
    a += ROW * 768;
#endif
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
inline void dot_acc(global const char *restrict q,global const float *restrict d,global const char *restrict a,
    global const float *restrict s,int blocks,size_t col, float16 *acc){
    size_t base=get_global_id(0)*8;
    for (size_t b = 0; b < blocks; ++b) {
        size_t k = col * blocks + b;
        int16 sums[8];
#pragma unroll
        for (int r = 0; r < 8; ++r)
            sums[r] = (int16)as_int(s[base * 48 + b * 16 + r + 8]);
#pragma unroll 8
        for (size_t j = 0; j < 8; ++j) {
            int16 weights = vload16(k * 8 + j, (global const int *)q);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                global const int *x = ((global const int *)a) + base * 192 + b * 64 + j * 8 + r;
                __asm__("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(sums[r]) : "v"(weights), "m"(*x));
            }
        }
        float16 scale = vload16(k, d);
#pragma unroll
        for (int r = 0; r < 8; ++r)
            acc[r] = fma(convert_float16(sums[r]) * scale, s[base * 48 + b * 16 + r], acc[r]);
    }
 }
inline void dot_tile(global const char *restrict q, global const float *restrict d,
                     global const char *restrict a, global const float *restrict s, int blocks,
                     global float *restrict y, global const int *meta, size_t col, size_t stride) {
    size_t base = get_global_id(0) * 8, count = meta[3] - base;
    float16 acc[8]={0};
    dot_acc(q,d,a,s,blocks,col,acc);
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
#if KV_INT8
// Each head occupies 33 half words: 64 signed bytes followed by a half scale.
// One work item owns the head, so publishing the scale needs no barrier.
inline void pack_head(global half *dst, const float *x) {
    float peak = 0;
    for (int i=0; i<64; ++i) peak = fmax(peak, fabs(x[i]));
    float scale = peak / 127.f;
    vstore_half(scale, 32, dst);
    float denom = scale == 0 ? 1.f : scale;
    for (int i=0; i<64; ++i)
        ((global char *)dst)[i] = convert_char_sat(round(x[i] / denom));
}
inline void cache_heads(global half *keys, global half *values, global const float *k,
                        global const float *v, global const float *table) {
    float rotated[64], value[64];
    for (int i=0; i<32; ++i) {
        float c=table[i], s=table[i+32];
        rotated[i]=k[i]*c-k[i+32]*s;
        rotated[i+32]=k[i]*s+k[i+32]*c;
    }
    for (int i=0; i<64; ++i) value[i]=v[i];
    pack_head(keys, rotated);
    pack_head(values, value);
}
inline float read_kv(global const half *src, int t, int channel) {
    src += t * KV_STRIDE + channel / 64 * HEAD_WORDS;
    return ((global const char *)src)[channel % 64] * vload_half(32, src);
}
#else
inline float read_kv(global const half *src, int t, int channel) {
    return vload_half(t * 128 + channel, src);
}
#endif

#if VNNI
// Full-width FP16 conversions avoid splitting 16 values into two halves.
inline float16 load16h(size_t i, global const half *p) {
    float16 x;
    ushort16 bits=vload16(i,(global const ushort *)p);
    __asm__("vcvtph2ps %1, %0" : "=v"(x) : "v"(bits));
    return x;
}
inline void store16h(float16 x,size_t i,global half *p) {
    ushort16 bits;
    __asm__("vcvtps2ph $0, %1, %0" : "=v"(bits) : "v"(x));
    vstore16(bits,i,(global ushort*)p);
}
inline void state_store(float16 x,size_t i,global half *p) {
    ushort16 bits;
    __asm__("vcvtps2ph $0, %1, %0" : "=v"(bits) : "v"(x));
    __builtin_nontemporal_store(bits,(global ushort16*)p+i);
}
inline float16 read_kv16(global const half *src, int t, int i) {
#if KV_INT8
    src += t * KV_STRIDE;
    return convert_float16(vload16(i, (global const char *)src)) * vload_half(32, src);
#else
    return load16h(t*8+i, src);
#endif
}
// Two KV heads per stream. Each serves four independent queries.
inline void do_attend_pack(size_t row, int group, global const float *table, global const int *meta,
                           global const float *q, global half *keys, global half *values,
                           global float *scores, global char *a, global float *s) {
    meta += row * 4;
    int pos = meta[1];
    keys += KV_OFFSET + group * HEAD_WORDS;
    values += KV_OFFSET + group * HEAD_WORDS;
    table += pos * 64;
    q += row * 2456;
    global const float *k = q + 512, *v = q + 640;
#if KV_INT8
    cache_heads(keys + pos * KV_STRIDE, values + pos * KV_STRIDE,
                k + group * 64, v + group * 64, table);
#else
    int kv = group * 4;
    for (int i = 0; i < 2; ++i) {
        float16 c = vload16(i, table), sn = vload16(i + 2, table);
        float16 u = vload16(kv + i, k), w = vload16(kv + i + 2, k);
        store16h(u * c - w * sn, pos * 8 + i, keys);
        store16h(u * sn + w * c, pos * 8 + i + 2, keys);
        store16h(vload16(kv + i, v), pos * 8 + i, values);
        store16h(vload16(kv + i + 2, v), pos * 8 + i + 2, values);
    }
#endif
    scores += row * 4 * CONTEXT;
    float16 query[4][4];
    #pragma unroll
    for(int h=0;h<4;++h){
        int off=(group*4+h)*4;
        for(int i=0;i<2;++i){
            float16 c=vload16(i,table),sn=vload16(i+2,table);
            float16 u=vload16(off+i,q),w=vload16(off+i+2,q);
            query[h][i]=u*c-w*sn;
            query[h][i+2]=u*sn+w*c;
        }
    }
    float4 peak=-INFINITY,total=0;
    for(int t=0;t<=pos;++t){
        float16 partial[4]={0};
        #pragma unroll
        for(int i=0;i<4;++i){
            float16 key=read_kv16(keys,t,i);
            #pragma unroll
            for(int h=0;h<4;++h) partial[h]+=query[h][i]*key;
        }
        float4 dot;
        #pragma unroll
        for(int h=0;h<4;++h){
            float8 p8=partial[h].lo+partial[h].hi;
            float4 p4=p8.lo+p8.hi;
            dot[h]=((p4.x+p4.y)+(p4.z+p4.w))/8.f;
        }
        peak=fmax(peak,dot);
        vstore4(dot,t,scores);
    }
    int t=0;
    for(;t+3<=pos;t+=4){
        float16 prob=exp(vload16(t/4,scores)-(float16)(peak,peak,peak,peak));
        vstore16(prob,t/4,scores);
        total+=prob.s0123; total+=prob.s4567; total+=prob.s89ab; total+=prob.scdef;
    }
    for(;t<=pos;++t){
        float4 prob=exp(vload4(t,scores)-peak);
        total+=prob;
        vstore4(prob,t,scores);
    }
    float16 sum[4][4]={0};
    for(int t=0;t<=pos;++t){
        float4 prob=vload4(t,scores)/total;
        #pragma unroll
        for(int i=0;i<4;++i){
            float16 v=read_kv16(values,t,i);
            #pragma unroll
            for(int h=0;h<4;++h) sum[h][i]+=prob[h]*v;
        }
    }
    #pragma unroll
    for(int h=0;h<4;++h){
        int b=group*8+h*2;
        pack(sum[h][0],sum[h][1],activation_row(a,row),s+(row/8)*384+(row%8),b);
        pack(sum[h][2],sum[h][3],activation_row(a,row),s+(row/8)*384+(row%8),b+1);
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
#if KV_INT8
    if (i < 2) {
        int p = pos * KV_STRIDE + i * HEAD_WORDS;
        cache_heads(keys+p, values+p, k+i*64, v+i*64, table+pos*64);
    }
#else
    if (i < 64) {
        int p = pos * 128 + j;
        vstore_half(k[j] * c - k[j + 32] * s, p, keys);
        vstore_half(k[j] * s + k[j + 32] * c, p + 32, keys);
        vstore_half(v[j], p, values);
        vstore_half(v[j + 32], p + 32, values);
    }
#endif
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
            sum += q[h * 64 + i] * read_kv(keys,t,offset+i);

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
        sum += scores[t] * read_kv(values,t,h / 4 * 64 + i % 64);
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
inline void do_mixer(size_t row, global const int *meta, global const float *input,
                     global float *xbc, global float *history, global const float *w,
                     global const float *conv_bias, global const float *table, global half *keys,
                     global half *values, global float *scores, global char *att_x,
                     global float *att_s, global half *restrict state, global const float *bias,
                     global const float *a, global const float *d, global char *packed_x,
                     global float *scales) {
    for (int g = 0; g < 2; ++g)
        do_attend_pack(row, g, table, meta, input, keys, values, scores, att_x, att_s);
    meta += row * 4;
    input += row * 2456 + 768;
    xbc += row * 896;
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
    for (int group=0;group<3;++group) {
        float8 t=vload8(group,input+1664)+vload8(group,bias);
        float8 deltas=fmax(t,0.f)+log1p(exp(-fabs(t)));
        float8 decays=exp(deltas*vload8(group,a));
        for (int lane=0;lane<8;++lane) {
        int h=group*8+lane;
        int i = h * 2;
        float delta=deltas[lane];
        float decay=decays[lane];
        float16 x = vload16(i, xbc), dx = x * delta, sum = 0;
        float16 z = vload16(i + 1, xbc), dz = z * delta, sum2 = 0;
#pragma unroll 4
        for (int j = 0; j < 64; ++j) {
            float16 prev = meta[1] ? load16h(j * 2, state) : (float16)0;
            float16 prev2 = meta[1] ? load16h(j * 2 + 1, state) : (float16)0;
            float16 next = decay * prev + dx * xbc[768 + j];
            float16 next2 = decay * prev2 + dz * xbc[768 + j];
            state_store(next, j * 2, state);
            state_store(next2, j * 2 + 1, state);
            sum += next * xbc[832 + j];
            sum2 += next2 * xbc[832 + j];
        }
        float16 gate = vload16(i, input), gate2 = vload16(i + 1, input);
        pack((sum + x * d[h]) * (gate / (1.f + exp(-gate))),
             (sum2 + z * d[h]) * (gate2 / (1.f + exp(-gate2))), activation_row(packed_x, row),
             scales + (row/8)*384 + (row%8), h);
        state += 2048;
        }
    }
}
kernel void mixer(global const int *meta, global const float *input, global float *xbc,
                  global float *history, global const float *w, global const float *conv_bias,
                  global const float *table, global half *keys, global half *values,
                  global float *scores, global char *att_x, global float *att_s,
                  global half *restrict state, global const float *bias, global const float *a,
                  global const float *d, global char *packed_x, global float *scales) {
    do_mixer(ROW, meta, input, xbc, history, w, conv_bias, table, keys, values, scores, att_x,
             att_s, state, bias, a, d, packed_x, scales);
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
inline void do_greedy(size_t row, global const float *logits, global int *result) {
    logits += row * 32768;
    result += row;
    int best = 0;
#if VNNI
    float16 high = vload16(0,logits);
    int16 indices = (int16)(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    int16 winners = indices;
    for(int j=1;j<2048;++j){
        float16 v=vload16(j,logits);
        indices+=16;
        winners=select(winners,indices,v>=high);
        high=max(high,v);
    }
    for(int i=0;i<16;++i)
        if(high[i]>logits[best] || (high[i]==logits[best] && winners[i]>best)) best=winners[i];
#else
    for (int i = 1; i < 32768; ++i)
        if (logits[i] >= logits[best])
            best = i;
#endif
    result[0] = best;
}
kernel void greedy(global const float *logits, global int *result) {
    do_greedy(ROW, logits, result);
}
