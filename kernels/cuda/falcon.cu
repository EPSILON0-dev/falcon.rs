// Compile with CONTEXT and KV_INT8 defined to match the host allocations.
#ifndef CONTEXT
#define CONTEXT 2048
#endif
#ifndef KV_INT8
#define KV_INT8 0
#endif
#define DEVICE static __attribute__((device)) inline
#define KERNEL extern "C" __attribute__((global))
typedef __SIZE_TYPE__ size_t;
typedef unsigned short half;
DEVICE unsigned reg_tid_x() { unsigned x; asm("mov.u32 %0, %%tid.x;" : "=r"(x)); return x; }
DEVICE unsigned reg_tid_y() { unsigned x; asm("mov.u32 %0, %%tid.y;" : "=r"(x)); return x; }
DEVICE unsigned reg_cta_x() { unsigned x; asm("mov.u32 %0, %%ctaid.x;" : "=r"(x)); return x; }
DEVICE unsigned reg_cta_y() { unsigned x; asm("mov.u32 %0, %%ctaid.y;" : "=r"(x)); return x; }
DEVICE unsigned reg_ntid_x() { unsigned x; asm("mov.u32 %0, %%ntid.x;" : "=r"(x)); return x; }
DEVICE unsigned reg_ntid_y() { unsigned x; asm("mov.u32 %0, %%ntid.y;" : "=r"(x)); return x; }
DEVICE unsigned reg_ncta_x() { unsigned x; asm("mov.u32 %0, %%nctaid.x;" : "=r"(x)); return x; }
DEVICE unsigned reg_ncta_y() { unsigned x; asm("mov.u32 %0, %%nctaid.y;" : "=r"(x)); return x; }
DEVICE size_t get_global_id(int d) { return d ? reg_cta_y()*reg_ntid_y()+reg_tid_y() : reg_cta_x()*reg_ntid_x()+reg_tid_x(); }
DEVICE size_t get_global_size(int d) { return d ? reg_ncta_y()*reg_ntid_y() : reg_ncta_x()*reg_ntid_x(); }
DEVICE float fabs(float a) { float x; asm("abs.f32 %0, %1;" : "=f"(x) : "f"(a)); return x; }
DEVICE float fmax(float a,float b) { float x; asm("max.f32 %0, %1, %2;" : "=f"(x) : "f"(a),"f"(b)); return x; }
DEVICE float sqrt(float a) { float x; asm("sqrt.rn.f32 %0, %1;" : "=f"(x) : "f"(a)); return x; }
DEVICE float exp(float a) { float x; asm("ex2.approx.f32 %0, %1;" : "=f"(x) : "f"(a*1.4426950408889634f)); return x; }
DEVICE float log1p(float a) { if (fabs(a) < 0.001f) return a - a*a*0.5f + a*a*a/3.f; float x; asm("lg2.approx.f32 %0, %1;" : "=f"(x) : "f"(1.f+a)); return x*0.6931471805599453f; }
DEVICE float round(float a) { float x; float v = fabs(a); asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(x) : "f"(v)); x += (v - x >= 0.5f); return a < 0.f ? -x : x; }
DEVICE char convert_char_sat(float a) { return (char)(int)(a < -128.f ? -128.f : a > 127.f ? 127.f : a); }
DEVICE float vload_half(size_t i, const half* p) { float x; unsigned short v=p[i]; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(v)); return x; }
DEVICE void vstore_half(float x,size_t i,half* p) { unsigned short v; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); p[i]=v; }

// meta = [token, position, persistent slot, batch size] for each dense row.
#define ROW get_global_id(1)
#define HEAD_WORDS (KV_INT8 ? 33 : 64)
#define KV_STRIDE (2 * HEAD_WORDS)
#define KV_OFFSET (meta[2] * CONTEXT * KV_STRIDE)

DEVICE float silu(float x) { return x / (1.f + exp(-x)); }

DEVICE void do_embed(size_t row, int i, const int *meta, const char *q,
                     const float *d, float *x) {
    meta += row * 4;
    x += row * 512;
    int token = meta[0];
#if TENSOR
    int offset = ((i/32)*32768+token/8*8)*32 + i%32/16*128 + token%8*16 + i%16;
#else
    int offset = ((i/4)*32768 + token)*4 + i%4;
#endif
    x[i] = q[offset] * d[(i/32)*32768 + token];
}
KERNEL void embed(const int *meta, const char *q, const float *d,
                  float *x) {
    do_embed(ROW, get_global_id(0), meta, q, d, x);
}

// Each aligned warp owns one complete Q8 block.
DEVICE void pack_q8(float v, int i, char *out, float *scales) {
    float peak=fabs(v);
    for (int mask=16; mask; mask/=2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(peak),"r"(mask));
        peak=fmax(peak,other);
    }
    float scale=peak/127.f;
    if (!(i%32)) scales[ROW*24+i/32]=scale;
    out[ROW*768+i]=scale==0 ? 0 : convert_char_sat(round(v/scale));
}

// One CTA per sequence. Apply pending residuals before normalization.
KERNEL void norm_pack(float *x, const float *w, const float *left, const float *right,
                      int mode, char *out, float *scales) {
    x += ROW*512;
    int lane=reg_tid_x();
    if (mode) {
        for (int i=lane;i<512;i+=128) {
            int k=ROW*512+i;
            x[i]+=mode==2 ? left[k]+right[k] : left[k];
        }
    }
    asm volatile("bar.sync 0;" ::: "memory");
    __attribute__((shared)) static float inv;
    if (lane<32) {
    float sum = 0;
#if HALF_STATE
    // Fast mode uses a warp reduction, changing the FP32 addition order.
    for (int j=reg_tid_x(); j<512; j+=32) sum += x[j]*x[j];
    for (int mask=16; mask; mask/=2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(sum),"r"(mask));
        sum += other;
    }
#else
    for (int j = 0; j < 512; ++j)
        sum += x[j] * x[j];
#endif
        if (!lane) inv=1.f/sqrt(sum/512.f+1e-5f);
    }
    asm volatile("bar.sync 0;" ::: "memory");
    for (int i=lane;i<512;i+=128) pack_q8(x[i]*inv*w[i],i,out,scales);
}

// Each warp reads contiguous packed Q8 words across output channels.
// Reuse each weight word across four streams, padding only the last tile.
KERNEL void gemm(const int *q, const float *d, const int *a, const float *s,
                 int blocks, float *y, const int *meta, int stride) {
    int col = get_global_id(0);
    if (col >= stride) return;
    int base = ROW * 4, count = meta[3] - base;
    float acc[4] = {};
    for (int b=0; b<blocks; ++b) {
        int sum[4] = {};
#pragma unroll
        for (int j=0; j<8; ++j) {
            int w = q[(8*b+j)*stride+col];
#pragma unroll
            for (int r=0; r<4; ++r) {
                int v = a[(base+r)*192+b*8+j];
                asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(sum[r]) : "r"(w), "r"(v));
            }
        }
#pragma unroll
        for (int r=0; r<4; ++r)
            acc[r] += sum[r]*d[b*stride+col]*s[(base+r)*24+b];
    }
#pragma unroll
    for (int r=0; r<4; ++r)
        if (r<count) y[(base+r)*stride+col]=acc[r];
}

#if TENSOR
#if ASYNC_LOAD
DEVICE void stage(int *dst,const int *src,int lane) {
    if (lane<16) {
        unsigned long long addr;
        asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(dst+lane*4));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)addr),"l"(src+lane*4):"memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif
// A warp multiplies 16 streams by 8 output channels, applying both
// FP32 scales after each 32-element integer dot product.
KERNEL void tensor(const int *q, const float *d, const int *a, const float *s,
                   int blocks, float *y, const int *meta, int stride) {
    int lane = reg_tid_x()%32, g=lane/4, t=lane%4;
    int col = get_global_id(0)/32*8;
    if (col>=stride) return;
    int row = ROW*16;
    float acc[4]={};
#if ASYNC_LOAD
    __attribute__((shared,aligned(16))) static int tiles[4][2][64];
    int (*buf)[64]=tiles[reg_tid_x()/32];
    stage(buf[0],q+col*8,lane);
#endif
    #pragma unroll 4
    for (int b=0;b<blocks;++b) {
        const int *x=a+(row+g)*192+b*8+t;
#if ASYNC_LOAD
        if (b+1<blocks) stage(buf[(b+1)%2],q+((b+1)*stride+col)*8,lane);
        if (b+1<blocks) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        const int *w=buf[b%2]+lane;
#else
        const int *w=q+(b*stride+col)*8+lane;
#endif
        int z[4];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
            : "=r"(z[0]),"=r"(z[1]),"=r"(z[2]),"=r"(z[3])
            : "r"(x[0]),"r"(x[8*192]),"r"(x[4]),"r"(x[8*192+4]),
              "r"(w[0]),"r"(w[32]));
#pragma unroll
        for (int i=0;i<4;i++)
            acc[i]+=z[i]*d[b*stride+col+2*t+i%2]*s[(row+g+i/2*8)*24+b];
    }
#pragma unroll
    for (int i=0;i<4;i++) {
        int r=row+g+i/2*8;
        if (r<meta[3]) y[r*stride+col+2*t+i%2]=acc[i];
    }
}

#endif
#if KV_INT8
// Each head occupies 33 half words: 64 signed bytes followed by a half scale.
// One work item owns the head, so publishing the scale needs no barrier.
DEVICE void pack_head(half *dst, const float *x) {
    float peak = 0;
    for (int i=0; i<64; ++i) peak = fmax(peak, fabs(x[i]));
    float scale = peak / 127.f;
    vstore_half(scale, 32, dst);
    float denom = scale == 0 ? 1.f : scale;
    for (int i=0; i<64; ++i)
        ((char *)dst)[i] = convert_char_sat(round(x[i] / denom));
}
DEVICE void cache_heads(half *keys, half *values, const float *k,
                        const float *v, const float *table) {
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
DEVICE float read_kv(const half *src, int t, int channel) {
    src += t * KV_STRIDE + channel / 64 * HEAD_WORDS;
    return ((const char *)src)[channel % 64] * vload_half(32, src);
}
#else
DEVICE float read_kv(const half *src, int t, int channel) {
    return vload_half(t * 128 + channel, src);
}
#endif

KERNEL void rotary(const float *table, const int *meta, float *q,
                   const float *k, const float *v, half *keys,
                   half *values) {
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
        vstore_half(k[j] * c - k[j + 32] * s, j*CONTEXT+pos, keys);
        vstore_half(k[j] * s + k[j + 32] * c, (j+32)*CONTEXT+pos, keys);
        vstore_half(v[j], p, values);
        vstore_half(v[j + 32], p + 32, values);
    }
#endif
}

// Each head shares its softmax across the 64 value channels.
KERNEL void attention(const int *meta, const float *q, const half *keys,
                      const half *values, float *scratch, char *out, float *scales) {
    // One warp owns a head through scoring, softmax and Q8 packing.
    __attribute__((shared)) static float local_scores[4][256];
    __attribute__((shared)) static float denominator[4];
    meta += ROW * 4;
    q += ROW * 512;
    keys += KV_OFFSET;
    int warp=reg_tid_x()/32;
    int h = reg_cta_x()*4+warp, n = meta[1] + 1;
    int lane = reg_tid_x()%32;
    int offset = h / 4 * 64;
    float *scores = n<=256 ? local_scores[warp] : scratch+(ROW*8+h)*CONTEXT;
    float peak = -__builtin_inff(), total = 0;
    for (int t = lane; t < n; t+=32) {
        float sum = 0;
        for (int i = 0; i < 64; ++i)
#if KV_INT8
            sum += q[h * 64 + i] * read_kv(keys,t,offset+i);
#else
            sum += q[h * 64 + i] * vload_half((offset+i)*CONTEXT+t,keys);
#endif

        scores[t] = sum / 8.f;
        peak=fmax(peak,scores[t]);
    }
    for (int mask=16; mask; mask/=2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(peak),"r"(mask));
        peak=fmax(peak,other);
    }
    for (int t=lane;t<n;t+=32) scores[t]=exp(scores[t]-peak);
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    // Match the staged softmax's FP32 accumulation order.
    if (!lane) {
        for (int t=0;t<n;t++) total+=scores[t];
        denominator[warp]=total;
    }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    for (int t=lane;t<n;t+=32) scores[t]/=denominator[warp];
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    values+=KV_OFFSET;
    float lo=0, hi=0;
    for (int t=0;t<n;t++) {
        lo+=scores[t]*read_kv(values,t,offset+lane);
        hi+=scores[t]*read_kv(values,t,offset+lane+32);
    }
    pack_q8(lo,h*64+lane,out,scales);
    pack_q8(hi,h*64+lane+32,out,scales);
}

KERNEL void conv(const int *meta, const float *input, float *history,
                 const float *w, const float *bias, float *out) {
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
#if I8_STATE
typedef signed char State;
#elif HALF_STATE
typedef half State;
#else
typedef float State;
#endif
KERNEL void mamba(const int *meta, const float *input, const float *xbc,
                  State *state, const float *bias, const float *a,
                  const float *d, char *out, float *scales) {
    meta += ROW * 4;
    input += ROW * 1688;
    xbc += ROW * 896;


    int i = get_global_id(0), h = i / 32;
    float t = input[1664 + h] + bias[h];
    float delta = fmax(t, 0.f) + log1p(exp(-fabs(t)));
    float decay = exp(delta * a[h]), sum = 0;
#if I8_STATE
    // A channel owns 64 recurrent values plus one FP32 scale.
    state += meta[2]*768*68;
    float *scale=(float *)(state+768*64)+i;
    float factor=meta[1] ? decay * *scale : 0.f;
    float updated[64], peak=0.f;
#pragma unroll
    for (int j=0;j<64;j++) {
        float v=factor*state[j*768+i]+delta*xbc[i]*xbc[768+j];
        updated[j]=v;
        peak=fmax(peak,fabs(v));
        sum+=v*xbc[832+j];
    }
    *scale=peak/127.f;
    float inv=peak==0.f ? 0.f : 127.f/peak;
#pragma unroll
    for (int j=0;j<64;j++) {
        int val;
        asm("cvt.rni.s32.f32 %0, %1;" : "=r"(val) : "f"(updated[j]*inv));
        state[j*768+i]=val;
    }
#else
    state += meta[2]*768*64;
    for (int j = 0; j < 64; ++j) {
        int k = j * 768 + i;
#if HALF_STATE
        float next = (meta[1] ? decay * vload_half(k,state) : 0.f) + delta * xbc[i] * xbc[768+j];
        vstore_half(next,k,state);
        sum += next * xbc[832+j];
#else
        state[k] = (meta[1] ? decay * state[k] : 0.f) + delta * xbc[i] * xbc[768 + j];
        sum += state[k] * xbc[832 + j];
#endif
    }
#endif
    pack_q8((sum + xbc[i] * d[h]) * silu(input[i]),i,out,scales);
}

KERNEL void swiglu(const float *up, const float *gate, char *out, float *scales) {
    int i=get_global_id(0), k=ROW*768+i;
    pack_q8(up[k]*silu(gate[k]),i,out,scales);
}
// Four warps per stream. Equal logits select the last index.
KERNEL void greedy(const float *logits, int *result) {
    logits += ROW*32768;
    int lane = reg_tid_x(), best = lane;
    float high = logits[lane];
    for (int i=lane+128; i<32768; i+=128) {
        float v = logits[i];
        if (v>=high) { high=v; best=i; }
    }
    for (int delta=16; delta; delta/=2) {
        float v;
        int idx;
        asm("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(v) : "f"(high),"r"(delta));
        asm("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(idx) : "r"(best),"r"(delta));
        if (v>high || (v==high && idx>best)) { high=v; best=idx; }
    }
    __attribute__((shared)) static int winners[4];
    if (!(lane%32)) winners[lane/32]=best;
    asm volatile("bar.sync 0;" ::: "memory");
    if (!lane) {
        for (int w=1; w<4; ++w) {
            int idx=winners[w];
            float v=logits[idx];
            if (v>high || (v==high && idx>best)) { high=v; best=idx; }
        }
        result[ROW]=best;
    }
}
