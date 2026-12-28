#if VNNI
// An independent work item owns up to eight sequences for the entire step.
// The projection tiles never consume another item's scratch or recurrent state.
inline void project_tile(global const char *q, global const float *d, global const char *a,
                         global const float *s, int blocks, global float *y, global const int *meta,
                         size_t layer, size_t width) {
    size_t tiles = (width + 15) / 16;
    size_t offset = layer * tiles * blocks;
    for (size_t col = 0; col < tiles; ++col)
        dot_tile(q + offset * 512, d + offset * 16, a, s, blocks, y, meta, col, width);
}
kernel void token_step(global const int *meta, global int *result, int capacity,int start, int span,
                       global const char *emb, global const float *emb_d, global const float *rope,
                       global float *x, global float *input, global float *conv,
                       global float *scores, global float *att, global float *m, global float *up,
                       global float *down, global float *logits, global char *a, global float *s,
                       global char *ax, global float *as, global half *keys, global half *values,
                       global half *state, global float *history, global const char *in_w,
                       global const float *in_d, global const char *att_w,
                       global const float *att_d, global const char *m_w, global const float *m_d,
                       global const char *up_w, global const float *up_d, global const char *down_w,
                       global const float *down_d, global const float *norm,
                       global const float *ffn, global const float *out_norm,
                       global const float *cw, global const float *cb, global const float *dt,
                       global const float *decay, global const float *skip) {
    size_t base = get_global_id(0) * 8, end = min(base + 8, (size_t)meta[3]);
    if(start==0) for (size_t r = base; r < end; ++r)
        for (int i = 0; i < 512; ++i)
            do_embed(r, i, meta, emb, emb_d, x);
    for (size_t layer = start; layer < start+span; ++layer) {
        size_t slot = layer * capacity;
        for (size_t r = base; r < end; ++r)
            do_norm_pack(r, x, norm + layer * 512, down, down, layer != 0, a, s);
        project_tile(in_w, in_d, a, s, 16, input, meta, layer, 2456);
        for (size_t r = base; r < end; ++r)
            do_mixer(r, meta, input, conv, history + slot * 3584, cw + layer * 3584,
                     cb + layer * 896, rope, keys + slot * CONTEXT * KV_STRIDE,
                     values + slot * CONTEXT * KV_STRIDE, scores, ax, as, state + slot * 49152,
                     dt + layer * 24, decay + layer * 24, skip + layer * 24, a, s);
        project_tile(att_w, att_d, ax, as, 16, att, meta, layer, 512);
        project_tile(m_w, m_d, a, s, 24, m, meta, layer, 512);
        for (size_t r = base; r < end; ++r)
            do_norm_pack(r, x, ffn + layer * 512, att, m, 2, a, s);
        project_tile(up_w, up_d, a, s, 16, up, meta, layer, 1536);
        for (size_t r = base; r < end; ++r)
            for (int b = 0; b < 24; ++b)
                do_gate_pack(r, b, up, a, s);
        project_tile(down_w, down_d, a, s, 24, down, meta, layer, 512);
    }
    __asm__ volatile ("sfence":::"memory");
    if (start+span==24 && meta[4 * meta[3]]) {
        for (size_t r = base; r < end; ++r)
            do_norm_pack(r, x, out_norm, down, down, 1, a, s);
        float16 hi[8];
        int16 best[8];
        for(int i=0;i<8;++i){hi[i]=-INFINITY;best[i]=0;}
        for(size_t col=0;col<2048;++col){
            float16 acc[8]={0};
            dot_acc(emb,emb_d,a,s,16,col,acc);
            #pragma unroll
            for(int i=0;i<8;++i){
                best[i]=select(best[i],(int16)(col*16),acc[i]>=hi[i]);
                hi[i]=max(acc[i],hi[i]);
            }
        }
        for(int i=0;i<end-base;++i){
            int id=0;float top=-INFINITY;
            for(int j=0;j<16;++j){
                int candidate=best[i][j]+j;
                if(hi[i][j]>top || (hi[i][j]==top && candidate>id)){
                    top=hi[i][j];id=candidate;
                }
            }
            result[base+i]=id;
        }
    }
}
#endif
