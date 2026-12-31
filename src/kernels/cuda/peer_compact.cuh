namespace basalt::kernels { namespace {
__device__ __forceinline__ void packed_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;

    // Single-producer lane per coordinate. Every code is nonnegative.
    unsigned lane=unsigned(iqs), mask=__ballot_sync(0xffffffffu,q!=0);
    unsigned h=__popc(mask&0xff00ff00u), l=__popc(mask&0x00ff00ffu);
    if((h<=4u)&&(l<=4u)){
        const unsigned upper=(lane>>3)&1u;
        const unsigned part=upper?0xff00ff00u:0x00ff00ffu;
        const unsigned active=upper?h:l;
        const unsigned less=(1u<<lane)-1u;
        unsigned rank=__popc((q?mask:~mask)&less&part)+(q?0:active);
        if(rank<8){
           const unsigned off=upper*16+2*rank;
           y[ib].qs[off]=q;
           y[ib].qs[off+1]=static_cast<int8_t>(0x80u|lane);
        }
    }else{
        y[ib].qs[iqs]=q;
    }

    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}



template<bool MASK>
__global__ void __launch_bounds__(256, 4)
compact_producer(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq,
                                uint32_t* __restrict__ act_mask) {
    constexpr int kEnt = 4;
    __shared__ float tile[kEnt * 32];
    __shared__ alignas(16) uint8_t stage[32 * 408];
    __shared__ alignas(16) uint8_t sx[kEnt * 864];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, l = lane & 15, pair = (lane >> 4) * 2;
    pdl_wait();
    const int ngrp = *n_groups;
    if (ngrp <= (int) gridDim.y) pdl_launch_dependents();
    bool ran = false;
    for (int g = blockIdx.y; g < ngrp; g += gridDim.y) {
        const auto* data = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.up_off + (size_t) blockIdx.x * 13056;
        const int start = grp_start[g], end = grp_start[g + 1];
        if (start >= end) continue;
        const int tok = warp < kEnt && start + warp < end ? ent_tok[start + warp] : 0;
        if (ran) __syncthreads();
        ran = true;
        const uint8_t* weights = stage + warp * 1632 + pair * 408;
#pragma unroll
        for (int i = threadIdx.x; i < 816; i += 256) mxfp4_cp_async_ca_16(stage + i * 16, data + i * 16);
        for (int e = start; e < end; e += kEnt) {
            const int n = min(kEnt, end - e);
            if (e != start) __syncthreads();
            if (warp < n) {
                const uint8_t* x = reinterpret_cast<const uint8_t*>(xq + (size_t) (e == start ? tok : ent_tok[e + warp]) * 24);
                mxfp4_cp_async_ca_16(sx + warp * 864 + lane * 16, x + lane * 16);
                if (lane < 22) mxfp4_cp_async_ca_16(sx + warp * 864 + (lane + 32) * 16, x + (lane + 32) * 16);
            }
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            auto apply = [&]<int N>() {
                float acc[N][2] = {};
#pragma unroll
                for (int pass = 0; pass < 3; pass++) {
                    // Accumulate blocks 0..7 + 16..23 first, then __fadd_rn blocks 8..15 to match the original XOR-16 step.
                    const int p = pass == 0 ? 0 : 3 - pass;
                    Mxfp4Q8Half x[N];
#pragma unroll
                    for (int c = 0; c < N; c++)
                        x[c] = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + 24 * c + (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const auto w = mxfp4_load_smem<true, true>(weights + r * 408, (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                        for (int c = 0; c < N; c++) {
                            const float product = mxfp4_apply_q8_half(w, x[c]);
                            if (pass == 2) acc[c][r] = __fadd_rn(acc[c][r], product);
                            else acc[c][r] += product;
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < N; c++) {
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        float v = acc[c][r];
#pragma unroll
                        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                        if (l == r) tile[32 * c + warp * 4 + pair + r] = v;
                    }
                }
            };
            auto apply_wide = [&](int n_ent) {
                float acc[kEnt][2] = {};
#pragma unroll 1
                for (int pass = 0; pass < 3; pass++) {
                    const int p = pass == 0 ? 0 : 3 - pass;
                    const int kbx = (l >> 1) + 8 * p;
                    const int iqs = (l & 1) << 1;
                    const auto w0 = mxfp4_load_smem<true, true>(weights, kbx, iqs);
                    const auto w1 = mxfp4_load_smem<true, true>(weights + 408, kbx, iqs);
#pragma unroll
                    for (int c = 0; c < kEnt; c++) {
                        if (c < 3 || n_ent == 4) {
                            const Mxfp4Q8Half xc = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + 24 * c + kbx, iqs);
                            const float p0 = mxfp4_apply_q8_half(w0, xc);
                            const float p1 = mxfp4_apply_q8_half(w1, xc);
                            if (pass == 2) {
                                acc[c][0] = __fadd_rn(acc[c][0], p0);
                                acc[c][1] = __fadd_rn(acc[c][1], p1);
                            } else {
                                acc[c][0] += p0;
                                acc[c][1] += p1;
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < kEnt; c++) {
                    if (c < 3 || n_ent == 4) {
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            float v = acc[c][r];
#pragma unroll
                            for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                            if (l == r) tile[32 * c + warp * 4 + pair + r] = v;
                        }
                    }
                }
            };
            if (n == 1) apply.template operator()<1>();
            else if (n == 2) apply.template operator()<2>();
            else apply_wide(n);
            __syncthreads();
            if (warp < n) {
                const float u = tile[32 * warp + lane];
                const float r = u <= 0.0f ? 0.0f : fmaxf(L.relu2_cap * tanhf(u / L.relu2_cap), 0.0f);
                const long long i = (long long) (e + warp) * L.n_ff + 32 * (long long) blockIdx.x + lane;
                if constexpr (MASK) {
                    const int8_t q = q8_1_store_code(__fmul_rn(r, r), hq, i);
                    const uint32_t b = __ballot_sync(0xffffffffu, q != 0);
                    if (lane == 0) act_mask[i >> 5] = b;
                } else {
                    if(end-start==1)packed_store(__fmul_rn(r, r), hq, i);
                    else q8_1_store(__fmul_rn(r, r), hq, i);
                }
            }
        }
    }
}


template<int N, int B, int Unroll, bool Compact=false>
__device__ __forceinline__ void early_dot(const uint8_t* plane, const block_q8_1* x,
                                          const int* dst, float* out, float* partial, float* column=nullptr) {
    const int t=threadIdx.x, j=t>>4, r=t&15, start=j>>1, iq=2*(j&1);
    const int tile=blockIdx.x/B, band=blockIdx.x%B;
    const auto* powers=plane+tile*128*64*B+band*64+r;
    const auto* first=reinterpret_cast<const unsigned short*>(plane+98304)+tile*128*32*B*16+band*16+r;
    float sum[N][4]={};
    if constexpr(N==1) {
        constexpr int Look=4;
        // Issue the first four possible coordinates for several blocks before using a result.
#pragma unroll 1
        for(int base=0;base<8;base+=Look){
            unsigned raw[Look][4],code[Look];
            bool dense[Look];
#pragma unroll
            for(int step=0;step<Look;step++) {
                const int b=16*(base+step)+start;
                const auto* words=reinterpret_cast<const unsigned*>(x[b].qs);
                const unsigned a=words[(j&1)*4], c=words[(j&1)*4+1];
                const bool normal=(a&0x8000u)==0;
                dense[step]=normal;
                // The original first 4-byte word for this half starts at 0 or 8.
                const unsigned natural=0x03020100u+unsigned(j&1)*0x08080808u;
                const unsigned select=normal?natural:__byte_perm(a,c,0x7531);
                const unsigned q=normal?words[iq]:__byte_perm(a,c,0x6420);
                code[step]=q;
                const auto* p=first+b*32*16*B;
#pragma unroll
                for(int l=0;l<4;l++){
                    const unsigned short* ptr=p+((select>>(8*l))&31u)*16*B;
                    const unsigned live=(q>>(8*l))&255u;
                    unsigned val=0;
                    asm volatile("{ .reg .pred read; setp.ne.b32 read, %1, 0; @read ld.global.cg.u16 %0, [%2]; }" : "+r"(val) : "r"(live), "l"(ptr));
                    raw[step][l]=val;
                }
            }
#pragma unroll
            for(int step=0;step<Look;step++){
                const int b=16*(base+step)+start;
                int accum[1][4]={};
                // Extra groups are required only on the ordinary Q8 path.
                if(dense[step]) {
#pragma unroll
        for(int g=1;g<4;g++){
            const int z=iq+(g&1)+(g&2)*2;
            int a[N], mask=0;
#pragma unroll
            for(int n=0;n<N;n++) {
                a[n]=reinterpret_cast<const int*>(x[n*128+b].qs)[z];
                mask|=a[n];
            }
            const auto* p=first+((b*32+4*z)*16*B);
            const unsigned h0=sector_load(p,mask&255), h1=sector_load(p+16*B,mask&65280);
            const unsigned h2=sector_load(p+32*B,mask&16711680), h3=sector_load(p+48*B,unsigned(mask)>>24);
            const unsigned lo=h0|(h1<<16), hi=h2|(h3<<16);
#pragma unroll
            for(int m=0;m<2;m++){
                const unsigned raw=__byte_perm(lo,hi,m?0x7531:0x6420);
                const int2 q=get_int_from_table_16(raw,kvalues_mxfp4);
#pragma unroll
                for(int n=0;n<N;n++) {
                    accum[n][2*m]=ggml_cuda_dp4a(q.x,a[n],accum[n][2*m]);
                    accum[n][2*m+1]=ggml_cuda_dp4a(q.y,a[n],accum[n][2*m+1]);
                }
            }
        }

                }
                {
                  const int a[1]={int(code[step])};
                  const unsigned h0=raw[step][0],h1=raw[step][1],h2=raw[step][2],h3=raw[step][3];
            const unsigned lo=h0|(h1<<16), hi=h2|(h3<<16);
#pragma unroll
            for(int m=0;m<2;m++){
                const unsigned raw=__byte_perm(lo,hi,m?0x7531:0x6420);
                const int2 q=get_int_from_table_16(raw,kvalues_mxfp4);
#pragma unroll
                for(int n=0;n<N;n++) {
                    accum[n][2*m]=ggml_cuda_dp4a(q.x,a[n],accum[n][2*m]);
                    accum[n][2*m+1]=ggml_cuda_dp4a(q.y,a[n],accum[n][2*m+1]);
                }
            }

                }
#pragma unroll
                for(int o=0;o<4;o++){
                    const float scale=sector_scale(powers[b*64*B+16*o]);
                    sum[0][o]+=(__low2float(x[b].ds)*scale)*accum[0][o];
                }
            }
        }
    } else {
#pragma unroll Unroll
    for(int i=0;i<8;i++){
        const int b=16*i+start;
        int accum[N][4]={};
#pragma unroll
        for(int g=0;g<4;g++){
            const int z=iq+(g&1)+(g&2)*2;
            int a[N], mask=0;
#pragma unroll
            for(int n=0;n<N;n++) {
                a[n]=reinterpret_cast<const int*>(x[n*128+b].qs)[z];
                mask|=a[n];
            }
            const auto* p=first+((b*32+4*z)*16*B);
            const unsigned h0=sector_load(p,mask&255), h1=sector_load(p+16*B,mask&65280);
            const unsigned h2=sector_load(p+32*B,mask&16711680), h3=sector_load(p+48*B,unsigned(mask)>>24);
            const unsigned lo=h0|(h1<<16), hi=h2|(h3<<16);
#pragma unroll
            for(int m=0;m<2;m++){
                const unsigned raw=__byte_perm(lo,hi,m?0x7531:0x6420);
                const int2 q=get_int_from_table_16(raw,kvalues_mxfp4);
#pragma unroll
                for(int n=0;n<N;n++) {
                    accum[n][2*m]=ggml_cuda_dp4a(q.x,a[n],accum[n][2*m]);
                    accum[n][2*m+1]=ggml_cuda_dp4a(q.y,a[n],accum[n][2*m+1]);
                }
            }
        }
#pragma unroll
        for(int o=0;o<4;o++){
            const float scale=sector_scale(powers[b*64*B+16*o]);
#pragma unroll
            for(int n=0;n<N;n++)sum[n][o]+=(__low2float(x[n*128+b].ds)*scale)*accum[n][o];
        }
    }

    }
#pragma unroll
    for(int n=0;n<N;n++){
#pragma unroll
        for(int o=0;o<4;o++)partial[n*2048+o*512+(r<<5)+(j^(r<<1))]=sum[n][o];
    }
    __syncthreads();
    const int w=t>>5, lane=t&31;
#pragma unroll
    for(int n=0;n<N;n++){
#pragma unroll
        for(int o=0;o<4;o++){
            const float v=warp_sum(partial[n*2048+o*512+(w<<5)+(lane^(w<<1))]);
            if(!lane){
                if constexpr (Compact) column[n*64+w+o*16]=v;
                else out[dst[n]*768+blockIdx.x*64+w+o*16]=v;
            }
        }
    }
    if constexpr (Compact){
        // Reuse the now-dead input staging area after the barrier at the end of dot accumulation.
        __syncthreads();
        if(w<2*N)out[dst[w>>1]*768+blockIdx.x*64+32*(w&1)+lane]=column[w*32+lane];
    }
}

template<int B, int U, int MinBlocks, bool Solo, bool Compact=false>
__global__ void __launch_bounds__(512,MinBlocks)
early_down(const unsigned long long* groups,const int* start,const int* ng,const int* ent,
           const block_q8_1* hq,NativeExpertLayout l,float* out) {
    __shared__ float partial[2048*(Solo?1:3)];
    __shared__ alignas(16) uint8_t staged[4608*(Solo?1:3)];
    const auto* xs=reinterpret_cast<const block_q8_1*>(staged);
    pdl_wait();
    for(int g=blockIdx.y;g<*ng;g+=gridDim.y){
        const auto* base=reinterpret_cast<const uint8_t*>(groups[g])+l.down_off;
        const int end=start[g+1];
        for(int e=start[g];e<end;e+=(Solo?1:3)){
            if(e!=start[g] || g!=(int)blockIdx.y)__syncthreads();
            const int n=Solo?1:min(3,end-e);
            for(int r=threadIdx.x;r<n*288;r+=512)
                mxfp4_cp_async_ca_16(staged+16*r,reinterpret_cast<const uint8_t*>(hq+128*e)+16*r);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if(n==1)early_dot<1,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
            if constexpr (!Solo) {
                if(n==2)early_dot<2,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
                if(n==3)early_dot<3,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
            }
        }
    }
}
}}
