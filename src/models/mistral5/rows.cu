#include <cstdlib>
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
namespace basalt::models::mistral5::asym {
namespace {
__global__ void fetch(const unsigned* p,int n) {
    // One word per sector. Do not retain a numerically modified copy.
    for(int i=8*(blockIdx.x*blockDim.x+threadIdx.x);i<n;i+=8*gridDim.x*blockDim.x)
        asm volatile("{ .reg .u32 tmp; ld.global.cg.u32 tmp, [%0]; }" :: "l"(p+i):"memory");
}
__global__ void move4(const uint4* in,uint4* out,int n,int ld) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col<n)out[blockIdx.y*ld+col]=in[blockIdx.y*n+col];
}
}
void bring(const void* p,int bytes,int blocks,cudaStream_t st) {
    fetch<<<blocks,128,0,st>>>((const unsigned*)p,bytes/4);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_ASYM prefetch launch");
}
void move_rows(const void* a,void* b,int bytes,int stride,int rows,cudaStream_t st) {
    if(bytes<=0 || rows<=0 || stride<bytes || ((uintptr_t(a)|uintptr_t(b)|bytes|stride)&15))
        throw std::runtime_error("NS_ASYM invalid vector span");
    move4<<<dim3((bytes/16+127)/128,rows),128,0,st>>>((const uint4*)a,(uint4*)b,bytes/16,stride/16);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_ASYM move launch");
}
}

// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "models/mistral5/kernels/q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::asym {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void publish(float xi, Q81* y, Q81* copy, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    copy[i / 32].qs[i % 32] = y[i / 32].qs[i % 32] = basalt::kernels::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) copy[i / 32].ds = y[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
}


struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
    Q81* copy;
};

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <int Width, bool pack>
__device__ __forceinline__ void step(const StepArgs& a, int r, int slice) {
    // A full slice has the same number of values on every lane. Only a partial slice needs bounds tests.
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    static_assert(Width % (kSplit * kThreads) == 0);
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][per];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < per; ++k)
            nrm[j][k] = j < a.reads && (full || threadIdx.x + k * kThreads < n) ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (!full && threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = (full || threadIdx.x + k * kThreads < n);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    cg::cluster_group cl = cg::this_cluster();
    // Every destination must have started before its first remote write. Send this
    // slice to each block once so all its warps can sum the slices locally.
    cl.sync();
    if (threadIdx.x < kSplit) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        *cl.map_shared_rank(slice_sum + slice, threadIdx.x) = t;
    }
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    // One CTA owns exactly 384 channels = 12 Q8_1 codes = 432 bytes.
    // The local output still uses the original quantizer and warp order.
    __shared__ __align__(16) Q81 stage[12];
    static_assert(Width==3072 && sizeof(stage)==27*sizeof(uint4));
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t) r * W + i] = y;
            if(rd.out_q){
                if constexpr(pack) {
                    publish(y,static_cast<Q81*>(rd.out_q)+(size_t)r*(W/32)+base/32,stage,i-base);
                } else {
                    publish(y,static_cast<Q81*>(rd.out_q)+(size_t)r*(W/32),a.copy+(size_t)r*(W/32),i);
                }
            }
        }
    }
    if constexpr(pack){
        __syncthreads();
        if(threadIdx.x<27){
            auto* dst=reinterpret_cast<uint4*>(a.copy+(size_t)r*(W/32)+base/32);
            dst[threadIdx.x]=reinterpret_cast<const uint4*>(stage)[threadIdx.x];
        }
    }
}

template <int Width, bool pack>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    step<Width,pack>(a, blockIdx.y, blockIdx.x);
}

__global__ void stamp(unsigned* dst,int ix,int rows){
    unsigned n=dst[0];
    if(ix==0)dst[0]=++n;
    if(!n || n>8192)return;
    unsigned *rec=dst+1+256*(n-1);
    unsigned long long tick;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick));
    rec[ix]=(unsigned)tick;
    if(ix==0)rec[1]=rows;
}
} // namespace
void record(unsigned* dst,int ix,int rows,cudaStream_t st) {
    stamp<<<1,1,0,st>>>(dst,ix,rows);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_JOINT timing");
    kernels::pdl_state().plain=1;
}
void publish_step(float* streams, const float* u, const float* u2, const float* write, const float* retain,
                  float max_forget, const StreamRead* reads, int n, float eps, int rows, void* copy, cudaStream_t st) {
    if(rows<=0 || rows>4 || n<1 || n>2 || !copy || !reads[n-1].out_q || (n==2 && reads[0].out_q))
        throw std::runtime_error("NS_JOINT invalid mirror");
    StepArgs a{streams,u,u2,write,retain,max_forget,eps,3072,n,{},static_cast<Q81*>(copy)};
    for(int j=0;j<n;++j)a.read[j]=reads[j];
    static const bool pack=[](){
        const char* p=std::getenv("NS_MIRROR_PACK");
        bool enabled=p && std::atoi(p)==1;
        std::fprintf(stderr,"NS_MIRROR_PACK enabled=%d\n",int(enabled));
        return enabled;
    }();
    const auto kernel=pack?step_kernel<3072,true>:step_kernel<3072,false>;
    kernels::launch_pdl(kernel,dim3(kSplit,(unsigned)rows),dim3(kThreads),0,st,a);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_JOINT publish failed");
}
} // namespace basalt::models::mistral5::asym


#include "kernels/cuda/mx_mma.cuh"
#include "kernels/cuda/native_mmvq_mx_epilogue.cuh"
#include "kernels/cuda/native_mmvq_mx_cpasync.cuh"
#include "basalt/kernels/native_mmvq.hpp"
namespace basalt::models::mistral5::asym {
namespace {
using namespace ::basalt::kernels;
template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
#endif

// Read-only loads can move before a grid dependency wait. Use coherent reads
// of the activations when an independent weight prefetch precedes the wait.
template <bool COHERENT, class T>
__device__ __forceinline__ T mx_input(const T* p) {
    if constexpr (COHERENT) return *p;
    else return __ldg(p);
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
/// STAGE = 1 (MXFP8, 16 rows, non-gather, non-paired): stages the first iteration's read-only weight loads before
/// pdl_wait() using plain __ldg, then consumes them after pdl_wait() before entering the main loop at m = 1.
/// PK: the activations are the packed records of native_mxfp8_pack_act, read as two 8-byte loads a column tile.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false,
          int STAGE = 0, bool PAIRS = false, bool PK = false, bool VEC = false, bool FOUR = false,
          bool READER396 = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    static_assert(STAGE == 0 || (STAGE == 1 && TY == 46 && RPB == 16 && !GATHER && !PAIRS));
    static_assert(!PK || (TY == 46 && !GATHER && !PAIRS && STAGE == 0));
#if __CUDA_ARCH__ >= 900
    constexpr int kStage = STAGE;
#else
    constexpr int kStage = 0;
#endif
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = row_bytes<TY>(n_in);
    const uint8_t* wra = w_base + (int64_t) (GATHER ? gather[row0 + g] : row0 + g) * rb;
    const uint8_t* wrb = GATHER ? w_base + (int64_t) gather[row0 + 8 + g] * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }
    struct StagedMx {
        uint32_t wa0, wa1, sa;
        uint32_t wb0, wb1, sb;
    };
    [[maybe_unused]] StagedMx st[kStage > 0 ? kStage : 1] = {};
    if constexpr (kStage > 0) {
#pragma unroll
        for (int k = 0; k < kStage; ++k) {
            const int u = wp + WPB * k;
            if (u < nb) {
                const uint8_t* ba = wra + (int64_t) (u >> 2) * kMxBlock;
                const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
                st[k].wa0 = __ldg(reinterpret_cast<const uint32_t*>(qa));
                st[k].wa1 = __ldg(reinterpret_cast<const uint32_t*>(qa + 16));
                st[k].sa = __ldg(ba + (u & 3));
                const uint8_t* bb = wrb + (int64_t) (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                st[k].wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb));
                st[k].wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
                st[k].sb = __ldg(bb + (u & 3));
            }
        }
        // Pin staged weight loads before pdl_wait() so they are not sunk past ACQBULK.
#pragma unroll
        for (int k = 0; k < kStage; ++k)
            asm volatile("" : "+r"(st[k].wa0), "+r"(st[k].wa1), "+r"(st[k].sa),
                              "+r"(st[k].wb0), "+r"(st[k].wb1), "+r"(st[k].sb) :: "memory");
        pdl_wait();
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
    if constexpr (kStage > 0) {
#pragma unroll
        for (int m = 0; m < kStage; ++m) {
            const int u = wp + WPB * m;
            if (u >= nb) break;
            const int s = kChains == 1 ? 0 : (m & (kChains - 1));
            uint32_t a0[4], a1[4];
            a0[0] = mxmma::e4m3x2_half2(st[m].wa0);
            a0[2] = mxmma::e4m3x2_half2(st[m].wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(st[m].wa1);
            a1[2] = mxmma::e4m3x2_half2(st[m].wa1 >> 16);
            a0[1] = mxmma::e4m3x2_half2(st[m].wb0);
            a0[3] = mxmma::e4m3x2_half2(st[m].wb0 >> 16);
            a1[1] = mxmma::e4m3x2_half2(st[m].wb1);
            a1[3] = mxmma::e4m3x2_half2(st[m].wb1 >> 16);
            const float dwa = mxmma::ue8m0_f32(st[m].sa), dwb = mxmma::ue8m0_f32(st[m].sb);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                const float d0 =
                    x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 =
                    x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                float c[4];
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
            }
        }
    }
#pragma unroll 4
    for (int m = kStage; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (VEC) {
            static_assert(TY==46 && RPB==16 && !GATHER && !PAIRS && !PK && STAGE==0);
            const uint8_t* tile=w_base+(size_t)row0*rb;
            const auto* ptr=tile+512*u+16*lane;
            const uint32_t scales=__ldg(reinterpret_cast<const uint16_t*>(tile+512*nb)+u*8+g);
            uint4 v;
            asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" :
                 "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(ptr));
            dwa=mxmma::ue8m0_f32(scales&255u);
            dwb=mxmma::ue8m0_f32(scales>>8);
            a0[0]=mxmma::e4m3x2_half2(v.x);
            a0[2]=mxmma::e4m3x2_half2(v.x>>16);
            a1[0]=mxmma::e4m3x2_half2(v.y);
            a1[2]=mxmma::e4m3x2_half2(v.y>>16);
            a0[1]=mxmma::e4m3x2_half2(v.z);
            a0[3]=mxmma::e4m3x2_half2(v.z>>16);
            a1[1]=mxmma::e4m3x2_half2(v.w);
            a1[3]=mxmma::e4m3x2_half2(v.w>>16);
        } else if constexpr (PAIRS) {
            static_assert(TY == 46 && RPB == 16 && !GATHER);
            const uint8_t* tile = w_base + (size_t) row0 * rb;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + (size_t) u * 512) + t * 8 + g;
            const uint32_t scales = __ldg(reinterpret_cast<const uint16_t*>(tile + (size_t) 512 * nb) + u * 8 + g);
            dwa = mxmma::ue8m0_f32(scales & 255u);
            dwb = mxmma::ue8m0_f32(scales >> 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t q0 = __ldg(p + j * 32), q1 = __ldg(p + j * 32 + 64);
                a0[2 * j] = mxmma::e4m3x2_half2(q0);
                a0[2 * j + 1] = mxmma::e4m3x2_half2(q0 >> 16);
                a1[2 * j] = mxmma::e4m3x2_half2(q1);
                a1[2 * j + 1] = mxmma::e4m3x2_half2(q1 >> 16);
            }
        } else if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
            if constexpr (RPB == 16) {
                const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[2] = va0.y;
            a1[0] = va1.x; a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x; a0[3] = vb0.y;
                a1[1] = vb1.x; a1[3] = vb1.y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            uint32_t q0, q1;
            float d0, d1;
            if constexpr (PK) {   // the packed activations: one 8-byte load of the lane's two q words, one of its two scales
                const uint32_t* rec = x_base + ((int64_t) u * ((ncols + 7) >> 3) + (col0 >> 3) + ct) * 72;
                const uint2 qq = mx_input<COHERENT_X>(reinterpret_cast<const uint2*>(rec + (g * 4 + t) * 2));
                const float2 dd = mx_input<COHERENT_X>(reinterpret_cast<const float2*>(rec + 64 + 2 * t));
                q0 = qq.x; q1 = qq.y; d0 = dd.x; d1 = dd.y;
            } else if constexpr (READER396) {
                static_assert(TY == 46 && CT == 1 && WPB == 16 && RPB == 16 && FOUR && COHERENT_X &&
                              !GATHER && !PAIRS && !VEC && !PK && STAGE == 0);
                // One warp reads up to three raw Q8_1 records. Lanes 12..15 and 28..31
                // supply header words. Zero-fill missing columns before all three shuffles.
                const int side = lane >> 4;
                const int group = g & 3;
                const bool header = group == 3;
                const int xcol = header ? (2*t + side) : group;
                const int word = header ? 0 : (1 + t + 4*side);
                const uint32_t v = xcol < ncols
                    ? mx_input<COHERENT_X>(x_base + xcol * x_col_words + 9*u + word) : 0u;
                const uint32_t mate = __shfl_xor_sync(0xffffffffu, v, 16);
                const uint32_t even = __shfl_sync(0xffffffffu, v, 12 + t);
                const uint32_t odd  = __shfl_sync(0xffffffffu, v, 28 + t);
                q0 = lane < 12 ? v : 0u;
                q1 = lane < 12 ? mate : 0u;
                d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(even)));
                d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(odd)));
            } else {
                q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                d0 = x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                d1 = x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            }
            float c[4];
            if constexpr (TY == 46) {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            if constexpr(FOUR) {
                static_assert(CT==1 && RPB==16 && (WPB==8 || WPB==16));
                // Inactive MMA columns still participate in the instruction.
                // Keep only columns 0..3. For each warp 64 consecutive results.
                if (col<4) s_part[wp*64 + col*16 + row]=val;
            } else s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (FOUR ? idx : (col * RPB + row) * (WPB + 1));
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr(FOUR) {
                    if constexpr(WPB==8)wv[w]=p[64*w];
                    else wv[w]=__fadd_rn(p[64*w],p[64*(w+8)]);
                } else if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    __trap();
#endif
}

template <int CT, int WPB, int STAGE>
__global__ void __launch_bounds__(64 * WPB) branch_up(const uint8_t* __restrict__ W,
                                                                      const uint32_t* X, uint8_t* q_out,
                                                                      int n_in, int n_out, int ncols, float cap) {
    constexpr int kG = 32 * WPB, kR = 32;
    __shared__ float s_part[2][8 * 16 * (WPB + 1)];
    __shared__ __align__(16) float s_y[kMxEpiMaxCols * kR];
    pdl_launch_dependents();
    if constexpr (STAGE == 0) pdl_wait();
    const int tid = (int) threadIdx.x, h = tid / kG;
    const int row0 = int(blockIdx.x + blockIdx.x/3) * kR;
    mx_mmvq_stage<46, CT, WPB, false, 16, false, true, STAGE>(
        W + (int64_t) (row0 + 16 * h) * row_bytes<46>(n_in), X, s_y + 16 * h, n_in, ncols,
        (int64_t) (n_in / 32) * 9, kR, 0, 0, tid - h * kG, s_part[h]);
    __syncthreads();
    const int c = tid >> 5, lane = tid & 31;
    if (c < ncols)
        mx_epi::relu2_q8_1_warp(s_y[c * 32 + lane], cap, q_out + ((int64_t) c * (n_out / 32) + blockIdx.x) * 36, lane);
}

__device__ __forceinline__ unsigned conditional_word(const unsigned* p, unsigned mask) {
    unsigned value = 0;
    asm("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }"
        : "+r"(value) : "r"(mask), "l"(p));
    return value;
}

__device__ __forceinline__ unsigned all_columns(unsigned word) {
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    return word | __shfl_xor_sync(0xffffffffu, word, 8);
}

// Sparse paired MXFP8 GEMV for 1..4 columns (K a multiple of 512, M = 3072): skips every weight pair whose
// Q8_1 activation bytes are zero across all live columns while preserving exact dense accumulation order.
template <bool Remote>
__global__ void __launch_bounds__(Remote?128:384, 2)
branch_down(const unsigned char* __restrict__ w, const unsigned* __restrict__ x, float* __restrict__ y, float* __restrict__ other, int t_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float partial[16 * 128];
    pdl_launch_dependents();
    pdl_wait();
    constexpr int nb=Remote?96:384;
    constexpr int stride=Remote?4:12;
    constexpr int M = 3072;
    const int r = blockIdx.x;
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int c = g % 4 < t_count ? g % 4 : 0;
    constexpr int codes=stride*24;
    const unsigned* xg = x + 9 * codes * c;
    const unsigned* x0 = x + 9 * codes * (t * 2 < t_count ? t * 2 : 0);
    const unsigned* x1 = x + 9 * codes * (t * 2 + 1 < t_count ? t * 2 + 1 : 0);
    // Two 16-output CTAs share one channel-layout tile. Preserve the existing
    // reduction subtree and signed-zero masks on both the main and helper.
    const unsigned char* base = w + (size_t)(r >> 1) * nb * 1056;
    const unsigned* tile = reinterpret_cast<const unsigned*>(base) + 8*t + g;
    const unsigned* sc = reinterpret_cast<const unsigned*>(base + (size_t)nb*1024) + g;
    const unsigned shift = (r & 1)*16;
    const unsigned perm = shift ? 0x7362 : 0x5140;
    constexpr float zero[4] = {};
    float acc[2][4] = {};
#pragma unroll 2
    for (int i = 0; i < 24; ++i) {
        const int ix=wp+stride*i;
        const int u = Remote? ix : wp+wp/3+16*i;
        const unsigned lo = __ldg(xg + ix * 9 + 1 + t), hi = __ldg(xg + ix * 9 + 5 + t);
        const unsigned ml = all_columns(lo), mh = all_columns(hi);
        const unsigned s = (__ldg(sc + 8*u) >> shift) & 65535u;
        const unsigned* p = tile + 256*u;
        const unsigned a = __byte_perm(conditional_word(p, ml & 65535u), conditional_word(p + 32, ml & 65535u), perm);
        const unsigned b = __byte_perm(conditional_word(p + 64, ml >> 16), conditional_word(p + 96, ml >> 16), perm);
        const unsigned d = __byte_perm(conditional_word(p + 128, mh & 65535u), conditional_word(p + 160, mh & 65535u), perm);
        const unsigned e = __byte_perm(conditional_word(p + 192, mh >> 16), conditional_word(p + 224, mh >> 16), perm);
        const float dx0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0 + ix * 9))));
        const float dx1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1 + ix * 9))));
        const float dw0 = mxmma::ue8m0_f32(s & 255u), dw1 = mxmma::ue8m0_f32(s >> 8);
        unsigned a0[4] = {mxmma::e4m3x2_half2(a), mxmma::e4m3x2_half2(a >> 16), mxmma::e4m3x2_half2(b),
                          mxmma::e4m3x2_half2(b >> 16)};
        unsigned a1[4] = {mxmma::e4m3x2_half2(d), mxmma::e4m3x2_half2(d >> 16), mxmma::e4m3x2_half2(e),
                          mxmma::e4m3x2_half2(e >> 16)};
        unsigned b00, b01, b10, b11;
        mxmma::s8x4_half2(lo, b00, b01);
        mxmma::s8x4_half2(hi, b10, b11);
        float dot[4];
        mxmma::mma_f16_k16(dot, a0, b00, b01, zero);
        mxmma::mma_f16_k16(dot, a1, b10, b11, dot);
        acc[i % 2][0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc[i % 2][0]);
        acc[i % 2][1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc[i % 2][1]);
        acc[i % 2][2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc[i % 2][2]);
        acc[i % 2][3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc[i % 2][3]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int idx = (t * 2 + (q & 1)) * 16 + (q / 2) * 8 + g;
        partial[(Remote?wp:(wp+wp/3)) * 128 + (idx ^ ((idx >> 2) & 24))] = __fadd_rn(acc[0][q], acc[1][q]);
    }
    __syncthreads();
    if (tid < t_count * 16) {
        const float* p = partial + (tid ^ ((tid >> 2) & 24));
        const size_t dst=(size_t)(tid/16)*M+16*r+tid%16;
        if constexpr(Remote){
            // Remote compact warp 0,1,2,3 represents original warp 3,7,11,15.
            const float z3=__fadd_rn(p[0],p[256]);
            const float z7=__fadd_rn(p[128],p[384]);
            y[dst]=__fadd_rn(z3,z7);
        } else {
            const float z0=__fadd_rn(p[0],p[1024]), z1=__fadd_rn(p[128],p[1152]);
            const float z2=__fadd_rn(p[256],p[1280]), z4=__fadd_rn(p[512],p[1536]);
            const float z5=__fadd_rn(p[640],p[1664]), z6=__fadd_rn(p[768],p[1792]);
            y[dst]=__fadd_rn(__fadd_rn(z0,z4),__fadd_rn(z2,z6));
            other[dst]=__fadd_rn(z1,z5);
        }
    }
#else
    (void) w; (void) x; (void) y; (void) t_count;
    __trap();
#endif
}


__global__ void branch_join(float *y,const float* odd,const float* remote){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    y[i]=__fadd_rn(y[i],__fadd_rn(odd[i],remote[i]));
}
}
void branch_near(const uint8_t* up,const uint8_t* down,const void* x,void* h,float* y,float* other,int rows,float cap,cudaStream_t st){
    branch_up<1,16,1><<<288,1024,0,st>>>(up,(const uint32_t*)x,(uint8_t*)h,3072,9216,rows,cap);
    branch_down<false><<<192,384,0,st>>>(down,(const uint32_t*)h,y,other,rows);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)throw std::runtime_error(std::string("NS_BRANCH near ")+cudaGetErrorString(rc));
}
void branch_far(const uint8_t* up,const uint8_t* down,const void* x,void* h,float* y,int rows,float cap,cudaStream_t st){
    ::basalt::kernels::native_mxfp8_mmvq_relu2_q8_1(up,x,h,3072,3072,rows,cap,st);
    branch_down<true><<<192,128,0,st>>>(down,(const uint32_t*)h,y,nullptr,rows);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess)throw std::runtime_error(std::string("NS_BRANCH far ")+cudaGetErrorString(rc));
}
void branch_finish(float* y,const float* odd,const float* remote,int rows,cudaStream_t st){
    branch_join<<<24*rows,128,0,st>>>(y,odd,remote);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_BRANCH finish");
}
}

namespace basalt::models::mistral5::asym { namespace fold {
namespace bk = basalt::kernels;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}


__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
}


// Remote activations are a compact suffix of V and the entire gate.
// Load every remote value once. A suffix CTA rolls its four taps over all rows.
__global__ void __launch_bounds__(128) prep(float* proj,const float* remote,int n,
    const float* w,const float* state,int rows,float* out,float* in,float* ab,
    const float* a_log,const float* bias) {
    constexpr int cols=16896,ld=18432;
    const int vec=blockIdx.x,r=blockIdx.y,c=vec*128+threadIdx.x;
    const int cut=ld-n;
    float wt[kMaxTaps];
    conv_taps(w,cols,4,vec,wt);
    bk::pdl_wait();
    if(vec>132){
        const int gate=c-128;
        proj[r*ld+gate]=remote[r*n+gate-cut];
        return;
    }
    if(vec<132 && c>=cut){
        if(r)return;
        float a=state[c],b=state[cols+c],d=state[2*cols+c];
        for(int j=0;j<rows;++j){
            float e=remote[j*n+c-cut];
            float acc=0.f;
            acc+=wt[0]*a; acc+=wt[1]*b; acc+=wt[2]*d; acc+=wt[3]*e;
            in[j*cols+c]=e;
            out[j*cols+c]=acc/(1.f+expf(-acc));
            a=b;b=d;d=e;
        }
        return;
    }
    __shared__ float v[128];
    conv_prep_row(proj,ld,wt,state,cols,4,out,in,ab,ab,96,a_log,bias,24,3,r,vec,v);
}
}
void fold_prep(float* proj,const float* remote,int n,const float* w,const float* state,
    int rows,float* out,float* in,float* ab,const float* a_log,const float* bias,cudaStream_t st){
    basalt::kernels::launch_pdl(fold::prep,dim3(145,rows),dim3(128),0,st,proj,remote,n,w,state,rows,out,in,ab,a_log,bias);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_FOLD_BACK kernel");
}
}

namespace basalt::models::mistral5::asym { namespace fold {
// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

template <int N, int Warps>
__device__ __forceinline__ void scan_rows(int tile, const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* state, float* state_out, int rows, int heads,
                                          float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = tile * Warps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

// Four warps own a 128-channel vector. All 16 warps participate in both block barriers.
struct GridArgs {
    float *proj;
    const float *remote;
    int n;
    const float *w,*history;
    int rows;
    float *conv,*in,*ab;
    const float *alog,*bias,*state;
    float *next,*go;
    const float *norm;
    float eps;
    void *codes;
    const uint8_t *output;
    float *upd;
};
// Decode on the asymmetric layout. Each block owns a complete recurrent head.
// The tape for prefix replay is still written. Only consumers within the head
// bypass the global copy. No inter-block arrival counter or cross-head barrier.
__global__ void __launch_bounds__(1024,1) single_head(GridArgs a) {
    constexpr int C=16896, L=18432, H=24, W=128;
    const int h=blockIdx.x, t=threadIdx.x, v=t/32, x=t%32, cut=L-a.n;
    __shared__ float f[4][704], z[4][64], coeff[4][4], gate[4][64], scale[4][4];
    // Q, three K vectors and three V vectors occupy disjoint channel ranges.
    if(t<704){
        const int c=t<128?h*128+t:(t<512?3072+h*384+t-128:12288+h*192+t-512);
        const float4 wt=reinterpret_cast<const float4*>(a.w)[c];
        float a0=a.history[c], a1=a.history[C+c], a2=a.history[2*C+c];
        for(int r=0;r<a.rows;++r){
            float a3=c<cut?a.proj[r*L+c]:a.remote[r*a.n+c-cut];
            float b=0.f;
            b+=wt.x*a0;b+=wt.y*a1;b+=wt.z*a2;b+=wt.w*a3;
            a.in[r*C+c]=a3;
            const float y=b/(1.f+expf(-b));
            f[r][t]=y;
            if(t>=512)a.conv[r*C+c]=y;
            a0=a1;a1=a2;a2=a3;
        }
    } else if(t<960){
        const int r=(t-704)/64;
        if(r<a.rows)gate[r][t%64]=a.remote[r*a.n+C+h*64+t%64-cut];
    } else if(t<976){
        const int j=(t-960)%4, r=(t-960)/4;
        if(r<a.rows){
            int off=r*96+(j?H+3*h+j-1:h);
            float q=a.ab[off];
            float y=j?1.f/(1.f+expf(-q)):expf(-expf(a.alog[h])*softplusf(q+a.bias[h]));
            coeff[r][j]=y;
            a.ab[off]=y;
        }
    }
    const int pos=h*8192+v*128+x;
    float s[2][4];
#pragma unroll
    for(int j=0;j<2;++j)
#pragma unroll
        for(int i=0;i<4;++i)s[j][i]=a.state[pos+j*4096+32*i];
    __syncthreads();
    if(v<4*a.rows) {
        const int r=v/4, i=v%4;
        float sum=0.f;
#pragma unroll
        for(int j=0;j<4;++j){float val=f[r][i*128+x+32*j];sum+=val*val;}
        sum=warp_sum(sum);
        if(!x)scale[r][i]=1.f/sqrtf(sum+1.e-6f);
    }
    __syncthreads();
    if(t<512) {
        const int c=t<W?h*W+t:3072+h*384+t-W;
        for(int r=0;r<a.rows;++r){
            const float a0=f[r][t]*scale[r][t/W];
            f[r][t]=a0;
            a.conv[r*C+c]=a0;
        }
    }
    __syncthreads();
    for(int r=0;r<a.rows;++r){
#pragma unroll
        for(int d=0;d<2;++d)
#pragma unroll
            for(int i=0;i<4;++i)s[d][i]*=coeff[r][0];
#pragma unroll
        for(int j=0;j<3;++j) {
            float k[4];
#pragma unroll
            for(int i=0;i<4;++i)k[i]=f[r][128+j*128+x+i*32];
#pragma unroll
            for(int d=0;d<2;++d){
                float dot=0.f;
#pragma unroll
                for(int i=0;i<4;++i)dot+=s[d][i]*k[i];
                float delta=coeff[r][j+1]*(f[r][512+j*64+v+d*32]-warp_sum(dot));
#pragma unroll
                for(int i=0;i<4;++i)s[d][i]+=delta*k[i];
            }
        }
#pragma unroll
        for(int d=0;d<2;++d){
            float dot=0.f;
#pragma unroll
            for(int i=0;i<4;++i)dot+=s[d][i]*f[r][x+i*32];
            float result=warp_sum(dot)*(1.f/sqrtf(128.f));
            if(!x)z[r][v+d*32]=result;
        }
    }
#pragma unroll
    for(int j=0;j<2;++j)
#pragma unroll
        for(int i=0;i<4;++i)a.next[pos+j*4096+32*i]=s[j][i];
    __syncthreads();
    if(v<a.rows){
        float sum=0.f,b[2];
#pragma unroll
        for(int j=0;j<2;++j){
            int c=x+j*32;
            float g=gate[v][c];
            b[j]=z[v][c]*(g/(1.f+expf(-g)));
            sum+=b[j]*b[j];
        }
        float inv=1.f/sqrtf(warp_sum(sum)/64.f+a.eps);
#pragma unroll
        for(int j=0;j<2;++j){
            const int c=h*64+x+j*32;
            q8_1_put(b[j]*inv*a.norm[c],static_cast<Q81*>(a.codes),v*1536+c);
        }
    }
}
// Four independent CTAs own disjoint V slices. Replicating Q/K processing keeps the
// register recurrence independent of remote blocks. Only slice 0 writes the Q/K tape.
// The small second launch is the sole writer of the transformed coefficient tape.
__device__ __forceinline__ float factor(const GridArgs& a,int h,int r,int j){
    float b=a.ab[r*96+(j?24+h*3+j-1:h)];
    return j?1.f/(1.f+expf(-b)):expf(-expf(a.alog[h])*softplusf(b+a.bias[h]));
}
__global__ void __launch_bounds__(512,2) quarters(GridArgs a) {
    constexpr int L=18432,C=16896;
    const int h=blockIdx.x/4, slice=blockIdx.x%4, t=threadIdx.x, x=t%32, v=t/32;
    const int cut=L-a.n;
    __shared__ float qk[4][512], vals[4][48], coeff[4][4], gate[4][16];
    const int pos=h*8192+(slice*16+v)*128+x;
    float s[4];
#pragma unroll
    for(int i=0;i<4;++i)s[i]=a.state[pos+i*32];
    if(t<48){
        int c=12288+h*192+(t/16)*64+slice*16+(t%16);
        const float4 wt=reinterpret_cast<const float4*>(a.w)[c];
        float a0=a.history[c],a1=a.history[C+c],a2=a.history[2*C+c];
        for(int r=0;r<a.rows;++r){
            float next=c<cut?a.proj[r*L+c]:a.remote[r*a.n+c-cut];
            float b=0.f;
            b+=wt.x*a0;b+=wt.y*a1;b+=wt.z*a2;b+=wt.w*next;
            float y=b/(1.f+expf(-b));
            a.in[r*C+c]=next;
            vals[r][t]=y;
            a.conv[r*C+c]=y;
            a0=a1;a1=a2;a2=next;
        }
    }
    if(t>=64 && t<64+16*a.rows){
        int r=(t-64)/16;
        gate[r][t%16]=a.remote[r*a.n+C+h*64+slice*16+t%16-cut];
    }
    if(t>=128 && t<128+4*a.rows)coeff[(t-128)/4][t%4]=factor(a,h,(t-128)/4,t%4);
    if(v<4*a.rows){
        const int r=v/4, q=v%4;
        const int offset=q?3072+h*384+(q-1)*128:h*128;
        float sum=0.f, tmp[4];
#pragma unroll
        for(int i=0;i<4;++i){
            int c=offset+x+32*i;
            const float4 w=reinterpret_cast<const float4*>(a.w)[c];
            float b=0.f;
            b+=w.x*(r<3?a.history[r*C+c]:a.proj[(r-3)*L+c]);
            b+=w.y*(r<2?a.history[(r+1)*C+c]:a.proj[(r-2)*L+c]);
            b+=w.z*(r<1?a.history[2*C+c]:a.proj[(r-1)*L+c]);
            float raw=a.proj[r*L+c];
            b+=w.w*raw;
            if(!slice)a.in[r*C+c]=raw;
            tmp[i]=b/(1.f+expf(-b));
            sum+=tmp[i]*tmp[i];
        }
        // The reference uses lane zero's warp sum for every channel of this vector.
        float inv=1.f/sqrtf(__shfl_sync(0xffffffffu,warp_sum(sum),0)+1.e-6f);
#pragma unroll
        for(int i=0;i<4;++i){
            float y=tmp[i]*inv;
            qk[r][q*128+x+32*i]=y;
            if(!slice)a.conv[r*C+offset+x+32*i]=y;
        }
    }
    __syncthreads();
    for(int r=0;r<a.rows;++r) {
#pragma unroll
        for(int i=0;i<4;++i)s[i]*=coeff[r][0];
#pragma unroll
        for(int j=0;j<3;++j) {
            float k[4], dot=0.f;
#pragma unroll
            for(int i=0;i<4;++i){
                k[i]=qk[r][128+j*128+x+32*i];
                dot+=s[i]*k[i];
            }
            float delta=coeff[r][j+1]*(vals[r][j*16+v]-warp_sum(dot));
#pragma unroll
            for(int i=0;i<4;++i)s[i]+=delta*k[i];
        }
        float dot=0.f;
#pragma unroll
        for(int i=0;i<4;++i)dot+=s[i]*qk[r][x+i*32];
        float val=warp_sum(dot)*(1.f/sqrtf(128.f));
        float g=gate[r][v];
        if(!x)a.go[r*1536+h*64+slice*16+v]=val*(g/(1.f+expf(-g)));
    }
#pragma unroll
    for(int i=0;i<4;++i)a.next[pos+i*32]=s[i];
}
__global__ void __launch_bounds__(128) finish_quarters(GridArgs a){
    int h=4*blockIdx.x+threadIdx.x/32,r=blockIdx.y,x=threadIdx.x%32;
    if(x<4){
        int off=r*96+(x?24+h*3+x-1:h);
        a.ab[off]=factor(a,h,r,x);
    }
    float b[2],sum=0.f;
#pragma unroll
    for(int d=0;d<2;++d){
        b[d]=a.go[r*1536+h*64+d*32+x];
        sum+=b[d]*b[d];
    }
    float inv=1.f/sqrtf(warp_sum(sum)/64.f+a.eps);
#pragma unroll
    for(int d=0;d<2;++d){
        int c=h*64+x+d*32;
        q8_1_put(b[d]*inv*a.norm[c],static_cast<Q81*>(a.codes),r*1536+c);
    }
}
__global__ void __launch_bounds__(512) recurrent(GridArgs a){
    auto grid=cooperative_groups::this_grid();
    __shared__ float buf[8*16*17];
    constexpr int ld=18432,C=16896;
    const int tid=threadIdx.x, t=tid%128, lane=t%32;
    const int cut=ld-a.n;
    for(int q=blockIdx.x*4;q<145*a.rows;q+=gridDim.x*4){
        int job=q+tid/128,vec=job%145,r=job/145,c=vec*128+t;
        float y=0.f;
        if(r<a.rows){
            if(vec<132){
                const bool local=c<cut;
                float acc=0;
#pragma unroll
                for(int j=0;j<4;j++){
                    int k=r-3+j;
                    float x=k<0?a.history[(k+3)*C+c]:(local?a.proj[k*ld+c]:a.remote[k*a.n+c-cut]);
                    acc+=a.w[4*c+j]*x;
                    if(j==3)a.in[r*C+c]=x;
                }
                y=acc/(1.f+expf(-acc));
            }else if(vec==132 && t<96){
                float x=a.ab[96*r+t];
                a.ab[96*r+t]=t<24?expf(-expf(a.alog[t])*softplusf(x+a.bias[t])):1.f/(1.f+expf(-x));
            }else if(vec>132){
                int g=c-128;
                a.proj[r*ld+g]=a.remote[r*a.n+g-cut];
            }
        }
        buf[tid]=y;
        __syncthreads();
        if(t<32 && vec<96){
            float ss=0.f;
#pragma unroll
            for(int i=0;i<4;i++){float z=buf[tid+32*i];ss+=z*z;}
            ss=warp_sum(ss);
            if(t==0)buf[512+tid/128]=1.f/sqrtf(ss+1.e-6f);
        }
        __syncthreads();
        if(vec<132 && r<a.rows)a.conv[r*C+c]=vec<96?y*buf[512+tid/128]:y;
        __syncthreads();
    }
    grid.sync();
    for(int b=blockIdx.x;b<96;b+=gridDim.x)
        scan_rows<3,16>(b,a.conv,a.ab,96,a.state,a.next,a.rows,24,a.go);
    grid.sync();
    const int job=blockIdx.x*16+tid/32;
    if(job<24*a.rows){
        const int r=job/24,h=job%24;
        float ss=0.f,v[2];
#pragma unroll
        for(int i=0;i<2;i++){
            int c=h*64+lane+i*32;
            float g=a.proj[r*ld+C+c];
            v[i]=a.go[r*1536+c]*(g/(1.f+expf(-g)));
            ss+=v[i]*v[i];
        }
        float inv=1.f/sqrtf(warp_sum(ss)/64.f+a.eps);
#pragma unroll
        for(int i=0;i<2;i++){
            int c=h*64+lane+i*32;
            q8_1_put(v[i]*inv*a.norm[c],static_cast<Q81*>(a.codes),r*1536+c);
        }
    }
    grid.sync();
    for(int b=blockIdx.x;b<192;b+=gridDim.x){
        mx_mmvq_stage<46,1,16,false,16,false,true,0>(a.output,static_cast<const uint32_t*>(a.codes),a.upd,
             1536,a.rows,432,3072,b*16,0,tid,buf);
        __syncthreads();
    }
}
}
void grid_run(float* p,const float* remote,int n,const float* w,const float* hist,int rows,float* conv,float* in,float* ab,
              const float* alog,const float* bias,const float* st,float* next,float* go,const float* norm,float eps,void* codes,
              const uint8_t* output,float* upd,cudaStream_t stream){
    fold::GridArgs a{p,remote,n,w,hist,rows,conv,in,ab,alog,bias,st,next,go,norm,eps,codes,output,upd};
    if(!output && n>=1536 && n<=4608 && rows>=1 && rows<=4) {
        static const int quarters=[](){
            const char *q=std::getenv("NS_QUARTER_MASK");
            return q?std::atoi(q):0;
        }();
        if (quarters & (1<<(rows-1))) {
            fold::quarters<<<96,512,0,stream>>>(a);
            if(auto e=cudaPeekAtLastError();e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
            fold::finish_quarters<<<dim3(6,rows),128,0,stream>>>(a);
        } else fold::single_head<<<24,1024,0,stream>>>(a);
        if(auto e=cudaPeekAtLastError();e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        return;
    }
    if(!output)throw std::runtime_error("NS head fold geometry");
    static thread_local int blocks=0;
    if(!blocks){
        int dev,sm,k,coop;
        if(cudaGetDevice(&dev)!=cudaSuccess || cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,dev)!=cudaSuccess || !coop ||
           cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev)!=cudaSuccess ||
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&k,fold::recurrent,512,0)!=cudaSuccess || k<1)
            throw std::runtime_error("NS_GRID no cooperative launch");
        blocks=sm*k<192?sm*k:192;
        std::fprintf(stderr,"NS_GRID active blocks=%d sm=%d occupancy=%d\n",blocks,sm,k);
    }
    void* args[]={&a};
    auto rc=cudaLaunchCooperativeKernel((const void*)fold::recurrent,dim3(blocks),dim3(512),args,0,stream);
    if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));
}
}

namespace basalt::models::mistral5::asym {
namespace fold {
// A grid on the helper stages the compact activation once, then reuses it across output tiles.
__global__ void __launch_bounds__(512,2) four_main(const uint8_t* w,const uint32_t* x,float* y,int stride,int rows){
    __shared__ float buf[16*64];
    mx_mmvq_stage<46,1,16,false,16,false,true,0,false,false,false,true>(w,x,y,
        3072,rows,864,stride,blockIdx.x*16,0,threadIdx.x,buf);
}
__global__ void __launch_bounds__(512,2) four_main_396(const uint8_t* w,const uint32_t* x,float* y,int stride,int rows){
    __shared__ float buf[16*64];
    mx_mmvq_stage<46,1,16,false,16,false,true,0,false,false,false,true,true>(w,x,y,
        3072,rows,864,stride,blockIdx.x*16,0,threadIdx.x,buf);
}
// Ready tiles may share SMs with unrelated expert work. Keep identical dot, partial sums
// and output addressing. Input publication is ordered by the helper compute stream.
__global__ void __launch_bounds__(256,2) ready_tile(const uint32_t* local,const uint8_t* w,float* out,int n,int rows){
    __shared__ float buf[8*16*9];
    mx_mmvq_stage<46,1,8,false,16,false,true,0,false,false,true,false>(w,local,out,
             3072,rows,864,n,blockIdx.x*16,0,threadIdx.x,buf);
}
template<int W,bool V,bool FOUR=false,bool SPREAD=false>
__global__ void __launch_bounds__((32*W),2) helper_loop(const uint4* src,uint4* local,const uint8_t* w,float* out,int n,int rows){
    auto g=cooperative_groups::this_grid();
    __shared__ float buf[FOUR ? 64*W : 8*16*(W+1)];
    int tid=threadIdx.x;
    if constexpr(SPREAD) {
        // With <=4 rows there are <=27 512-byte chunks. Spread them among SMs before the grid fence.
        if(tid<32)for(int i=blockIdx.x*32+tid;i<rows*216;i+=gridDim.x*32)local[i]=src[i];
    } else {
        for(int i=blockIdx.x*(32*W)+tid;i<rows*216;i+=gridDim.x*(32*W))local[i]=src[i];
    }
    g.sync();
    for(int tile=blockIdx.x;tile<n/16;tile+=gridDim.x){
        mx_mmvq_stage<46,1,W,false,16,false,true,0,false,false,V,FOUR>(w,reinterpret_cast<const uint32_t*>(local),out,
             3072,rows,864,n,tile*16,0,tid,buf);
        __syncthreads();
    }
}
// Persistent CTAs replay only the accepted prefix of each independent layer.
// The state and history tasks have no cross-layer dependencies.
__global__ void __launch_bounds__(256) replay(const float* in,const float* conv,const float* ab,
                                              float* gs,float* history,int layers,int kept){
    constexpr int C=16896, S=24*64*128, tiles=192, hist=66;
    for(int job=blockIdx.x;job<layers*(tiles+hist);job+=gridDim.x){
        int l=job/(tiles+hist),b=job%(tiles+hist);
        if(b<tiles){
            float* layer=gs+(size_t)l*S;
            scan_rows<3,8>(b,conv+(size_t)l*kRows*C,ab+(size_t)l*kRows*96,96,layer,layer,kept,24,nullptr);
        }else{
            int c=(b-tiles)*256+threadIdx.x;
            float* dst=history+l*3*C+c;
            const float* src=in+l*kRows*C+c;
            float x[3];
#pragma unroll
            for(int i=0;i<3;i++){int j=kept-3+i;x[i]=j<0?dst[(3+j)*C]:src[j*C];}
#pragma unroll
            for(int i=0;i<3;i++)dst[i*C]=x[i];
        }
    }
}
}
void four_grid(const void* w,const void* q,float* y,int n,int ld,int rows,cudaStream_t st,int mode) {
    static thread_local bool seen=false;
    if(!seen){std::fprintf(stderr,"NS_FOUR primary rows=%d n=%d ld=%d\n",rows,n,ld);seen=true;}
    // Mode 3 uses mode 1's helper. Only G2 primary GDP splits at T=1..3 fit this reader.
    const bool reader = mode == 3 && rows >= 1 && rows <= 3 && ld == 18432 &&
        (n == 13824 || n == 15360 || (rows >= 2 && n == 14336) ||
         (rows == 2 && n == 14848) || (rows == 3 && n == 15872));
    if (reader) {
        fold::four_main_396<<<n/16,512,0,st>>>(static_cast<const uint8_t*>(w),static_cast<const uint32_t*>(q),y,ld,rows);
    } else {
        fold::four_main<<<n/16,512,0,st>>>(static_cast<const uint8_t*>(w),static_cast<const uint32_t*>(q),y,ld,rows);
    }
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_FOUR launch failed");
}
void helper_grid(const void* src,void* local,const uint8_t* w,void* dst,int n,int rows,cudaStream_t stream){
    static const int mode=[](){auto p=std::getenv("NS_VECTOR");return p?std::atoi(p):0;}();
    const int threads=mode==2?256:512;
    static const int reduced=[](){auto p=std::getenv("NS_FOUR");return p?std::atoi(p):0;}();
    const bool narrow=(reduced==2 && mode==2);
    if(narrow && (rows<1 || rows>4))throw std::runtime_error("NS_FOUR invalid width");
    auto fn=narrow?fold::helper_loop<8,true,true>:mode==2?fold::helper_loop<8,true>:mode==1?fold::helper_loop<16,true>:fold::helper_loop<16,false>;
    static const int feed=[](){
        auto p=std::getenv("NS_TILE_FEED");int value=p?std::atoi(p):0;
        std::fprintf(stderr,"NS tile feed mode=%d enabled\n",value);
        return value;
    }();
    if(feed && mode==2 && !narrow && n>0 && n%16==0 && rows>=1 && rows<=4) {
        if(feed==1 || feed==2){
            constexpr int bytes=3072/32*36;
            if(feed==1)move_rows(src,local,bytes,bytes,rows,stream);
            else {
                // Both the device pointer and its pinned host alias point at the same input.
                cudaError_t copy=cudaMemcpyAsync(local,src,(size_t)bytes*rows,cudaMemcpyDefault,stream);
                if(copy!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(copy));
            }
            fold::ready_tile<<<n/16,256,0,stream>>>(static_cast<const uint32_t*>(local),w,static_cast<float*>(dst),n,rows);
            if(auto e=cudaPeekAtLastError();e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
            return;
        }
        if(feed==3)fn=fold::helper_loop<8,true,false,true>;
    }
    static thread_local int blocks=0;
    if(!blocks){
        int dev,sm,k;
        if(cudaGetDevice(&dev)!=cudaSuccess || cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev)!=cudaSuccess ||
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&k,fn,threads,0)!=cudaSuccess || k<1)
            throw std::runtime_error("NS_GRID helper unavailable");
        blocks=sm*k;
        if(narrow)std::fprintf(stderr,"NS_FOUR helper blocks=%d\n",blocks);
        if(mode)std::fprintf(stderr,"NS_VECTOR launch=%d threads=%d blocks=%d\n",mode,threads,blocks);
        std::fprintf(stderr,"NS_HELPER active dev=%d blocks=%d sm=%d\n",dev,blocks,sm);
    }
    void* args[]={&src,&local,&w,&dst,&n,&rows};
    auto rc=cudaLaunchCooperativeKernel((const void*)fn,dim3(blocks),dim3(threads),args,0,stream);
    if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));
}
void replay_grid(const float* in,const float* conv,const float* ab,float* gs,float* hist,int layers,int kept,cudaStream_t stream){
    static thread_local bool seen=false;
    if(!seen)std::fprintf(stderr,"NS_REPLAY active layers=%d\n",layers);
    seen=true;
    fold::replay<<<336,256,0,stream>>>(in,conv,ab,gs,hist,layers,kept);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_REPLAY launch failed");
}
}

namespace basalt::models::mistral5::asym {
namespace rg {
// Router and QKV read independent activations produced together by stream_step.
// Split the persistent grid into 160 router and 96 attention blocks on the 5080.
constexpr int kLogitThreads=256;
template<int NT> __device__ __forceinline__ void gate_row(int row,const float* x,const uint16_t* gate,float* logits){

    __shared__ float red[NT * (kLogitThreads / 32)];

    const auto* weights = reinterpret_cast<const uint2*>(gate + (size_t) row * 3072);
    uint2 bits[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint2* p = weights + threadIdx.x + kLogitThreads * c;
        asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(bits[c].x), "=r"(bits[c].y) : "l"(p) : "memory");
    }


    float4 w[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint2 u = bits[c];
        w[c] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                           __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 3072);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float4 v = xv[threadIdx.x + c * kLogitThreads];
            acc = fmaf(w[c].x, v.x, acc);
            acc = fmaf(w[c].y, v.y, acc);
            acc = fmaf(w[c].z, v.z, acc);
            acc = fmaf(w[c].w, v.w, acc);
        }
        for(int i=16;i;i>>=1)acc+=__shfl_xor_sync(0xffffffffu,acc,i);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[threadIdx.x * (kLogitThreads / 32) + i];
        logits[(size_t) threadIdx.x * 512 + row] = s;
    }
}
template<int NT> __global__ void __launch_bounds__(256,2)
route_qkv(const float* x,const uint16_t* gate,float* logits,const uint8_t* w,const uint32_t* q,float* out){
    __shared__ float buf[8*16*9];
    const int id=blockIdx.x;
    if(id<160){
        for(int i=id;i<512;i+=160){gate_row<NT>(i,x,gate,logits);__syncthreads();}
    }else{
        for(int i=id-160;i<288;i+=96){
            mx_mmvq_stage<46,1,8,false,16,false,true,0>(w,q,out,3072,NT,864,4608,i*16,0,threadIdx.x,buf);
            __syncthreads();
        }
    }
}
}
void route_grid(const float* x,const uint16_t* gate,int n,float* logits,const uint8_t* w,const void* q,float* out,cudaStream_t st){
    auto k=n==4?rg::route_qkv<4>:n==3?rg::route_qkv<3>:n==2?rg::route_qkv<2>:rg::route_qkv<1>;
    k<<<256,256,0,st>>>(x,gate,logits,w,static_cast<const uint32_t*>(q),out);
    if(cudaPeekAtLastError()!=cudaSuccess)throw std::runtime_error("NS_ROUTE_GRID launch failed");
}
}
