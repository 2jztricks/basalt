#pragma once
namespace basalt::kernels {
namespace {
// Each half warp reads either or both 32-byte halves for 16 pairs of outputs.
// Skip loads of inactive groups, keeping the original lane and reduction
// order. The zero input still contributes a zero integer product.
__device__ __forceinline__ int sector_load(const unsigned short* p, int active) {
    int q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u16 %0, [%2]; }" : "+r"(q) : "r"(active), "l"(p));
    return q;
}

// The first eight lanes of each half warp fetch the low input pair, the
// other eight the high pair. Bits 2*i and 2*i+1 select the two source lanes
// for iteration i. Both ballots must include all lanes.
__device__ __forceinline__ unsigned sector_pair_mask(unsigned codes, int t) {
    const unsigned low = __ballot_sync(0xffffffffu, codes & 0xffffu);
    const unsigned high = __ballot_sync(0xffffffffu, codes >> 16);
    return ((t & 8) ? high : low) >> (t & 16);
}

__device__ __forceinline__ unsigned sector_pair_load(const unsigned* p, unsigned active) {
    unsigned q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u32 %0, [%2]; }" : "+r"(q) : "r"(active), "l"(p));
    return q;
}

__device__ __forceinline__ float sector_scale(uint8_t e) {
    // The resident path has already checked the [48,170] E8M0 range.
    return __uint_as_float((static_cast<unsigned>(e) - 1u) << 23);
}
template <int N, bool Paired, bool Mapped>
__device__ __forceinline__ void sector_dot(const unsigned char* __restrict__ tile, uint8_t* __restrict__ staged,
                                           const block_q8_1* __restrict__ rows, const int* __restrict__ dst,
                                           float* __restrict__ out, float* __restrict__ partial) {
    const auto* hq = reinterpret_cast<const block_q8_1*>(staged);
    const int t = threadIdx.x, j = t >> 4, r = t & 15;
    const int start = j >> 1, iq = 2 * (j & 1);
    // Only this warp consumes blocks start + 16*i. In each half warp,
    // lanes 2*i and 2*i+1 hold its two pairs of words for iteration i.
    int lo[N], hi[N];
    float scale[N];
    unsigned masks[2];
    if constexpr (Mapped && Paired) {
        unsigned any_lo = 0, any_hi = 0;
#pragma unroll
        for (int n = 0; n < N; n++) {
            const auto* x = rows + n * 128 + start + (r >> 1) * 16;
            const auto* words = reinterpret_cast<const int*>(x->qs) + iq + (r & 1);
            // The producer can run in the same dependent grid chain. Keep
            // activation reads coherent and after pdl_wait(), even under LTO.
            unsigned short d;
            asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(lo[n]) : "l"(words) : "memory");
            asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(hi[n]) : "l"(words + 4) : "memory");
            asm volatile("ld.global.cg.b16 %0, [%1];" : "=h"(d) : "l"(&x->ds) : "memory");
            scale[n] = __half2float(__ushort_as_half(d));
            any_lo |= lo[n];
            any_hi |= hi[n];
        }
        masks[0] = sector_pair_mask(any_lo, t);
        masks[1] = sector_pair_mask(any_hi, t);
    }
    const auto* base = tile + (start & 1) * 69632 + (start >> 1) * 64 + r + 32 * (blockIdx.x & 1);
    // The two adjacent halfwords feed the same eight-row tensor lane.
    const auto* blocks = tile + (start & 1) * 69632 + 4096 + (start >> 1) * 1024 + iq * 64 + 32 * (blockIdx.x & 1);
    const auto* head = reinterpret_cast<const unsigned short*>(blocks) + 2 * (r & 7) + (r >> 3);
    float s[N][2] = {};
#pragma unroll 4
    for (int i = 0; i < 8; i++) {
        const int b = i * 16 + start;
        const float w0 = sector_scale(base[512 * i]), w1 = sector_scale(base[512 * i + 16]);
        unsigned packed[4];
        if constexpr (Mapped && Paired) {
            // Fetch the adjacent halfwords for rows r and r+8 together.
            // All four reads are independent of the activation broadcasts.
            const auto* pair = reinterpret_cast<const unsigned*>(blocks) + (r & 7) + (r >> 3) * 128 + i * 2048;
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const int l = (g & 1) + (g & 2) * 2;
                const unsigned bit = 1u << (2 * i + (g & 1));
                packed[g] = sector_pair_load(pair + 16 * l, masks[g >> 1] & bit);
            }
        }
        int v[N][2] = {};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int l = (g & 1) + (g & 2) * 2;
            int a[N], any = 0;
#pragma unroll
            for (int n = 0; n < N; n++) {
                if constexpr (Mapped && Paired) {
                    a[n] = __shfl_sync(0xffffffffu, (g & 2) ? hi[n] : lo[n], 2 * i + (g & 1), 16);
                } else {
                    a[n] = reinterpret_cast<const int*>(hq[n * 128 + b].qs)[iq + l];
                    any |= a[n];
                }
            }
            const auto* wp = head + 4096 * i + 32 * l;
            int2 q;
            if constexpr (Mapped && Paired) {
                // Exchange low/high pairs between rows eight apart. Restore
                // each lane's original four bytes before nibble decoding.
                const unsigned other = __shfl_xor_sync(0xffffffffu, packed[g], 8);
                q = mx4_signed_pair(__byte_perm(packed[g], other, (r & 8) ? 0x3276 : 0x5410));
            } else if constexpr (Paired) {
                q = mx4_join(sector_load(wp, any & 65535), sector_load(wp + 256, unsigned(any) >> 16));
            } else {
                unsigned word =
                    unsigned(sector_load(wp, any & 65535)) | (unsigned(sector_load(wp + 256, unsigned(any) >> 16)) << 16);
                q = get_int_from_table_16(word, kvalues_mxfp4);
            }
#pragma unroll
            for (int n = 0; n < N; n++) {
                v[n][0] = ggml_cuda_dp4a(q.x, a[n], v[n][0]);
                v[n][1] = ggml_cuda_dp4a(q.y, a[n], v[n][1]);
            }
        }
#pragma unroll
        for (int n = 0; n < N; n++) {
            float d;
            if constexpr (Mapped && Paired) d = __shfl_sync(0xffffffffu, scale[n], 2 * i, 16);
            else d = __low2float(hq[n * 128 + b].ds);
            s[n][0] += (d * w0) * v[n][0];
            s[n][1] += (d * w1) * v[n][1];
        }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
        partial[n * 1024 + (r << 5) + (j ^ (r << 1))] = s[n][0];
        partial[n * 1024 + 512 + (r << 5) + (j ^ (r << 1))] = s[n][1];
    }
    __syncthreads();
    // Collect the warp leaders' results for one contiguous store per mapped row.
    auto* reply = reinterpret_cast<float*>(staged);
    const int warp = t >> 5, lane = t & 31;
#pragma unroll
    for (int n = 0; n < N; n++) {
        if constexpr (Mapped && Paired) {
            // Fold XOR-16 on the shared reads, then finish two sums per warp.
            // Pairing rows eight apart toggles bank bit 4 in the store swizzle.
            const int row = (warp & 8) * 2 + (warp & 7) + ((lane & 16) >> 1);
            const int p = n * 1024 + row * 32 + (r ^ ((row & 15) << 1));
            float v = partial[p] + partial[p ^ 16];
#pragma unroll
            for (int off = 8; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 16);
            if (!r) reply[n * 32 + row] = v;
        } else {
#pragma unroll
            for (int a = 0; a < 2; a++) {
                float v = warp_sum(partial[n * 1024 + a * 512 + (warp << 5) + (lane ^ (warp << 1))]);
                if (!lane) {
                    if constexpr (Mapped) reply[n * 32 + warp + 16 * a] = v;
                    else out[dst[n] * 768 + blockIdx.x * 32 + warp + 16 * a] = v;
                }
            }
        }
    }
    if constexpr (Mapped) {
        __syncthreads();
        if (warp < N) out[dst[warp] * 768 + blockIdx.x * 32 + lane] = reply[t];
    }
}
template <bool Paired, bool Mapped>
__global__ void __launch_bounds__(512, 2)
    sector_down(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ start, const int* __restrict__ ng,
                const int* __restrict__ ent, const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                float* __restrict__ out) {
    // A mapped response can have four rows referencing the same
    // expert. Visit the data once for that case, preserving row order.
    constexpr bool in_registers = Mapped && Paired;
    constexpr int batch = in_registers ? 4 : 3;
    __shared__ float partial[batch * 1024];
    // Warp-local inputs leave only the contiguous replies to stage.
    __shared__ alignas(16) uint8_t staged[batch * (in_registers ? 32 * sizeof(float) : 4608)];
    pdl_wait();
    for (int g = blockIdx.y; g < *ng; g += gridDim.y) {
        const auto* tile = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (blockIdx.x >> 1) * 139264;
        int end = start[g + 1];
        for (int e = start[g]; e < end; e += batch) {
            if (e != start[g] || g != (int)blockIdx.y) __syncthreads();
            const auto* rows = hq + 128 * e;
            if constexpr (!in_registers) {
                for (int r = threadIdx.x; r < min(end - e, batch) * 288; r += 512)
                    mxfp4_cp_async_ca_16(staged + r * 16, reinterpret_cast<const uint8_t*>(rows) + r * 16);
                mxfp4_cp_async_commit();
                mxfp4_cp_async_wait<0>();
                __syncthreads();
            }
            if (end - e == 1)
                sector_dot<1, Paired, Mapped>(tile, staged, rows, ent + e, out, partial);
            else if (end - e == 2)
                sector_dot<2, Paired, Mapped>(tile, staged, rows, ent + e, out, partial);
            else if constexpr (batch == 4) {
                if (end - e == 3)
                    sector_dot<3, Paired, Mapped>(tile, staged, rows, ent + e, out, partial);
                else
                    sector_dot<4, Paired, Mapped>(tile, staged, rows, ent + e, out, partial);
            } else sector_dot<3, Paired, Mapped>(tile, staged, rows, ent + e, out, partial);
        }
    }
}
} // namespace
} // namespace basalt::kernels
