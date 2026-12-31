#pragma once
namespace basalt::kernels {
namespace {
// A half warp owns 64 outputs. Each input byte selects a 32-byte line of paired nibbles.
// Skip loads of inactive groups, keeping the original lane and reduction
// order. The zero input still contributes a zero integer product.
__device__ __forceinline__ int sector_load(const unsigned short* p, int active) {
    int q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u16 %0, [%2]; }" : "+r"(q) : "r"(active), "l"(p));
    return q;
}

__device__ __forceinline__ float sector_scale(uint8_t e) {
    // The resident path has already checked the [48,170] E8M0 range.
    return __uint_as_float((static_cast<unsigned>(e) - 1u) << 23);
}
template <int N, int B, int Unroll, bool Compact = false>
__device__ __forceinline__ void active_dot(const uint8_t* plane, const block_q8_1* x, const int* dst, float* out, float* partial,
                                           float* column = nullptr) {
    const int t = threadIdx.x, j = t >> 4, r = t & 15, start = j >> 1, iq = 2 * (j & 1);
    const int tile = blockIdx.x / B, band = blockIdx.x % B;
    const auto* powers = plane + tile * 128 * 64 * B + band * 64 + r;
    const auto* first = reinterpret_cast<const unsigned short*>(plane + 98304) + tile * 128 * 32 * B * 16 + band * 16 + r;
    float sum[N][4] = {};
#pragma unroll Unroll
    for (int i = 0; i < 8; i++) {
        const int b = 16 * i + start;
        int accum[N][4] = {};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int z = iq + (g & 1) + (g & 2) * 2;
            int a[N], mask = 0;
#pragma unroll
            for (int n = 0; n < N; n++) {
                a[n] = reinterpret_cast<const int*>(x[n * 128 + b].qs)[z];
                mask |= a[n];
            }
            const auto* p = first + ((b * 32 + 4 * z) * 16 * B);
            const unsigned h0 = sector_load(p, mask & 255), h1 = sector_load(p + 16 * B, mask & 65280);
            const unsigned h2 = sector_load(p + 32 * B, mask & 16711680), h3 = sector_load(p + 48 * B, unsigned(mask) >> 24);
            const unsigned lo = h0 | (h1 << 16), hi = h2 | (h3 << 16);
#pragma unroll
            for (int m = 0; m < 2; m++) {
                const unsigned raw = __byte_perm(lo, hi, m ? 0x7531 : 0x6420);
                const int2 q = get_int_from_table_16(raw, kvalues_mxfp4);
#pragma unroll
                for (int n = 0; n < N; n++) {
                    accum[n][2 * m] = ggml_cuda_dp4a(q.x, a[n], accum[n][2 * m]);
                    accum[n][2 * m + 1] = ggml_cuda_dp4a(q.y, a[n], accum[n][2 * m + 1]);
                }
            }
        }
#pragma unroll
        for (int o = 0; o < 4; o++) {
            const float scale = sector_scale(powers[b * 64 * B + 16 * o]);
#pragma unroll
            for (int n = 0; n < N; n++) sum[n][o] += (__low2float(x[n * 128 + b].ds) * scale) * accum[n][o];
        }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int o = 0; o < 4; o++) partial[n * 2048 + o * 512 + (r << 5) + (j ^ (r << 1))] = sum[n][o];
    }
    __syncthreads();
    const int w = t >> 5, lane = t & 31;
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int o = 0; o < 4; o++) {
            const float v = warp_sum(partial[n * 2048 + o * 512 + (w << 5) + (lane ^ (w << 1))]);
            if (!lane) {
                if constexpr (Compact)
                    column[n * 64 + w + o * 16] = v;
                else
                    out[dst[n] * 768 + blockIdx.x * 64 + w + o * 16] = v;
            }
        }
    }
    if constexpr (Compact) {
        // Reuse the now-dead input staging area after the barrier at the end of dot accumulation.
        __syncthreads();
        if (w < 2 * N) out[dst[w >> 1] * 768 + blockIdx.x * 64 + 32 * (w & 1) + lane] = column[w * 32 + lane];
    }
}
// Same grouped loop as the stock kernel. B controls adjacent output bands per coordinate.
template <int B, int U, int MinBlocks, bool Solo, bool Compact = false>
__global__ void __launch_bounds__(512, MinBlocks) coord_down(const unsigned long long* groups, const int* start, const int* ng,
                                                             const int* ent, const block_q8_1* hq, NativeExpertLayout l, float* out) {
    __shared__ float partial[2048 * (Solo ? 1 : 3)];
    __shared__ alignas(16) uint8_t staged[4608 * (Solo ? 1 : 3)];
    const auto* xs = reinterpret_cast<const block_q8_1*>(staged);
    pdl_wait();
    for (int g = blockIdx.y; g < *ng; g += gridDim.y) {
        const auto* base = reinterpret_cast<const uint8_t*>(groups[g]) + l.down_off;
        const int end = start[g + 1];
        for (int e = start[g]; e < end; e += (Solo ? 1 : 3)) {
            if (e != start[g] || g != (int)blockIdx.y) __syncthreads();
            const int n = Solo ? 1 : min(3, end - e);
            for (int r = threadIdx.x; r < n * 288; r += 512)
                mxfp4_cp_async_ca_16(staged + 16 * r, reinterpret_cast<const uint8_t*>(hq + 128 * e) + 16 * r);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if (n == 1) active_dot<1, B, U, Compact>(base, xs, ent + e, out, partial, reinterpret_cast<float*>(staged));
            if constexpr (!Solo) {
                if (n == 2) active_dot<2, B, U, Compact>(base, xs, ent + e, out, partial, reinterpret_cast<float*>(staged));
                if (n == 3) active_dot<3, B, U, Compact>(base, xs, ent + e, out, partial, reinterpret_cast<float*>(staged));
            }
        }
    }
}
} // namespace
} // namespace basalt::kernels
