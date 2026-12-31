#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "iq_kernels_files.hpp"

namespace basalt::kernels {
namespace {
constexpr int coord_plane_bytes = 1671168;
struct CoordChunk {
    uint8_t* at[8];
};
template <bool Reverse> __global__ void coord_convert(const __grid_constant__ CoordChunk planes, uint8_t* dest, int* flag) {
    const int t = blockIdx.x * 256 + threadIdx.x;
    const auto* src = planes.at[blockIdx.y];
    auto* out = dest + blockIdx.y * coord_plane_bytes;
    const int r = t & 15, band = (t >> 4) & 1, k = (t >> 5) & 31, b = (t >> 10) & 127, tile = t >> 17;
    if (t < 98304) {
        const int row = t % 128, block = (t / 128) % 128, rb = t / 16384;
        const int at = ((rb * 128 + row) * 128 + block) * 17;
        if constexpr (Reverse)
            out[at] = src[t];
        else {
            const uint8_t e = src[at];
            if (unsigned(e - 48) > 122u) atomicExch(flag, 1);
            out[t] = e;
        }
    }
    const int row = 128 * tile + 64 * band + r;
    const int a = (row * 128 + b) * 17 + 1 + (k & 15);
    if constexpr (!Reverse) {
        const int shift = k < 16 ? 0 : 4;
        const auto pack = [&](int i) { return ((src[i] >> shift) & 15) | (((src[i + 34816] >> shift) & 15) << 4); };
        reinterpret_cast<uint16_t*>(out + 98304)[t] = uint16_t(pack(a) | (pack(a + 69632) << 8));
    } else if (k < 16) {
        const auto* q = src + 98304 + 2 * t;
        for (int j = 0; j < 2; j++) {
            const int pos = a + 69632 * j;
            out[pos] = uint8_t((q[j] & 15) | (q[j + 1024] << 4));
            out[pos + 34816] = uint8_t((q[j] >> 4) | (q[j + 1024] & 240));
        }
    }
}
__global__ void coord_commit(const __grid_constant__ CoordChunk planes, const uint8_t* src) {
    const int t = blockIdx.x * 256 + threadIdx.x;
    if (t < coord_plane_bytes / 16)
        reinterpret_cast<uint4*>(planes.at[blockIdx.y])[t] = reinterpret_cast<const uint4*>(src + blockIdx.y * coord_plane_bytes)[t];
}
} // namespace
bool resident_mxfp4(uint8_t* const* planes, int n, bool inverse, bool& valid) {
    valid = true;
    if (!n) return true;
    iq_files::load_modules();
    int* flag = nullptr;
    uint8_t* dest = nullptr;
    if (cudaMalloc(&flag, sizeof(int)) != cudaSuccess) return false;
    bool ok = cudaMemset(flag, 0, sizeof(int)) == cudaSuccess && cudaMalloc(&dest, 8 * coord_plane_bytes) == cudaSuccess;
    for (int base = 0; ok && base < n; base += 8) {
        CoordChunk chunk{};
        int count = n - base < 8 ? n - base : 8;
        for (int i = 0; i < count; i++) chunk.at[i] = planes[base + i];
        if (inverse)
            coord_convert<true><<<dim3(3072, count), 256>>>(chunk, dest, flag);
        else
            coord_convert<false><<<dim3(3072, count), 256>>>(chunk, dest, flag);
        ok = cudaGetLastError() == cudaSuccess;
        if (ok) coord_commit<<<dim3((coord_plane_bytes / 16 + 255) / 256, count), 256>>>(chunk, dest);
        ok = ok && cudaGetLastError() == cudaSuccess;
    }
    int failed = 0;
    ok = cudaStreamSynchronize(nullptr) == cudaSuccess && ok;
    if (ok) ok = cudaMemcpy(&failed, flag, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    valid = !failed;
    if (dest) ok = cudaFree(dest) == cudaSuccess && ok;
    return cudaFree(flag) == cudaSuccess && ok;
}
} // namespace basalt::kernels
