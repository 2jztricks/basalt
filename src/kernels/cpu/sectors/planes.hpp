// Private layout for a resident 768 x 4096 MXFP4 down matrix. The pack on disk is always canonical.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <memory>
namespace basalt::kernels::cpu::sectors {
inline constexpr size_t kPlane = 1671168;
inline constexpr size_t kTile = 139264;
inline constexpr size_t kParity = kTile / 2;
inline constexpr size_t kScales = 768 * 128;
inline constexpr int kStride = 2176;
inline constexpr int kTiles = 12;
static_assert(kStride * 768 == kPlane && kTile * kTiles == kPlane);

// Per block of 128 outputs, 128 scales followed in the separate payload area by
// 32 lines of 64 bytes. One byte packs the values at rows r and r+16.
inline void restore_row(const uint8_t* plane, int row, uint8_t* dst) {
    const int rb = row / 128, sr = row % 128;
    const int byte = 32 * (sr >> 6) + 2 * (sr & 15) + ((sr >> 5) & 1);
    const int shift = (sr & 16) ? 4 : 0;
    for (int b = 0; b < 128; b++) {
        *dst++ = plane[rb * 16384 + b * 128 + sr];
        const auto* src = plane + 98304 + rb * 262144 + b * 2048 + byte;
        for (int i = 0; i < 16; i++) *dst++ = uint8_t(((src[i * 64] >> shift) & 15) | (((src[i * 64 + 1024] >> shift) & 15) << 4));
    }
}
inline void revert(uint8_t* plane) {
    auto tmp = std::make_unique<uint8_t[]>(kPlane);
    for (int r = 0; r < 768; r++) restore_row(plane, r, tmp.get() + r * kStride);
    std::memcpy(plane, tmp.get(), kPlane);
}

struct alignas(64) Plan {
    alignas(64) uint8_t x[128][32];
    uint32_t mask[128], adjust[128];
    bool valid;
};
// Only the AVX-512 translation unit contains the vector instructions.
bool arrange(uint8_t* plane);
void prepare(const uint8_t* input, Plan& plan);
void apply(const uint8_t* plane, const Plan& plan, float* dst, int lo, int hi);
} // namespace basalt::kernels::cpu::sectors
