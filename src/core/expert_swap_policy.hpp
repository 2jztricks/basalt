#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::core::expert_swap {

inline int setting(const char* key, char top) {
    const char* p = std::getenv(key);
    return p && p[0] >= '0' && p[0] <= top && !p[1] ? p[0] - '0' : 0;
}
inline const int stage = setting("NS_SWAP_STAGE", '4');
inline const bool cost = setting("NS_SWAP_COST", '1') != 0;
inline const bool count = setting("NS_SWAP_COUNT", '1') != 0;

// 7catdev tp_limits.hpp. Empty slots have already won before comparing victims.
inline bool choose_peer(uint16_t h0, uint64_t t0, size_t q0, double ms0,
                        uint16_t h1, uint64_t t1, size_t q1, double ms1) {
    if (h0 != h1) return h1 < h0;
    if (ms0 > 0 && ms1 > 0) {
        const double a = (q0 + 1) * ms0, b = (q1 + 1) * ms1;
        if (a < 0.85 * b) return false;
        if (b < 0.85 * a) return true;
    }
    return t1 != t0 ? t1 < t0 : q1 < q0;
}

}  // namespace basalt::core::expert_swap
