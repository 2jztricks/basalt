// Extra hysteresis for occupied slots in a two-card tier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::core::promo_heat {

constexpr unsigned parse_pct(const char* text) noexcept {
    unsigned value = 0;
    if (!text) return 0;
    for (; *text; ++text) {
        if (*text < '0' || *text > '9') return 0;
        value = value * 10u + static_cast<unsigned>(*text - '0');
        if (value > 100) return 0;
    }
    return value;
}

#ifdef BASALT_NANO_R86
inline const unsigned percent = parse_pct(std::getenv("NS_PROMO_PCT"));
#else
inline constexpr unsigned percent = 0;
#endif

inline unsigned for_slot(int32_t owner, std::size_t peers) noexcept {
    return owner >= 0 && peers == 1 ? percent : 0;
}

// Keep the inclusive additive floor. The relative test is strict, including exact ties.
constexpr bool admits(uint16_t incoming, uint16_t resident, int margin, unsigned pct) noexcept {
    return static_cast<int>(incoming) - resident >= margin &&
           (pct == 0 || 100u * incoming > (100u + pct) * resident);
}

}  // namespace basalt::core::promo_heat
