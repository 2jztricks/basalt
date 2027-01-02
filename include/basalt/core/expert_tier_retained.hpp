#pragma once

#include <cstdint>

namespace basalt::core {

/// A peer home owns one private RAM place. Until seeded, its first eviction still copies to the
/// ordinary swap destination. RAM homes have no private place and remain the only host lookup hits.
struct RetainedHome {
    int32_t place = -1;
    bool ready = false;

    /// Called only after the peer's incoming transfer has landed. Of the two places reserved for
    /// the victim, publish the one holding its bytes and return the other to the ordinary free list.
    constexpr int32_t land(int32_t destination, int32_t& published, RetainedHome& incoming,
                           int32_t source, bool from_ram) {
        incoming = {source, from_ram};
        published = ready ? place : destination;
        const int32_t release = ready ? destination : place;
        *this = {};
        return release;
    }
};

}  // namespace basalt::core
