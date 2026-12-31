// Included by expert_tier_lookup.cpp inside basalt::core.
// Wide uses layer-local logical slots even when the physical arenas span layers.
bool ExpertTier::configure_swaps(int target_layers, std::string& err) {
    if (swap_.layers || peers_.size() != 1 || !homes_.peer || tier_failed_ || frozen()) return true;
    if (!expert_swap::stage && !expert_swap::cost && !expert_swap::count) return true;
    swap_.layers = target_layers;
    swap_.count = expert_swap::count;
    swap_.cost = expert_swap::cost;
    bool uniform = !homes_.file && !homes_.main && !lead_on_ && !peer_compact_ && !split_.on() &&
                   !direct_vram_ssd_ && target_layers > 0 && target_layers <= n_layers_;
    for (int l = 0; uniform && l < target_layers; ++l)
        uniform = !has_per_expert(l) && !has_place_off(l) && cuda_pinned(l) &&
                  s_.layers[l].blob_bytes == s_.layers[0].blob_bytes;
    if (expert_swap::stage && !uniform)
        basalt::log::warn(s_.area.c_str(), "NS_SWAP_STAGE requires uniform RAM copies and one plain peer");
    swap_.stage = uniform ? expert_swap::stage : 0;
    if (swap_.count || swap_.stage) swap_.flight.assign(res_.size(), 0);
    if (!swap_.stage) return true;

    // Exclusive peer homes must first land in real pinned RAM. Never fall back to pack
    // bytes here, as the resident MXFP4 planes may already have been rearranged.
    auto& peer = *peers_.front();
    const auto bytes = s_.layers[0].blob_bytes;
    for (int n = 0; n < swap_.stage; ++n) {
        const auto [l, s] = cold_swap(true);
        if (s < 0) break;
        const int e = peer_owner_[s];
        const size_t idx = (size_t) l * n_expert_ + e;
        const int slot = peer.residency()[idx], place = take_place(l, bytes);
        if (slot < 0 || place < 0 || !peer.slot_out(slot, place_ptr(l, place), 0, bytes) || !peer.read_wait(err)) {
            if (err.empty()) err = "expert swap could not preserve the cold peer home";
            tier_failed_ = true;
            return false;
        }
        ram_idx_[idx] = place;
        peer.admit(l, e, -1);
        peer_owner_[s] = -1;
        swap_.peer_free.push_back(slot);
    }
    reserve_main_swaps();
    basalt::log::info(s_.area.c_str(), "NS_SWAP_STAGE=%d reserved main=%zu peer=%zu cost=%d count=%d",
                      swap_.stage, swap_.main_free.size(), swap_.peer_free.size(), swap_.cost, swap_.count);
    return true;
}

std::pair<int, int> ExpertTier::cold_swap(bool peer) const {
    // At startup use the tail of the router profile to break equal heat/age.
    int layer = -1, slot = -1;
    std::tuple<int, uint64_t, int> best;
    for (int l = 0; l < swap_.layers; ++l) {
        if (peer && free_places_[l].empty()) continue;
        const size_t base = (size_t) l * n_expert_;
        for (int r = n_expert_ - 1; r >= 0; --r) {
            const int e = ranked(l, r);
            const size_t idx = base + e;
            int s = res_[idx];
            if (peer) {
                if (peers_[0]->residency()[idx] < 0 || pinned(l, e)) continue;
                // This is the initial direct map, before the first rotation.
                s = peers_[0]->residency()[idx];
                if ((size_t) s >= peer_owner_.size() || peer_owner_[s] != e) continue;
            } else if (s < 0 || s >= base_slots() || busy_[s] || !pinned(l, e) || owner_[s] != e) continue;
            const auto key = std::make_tuple(looks_.empty() ? 0 : (int) looks_[idx], stamp_[idx], -r);
            if (slot < 0 || key < best) { best = key; layer = l; slot = s; }
        }
    }
    return {layer, slot};
}

void ExpertTier::reserve_main_swaps() {
    if (!swap_.stage || swap_.reserved || tier_failed_ || !base_slots() || has_deferred_restore()) return;
    if (swap_.map.empty()) {
        swap_.map.resize((size_t) base_slots());
        std::iota(swap_.map.begin(), swap_.map.end(), 0);
    }
    for (int n = 0; n < swap_.stage; ++n) {
        const auto [l, s] = cold_swap(false);
        if (s < 0) break;
        res_[(size_t) l * n_expert_ + owner_[s]] = -1;
        owner_[s] = -1;
        busy_[s] = 1;
        swap_.main_free.push_back(s);
    }
    swap_.reserved = true;
}

// keep_hottest has already moved the survivors to logical prefixes, on copy_stream_.
// Move only survivors whose backing crosses the loan boundary. All other tail
// mappings become identity again, so any partial grow is safe in depth order.
void ExpertTier::compact_swaps(const std::vector<int64_t>& keep) {
    auto& map = swap_.map;
    if (map.empty()) return;
    std::vector<uint8_t> live(map.size());
    for (int l = 0; l < n_layers_; ++l)
        std::fill_n(live.begin() + base_lo_[l], keep[l], 1);
    std::vector<int32_t> holes;
    for (size_t s = 0; s < map.size(); ++s)
        if (!live[s] && live[map[s]]) holes.push_back((int32_t) s);
    for (size_t s = 0; s < map.size(); ++s) {
        if (!live[s] || live[map[s]]) continue;
        const int dst = holes.back();
        holes.pop_back();
        if (owner_[s] >= 0 && cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr((int32_t) s),
                s_.layers[0].blob_bytes, cudaMemcpyDeviceToDevice, copy_stream_) != cudaSuccess)
            tier_failed_ = true;
        map[s] = map[dst];
    }
    for (size_t s = 0; s < map.size(); ++s)
        if (!live[s]) map[s] = (int32_t) s;
    ++backing_epoch_;
}

void ExpertTier::time_swap(int card, int& timer, bool start) {
    if (!swap_.cost) return;
    OnDevice on(card ? peers_[0]->device() : device_);
    if (!on.ok()) { tier_failed_ = true; return; }
    auto& v = swap_.timers[card];
    if (start) {
        timer = 0;
        while ((size_t) timer < v.size() && v[timer].used) ++timer;
        if ((size_t) timer == v.size()) {
            auto& t = v.emplace_back();
            if (cudaEventCreate(&t.start) != cudaSuccess || cudaEventCreate(&t.end) != cudaSuccess) {
                tier_failed_ = true;
                return;
            }
        }
        v[timer].used = true;
    }
    if (timer >= 0 && cudaEventRecord(start ? v[timer].start : v[timer].end,
            card ? peers_[0]->refill_stream() : copy_stream_) != cudaSuccess) tier_failed_ = true;
}

void ExpertTier::close_swap_clocks() {
    for (int card = 0; card < 2; ++card) {
        if (swap_.timers[card].empty()) continue;
        OnDevice on(card ? peers_[0]->device() : device_);
        for (const auto& t : swap_.timers[card]) {
            if (t.start) cudaEventDestroy(t.start);
            if (t.end) cudaEventDestroy(t.end);
        }
    }
}

void ExpertTier::finish_swap(int card, int layer, int in, int out, int timer) {
    if (timer >= 0) {
        auto& t = swap_.timers[card][timer];
        OnDevice on(card ? peers_[0]->device() : device_);
        float ms = 0;
        if (on.ok() && cudaEventElapsedTime(&ms, t.start, t.end) == cudaSuccess && ms > 0) {
            double& avg = swap_.ms[card];
            avg = avg > 0 ? 0.75 * avg + 0.25 * ms : ms;
        }
        t.used = false;
    }
    if (!swap_.flight.empty()) {
        const size_t b = (size_t) layer * n_expert_;
        swap_.flight[b + in] = 0;
        if (out >= 0) swap_.flight[b + out] = 0;
        ++swap_.landed[card];
    }
}

void ExpertTier::finish_swap_window() {
    auto& s = swap_;
    if (!s.count || ++s.windows % 256) return;
    basalt::log::info(s_.area.c_str(),
        "NS_SWAP_COUNT windows=%llu asks=%llu pending_in=%llu/%llu pending_out=%llu/%llu landed=%llu/%llu "
        "full=%llu/%llu h2d_ms=%.4f/%.4f",
        (unsigned long long) s.windows, (unsigned long long) s.asks,
        (unsigned long long) s.in[0], (unsigned long long) s.in[1],
        (unsigned long long) s.out[0], (unsigned long long) s.out[1],
        (unsigned long long) s.landed[0], (unsigned long long) s.landed[1],
        (unsigned long long) s.full[0], (unsigned long long) s.full[1], s.ms[0], s.ms[1]);
}
