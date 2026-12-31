// src/core/expert_tier_sectors.cpp - prepare private MXFP4 planes during the model read or at attach.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "../kernels/cpu/sectors/landing.hpp"

#include <functional>
#include <memory>

namespace basalt::core {

// Each private plane has one writer, either during the load or at attach.
bool ExpertTier::init_mxfp4_sectors(int target_layers, std::string& err) {
    if (read_layout_settled_) return true;   // includes rollback to the ordinary layout
    std::function<void(int)> none;
    return plan_mxfp4(target_layers, err, nullptr, none);
}

bool ExpertTier::plan_mxfp4(int target_layers, std::string& err, core::LoadPlan* reads,
                            std::function<void(int)>& on_layer) {
    using namespace kernels::cpu::sectors;
    // A peer owns the GPU homes. Its copies can be rearranged only at attach,
    // after reads have completed and before replaceable copies are populated.
    const bool peer_planes = peers_.size() == 1 && !lead_on_ && homes_.main == 0 && !peer_compact_ &&
        homes_.peer > 0 && homes_.peer + cover_ == n_expert_ && n_expert_ == 512 && (n_layers_ == 29 || n_layers_ == 28) && target_layers == 28;
    if (peer_planes && reads) return true;
    if (target_layers < 1 || target_layers > n_layers_ || (target_layers == n_layers_ && !peer_planes) || s_.n_embd != 768 || s_.n_ff != 4096 ||
        homes_.file || (!peer_planes && (!homes_.main || homes_.peer || !peers_.empty())) || !cover_ || split_stage() || s_.shared_pool ||
        s_.diag_tier_ram >= 0 || s_.diag_tier_vram >= 0 || !fmt_at_.empty() ||
        !pool_ || pool_->active_workers() < 2 || !kernels::cpu::cpu_avx512_ok())
        return true;
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        err = "checking the resident MXFP4 device";
        return false;
    }
    if (prop.major != 12 || prop.minor != 0 || prop.sharedMemPerBlockOptin < kParity) return true;
    Placement fallback;
    auto landing = reads ? std::make_shared<Landing>((size_t) target_layers) : nullptr;
    auto& plan = landing ? landing->all : fallback;
    // Nothing is rearranged until every plane in every target layer is accounted for.
    for (int l = 0; l < target_layers; ++l) {
        const auto& f = fmt_[(size_t) l];
        if (f.down_sectors || f.sparse_down || f.bytes != 2 * kPlane || f.gu_type != GGML_TYPE_MXFP4 ||
            f.d_type != GGML_TYPE_MXFP4 || f.up_type != GGML_TYPE_MXFP4 || f.relu2_cap != 16.f ||
            f.up_off || f.up_row != 408 || f.down_off != kPlane || f.d_row != kStride || f.h_bytes != 4352 ||
            f.act_bytes != 816 || f.tail || s_.layers[(size_t) l].has_per_expert() ||
            s_.layers[(size_t) l].blob_bytes != f.bytes) return true;
        for (int e = 0; e < n_expert_; ++e) {
            const int32_t slot = res_[(size_t) l * n_expert_ + e];
            if (peer_planes) {
                auto* peer = peers_[0]->slot_ptr(l, e);
                const bool on_host = ram_idx_[size_t(l) * n_expert_ + e] >= 0;
                if ((peer != nullptr) == on_host || slot >= 0) return true;
                if (peer) plan.device.push_back(const_cast<uint8_t*>(peer) + kPlane);
                else plan.host.push_back(ram_ptr(l, e) + kPlane);
                continue;
            }
            if ((slot >= 0) == pinned(l, e)) return true;   // require exactly one private home
            auto* p = slot >= 0 ? const_cast<uint8_t*>(slot_ptr(slot)) : ram_ptr(l, e);
            if (!p) return true;
            if (slot >= 0) plan.device.push_back(p + kPlane);
            else if (landing) landing->add(l, p + kPlane);
            else plan.host.push_back(p + kPlane);
        }
    }
    if (!Placement::distinct(plan.host) || !Placement::distinct(plan.device)) return true;
    if (landing) {
        if (plan.host.size() != (size_t) target_layers * cover_ ||
            plan.device.size() != (size_t) target_layers * homes_.main) return true;
        on_layer = [this, landing](int l) { landing->landed(*pool_, l); };
        // Publish after readers join and streams synchronize, before plan_ext duplicates homes.
        reads->after_reads([this, landing, device, target_layers](std::string& why) {
            int current = -1;
            if (cudaGetDevice(&current) != cudaSuccess || current != device) {
                why = "unexpected device for the resident layout";
                return false;
            }
            const auto result = landing->finish(*pool_, kernels::resident_mxfp4);
            if (result == Landing::Result::Failed) {
                why = "incomplete MXFP4 placement during the model read";
                return false;
            }
            if (result == Landing::Result::Packed) {
                for (int l = 0; l < target_layers; ++l) fmt_[(size_t) l].down_sectors = true;
                basalt::log::info(s_.area.c_str(), "MXFP4 sectors during load in %d target layers, %zu RAM, %zu GPU homes",
                                  target_layers, landing->all.host.size(), landing->all.device.size());
            } else {
                basalt::log::info(s_.area.c_str(), "restored ordinary MXFP4 layout for extended exponent range");
            }
            read_layout_settled_ = true;
            return true;
        });
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto apply = [&](bool inverse) {
        if (!peer_planes) return plan.apply(*pool_, inverse);
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess || cudaSetDevice(peers_[0]->device()) != cudaSuccess) return false;
        const bool ok = plan.apply(*pool_, inverse);
        return cudaSetDevice(old) == cudaSuccess && ok;
    };
    if (!apply(false)) {
        err = "arranging resident MXFP4 experts";
        return false;
    }
    if (plan.rejected.load(std::memory_order_relaxed)) {
        if (!apply(true)) {
            err = "restoring resident MXFP4 experts";
            return false;
        }
        basalt::log::info(s_.area.c_str(), "restored ordinary MXFP4 layout for extended exponent range");
        return true;
    }
    for (int l = 0; l < target_layers; ++l) fmt_[(size_t) l].down_sectors = true;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info(s_.area.c_str(), "MXFP4 sectors in %d target layers, %zu RAM, %zu GPU, %.3f s",
                      target_layers, plan.host.size(), plan.device.size(), dt);
    return true;
}

}  // namespace basalt::core
