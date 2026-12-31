// Compare the mapped and staged inputs of the same share, including rows left to other tiers.
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BASALT_NANO_R86
extern thread_local int ns_peer_mask;
#endif

namespace {
constexpr int width = 768, hidden = 4096, used = 10, limit = 16;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Mapped {
    float* data = nullptr;
    explicit Mapped(size_t count) {
        check(cudaHostAlloc((void**) &data, count * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess,
              "allocate mapped rows");
    }
    ~Mapped() { cudaFreeHost(data); }
};

void run(int device) {
    using basalt::core::PeerExperts;
    namespace k = basalt::kernels;
    std::string err;
    constexpr int type = GGML_TYPE_MXFP4;
    k::cpu::NativeFmt fmt;
    check(k::cpu::native_fmt(type, type, width, hidden, fmt, err), err);
    k::cpu::native_fmt_gateless(fmt, 16.f);
    auto layout = k::native_expert_layout(type, type, width, hidden);
    k::native_expert_gateless(layout, 16.f);
    Mapped first(limit * width), second(limit * width), out(limit * used * width);
    PeerExperts::set_capacity(limit * used);
    PeerExperts peer;
    peer.set_lead_quantizer(true);
    check(peer.open_plain(device, 1, used, width, hidden, nullptr, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) fmt.bytes), err), err);
    std::mt19937 rng(31);
    std::vector<uint8_t> blob(fmt.bytes);
    for (int e = 0; e < 2; ++e) {
        // MXFP4 blocks with small finite scales and random codes.
        for (size_t i = 0; i < blob.size(); ++i) blob[i] = i % 17 == 0 ? 120 : (uint8_t) rng();
        peer.admit(0, e, e);
        peer.slot_in(e, blob.data(), 0, blob.size());
        check(peer.read_wait(err), err);
    }
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int rows : {1, 4, limit, 2, 3, 1}) {
        float* input = rows % 2 ? first.data : second.data;
        for (int i = 0; i < rows * width; ++i) input[i] = dist(rng);
        std::vector<int32_t> ids(rows * used), kind(rows * used);
        for (int i = 0; i < rows * used; ++i) {
            ids[i] = (i + i / used + rows) % used;
            kind[i] = ids[i] < 2 ? 2 : 0;
        }
        const int n = rows * used * width;
        auto launch = [&](bool mapped) {
            std::fill_n(out.data, n, -1.f);
            check(peer.launch_layout(0, layout, input, ids.data(), rows, used, kind.data(), err, out.data, mapped), err);
            check(peer.finish(nullptr, err), err);
        };
        // Launch mapped first so a stale plan or Q8 buffer cannot pass by reusing the reference.
        launch(true);
        std::vector<float> mapped_rows(out.data, out.data + n);
        launch(false);
        check(std::memcmp(out.data, mapped_rows.data(), n * sizeof(float)) == 0, "mapped input changed a row");
        for (int i = 0; i < rows * used; ++i) {
            const float* p = out.data + i * width;
            const bool untouched = std::all_of(p, p + width, [](float v) { return v == -1.f; });
            check(untouched == (kind[i] == 0), "wrong scatter destination");
            check(std::all_of(p, p + width, [](float v) { return std::isfinite(v); }), "non-finite output");
        }
    }
#ifdef BASALT_NANO_R86
    // Uniform positive codes and scales are invariant under the sector permutation.
    // The supplied zero Q8 row deliberately disagrees with the positive float row.
    layout.down_sectors = true;
    std::fill(blob.begin(), blob.end(), uint8_t{0x77});
    peer.slot_in(0, blob.data(), 0, blob.size());
    check(peer.read_wait(err), err);
    std::fill_n(first.data, width, 1.f);
    std::memset(first.data + width, 0, width / 32 * 36);
    int32_t ids[used]{}, kind[used]{};
    kind[3] = 2;
    const auto sector = [&](int mask, bool mapped) {
        std::fill_n(out.data, used * width, -1.f);
        ns_peer_mask = mask;
        check(peer.launch_layout(0, layout, first.data, ids, 1, used, kind, err, out.data, mapped), err);
        ns_peer_mask = 0;
        check(peer.finish(nullptr, err), err);
        for (int i = 0; i < used * width; ++i) {
            if (i / width != 3) check(out.data[i] == -1.f, "sector scatter changed an unowned row");
            else if (mask & 1) check(out.data[i] == 0.f, "packed input was requantized");
            else check(std::isfinite(out.data[i]) && out.data[i] > 0.f, "missing sector output");
        }
    };
    sector(0, false);
    std::vector<float> staged(out.data, out.data + used * width);
    for (int mask : {1, 2, 3}) {
        sector(mask, true);
        if (mask == 2)
            check(std::memcmp(out.data, staged.data(), staged.size() * sizeof(float)) == 0, "coalesced output changed");
    }
#endif
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 77;
    for (int d = count - 1; d >= 0; --d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess ||
            !basalt::core::cuda_cc_peer_compiled(prop.major, prop.minor)) continue;
        try {
            run(d);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "peer_mapped_input_test: %s\n", e.what());
            return 1;
        }
    }
    return 77;
}
