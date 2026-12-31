// Compare the actual G2 primary launchers, including the selected CUDA graph node.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5::asym {
void four_grid(const void*,const void*,float*,int,int,int,cudaStream_t,int);
}

namespace {
constexpr int K = 3072, LD = 18432, MaxN = 16384, RB = K / 128 * 132, Q = K / 32 * 9;
constexpr int guard = 32, words = guard + 4 * LD + guard;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

double fp(uint32_t bits, int fraction, int bias) {
    const unsigned sign = (bias + 1) << (fraction + 1);
    const int exponent = (bits & (sign - 1)) >> fraction;
    const int leading = 1 << fraction;
    const double m = (bits & (leading - 1)) + (exponent ? leading : 0);
    return std::ldexp((bits & sign) ? -m : m, std::max(exponent, 1) - bias - fraction);
}

// Dequantize independently of CUDA. The same four tokens visit every eligible position.
void reference(const std::vector<uint8_t>& w, const std::vector<uint32_t>& q,
               std::vector<double>& ref, std::vector<double>& bound) {
    double code[256];
    for (int i = 0; i < 256; ++i) code[i] = fp(i, 3, 7);
    std::vector<double> x(4 * K);
    for (int c = 0; c < 4; ++c) {
        for (int u = 0; u < K / 32; ++u) {
            const auto* a = q.data() + c * Q + 9 * u;
            const double scale = fp(a[0] & 65535u, 10, 15);
            for (int j = 0; j < 32; ++j) {
                const int b = (a[1 + j / 4] >> (8 * (j % 4))) & 255;
                x[c * K + 32 * u + j] = scale * (b < 128 ? b : b - 256);
            }
        }
    }
    for (int r = 0; r < MaxN; ++r) {
        double sum[4] = {}, mag[4] = {};
        for (int u = 0; u < K / 32; ++u) {
            const auto* block = w.data() + r * RB + (u / 4) * 132;
            const double scale = std::ldexp(1.0, int(block[u % 4]) - 127);
            for (int j = 0; j < 32; ++j) {
                const double a = scale * code[block[4 + (u % 4) * 32 + j]];
                for (int c = 0; c < 4; ++c) {
                    const double v = a * x[c * K + 32 * u + j];
                    sum[c] += v;
                    mag[c] += std::abs(v);
                }
            }
        }
        for (int c = 0; c < 4; ++c) {
            ref[c * MaxN + r] = sum[c];
            bound[c * MaxN + r] = mag[c];
        }
    }
}

using Output = std::vector<uint32_t>;
void* run(const uint8_t* w, const uint32_t* q, float* y, int n, int t, cudaStream_t st,
          int mode, Output& result) {
    check(cudaMemsetAsync(y, 0xff, words * sizeof(float), st));
    check(cudaStreamSynchronize(st));
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    basalt::models::mistral5::asym::four_grid(w, q, y + guard, n, LD, t, st, mode);
    check(cudaStreamEndCapture(st, &graph));
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    require(count == 1, "expected exactly one kernel");
    cudaGraphNode_t node;
    check(cudaGraphGetNodes(graph, &node, &count));
    cudaKernelNodeParams params{};
    check(cudaGraphKernelNodeGetParams(node, &params));
    require(params.func && params.gridDim.x == unsigned(n / 16) && params.blockDim.x == 512,
            "unexpected launch geometry");
    cudaGraphExec_t executable;
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, st));
    check(cudaStreamSynchronize(st));
    check(cudaMemcpy(result.data(), y, words * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    return params.func;
}

void parity(cudaStream_t st, bool exact) {
    std::mt19937 rng(exact ? 396 : 397);
    std::vector<uint8_t> weights(MaxN * RB);
    std::vector<uint32_t> tokens(4 * Q);
    // Exact fixture has integer dot terms in units of 1/8 and absolute sum below 2^24 units.
    constexpr uint8_t small[] = {0, 0x30, 0x38, 0x40};
    for (size_t i = 0; i < weights.size(); ++i) {
        if (i % 132 < 4) weights[i] = exact ? 126 + rng() % 2 : 120 + rng() % 15;
        else {
            const unsigned sign = rng() & 128u;
            weights[i] = uint8_t(sign | (exact ? small[rng() % 4] : rng() % 127));
        }
    }
    constexpr uint32_t scales[] = {0, 0x3800, 0x3c00, 0x4000, 1, 0x7bff, 0x8000, 0x3555};
    for (int i = 0; i < 4 * Q; ++i) {
        uint32_t v = rng();
        if (i % 9 == 0) v = (v & 0xffff0000u) | scales[rng() % (exact ? 4 : 8)];
        else if (i % 9 == 1) v = 0x807fff00u;
        tokens[i] = v;
    }
    std::vector<double> ref(4 * MaxN), bound(4 * MaxN);
    reference(weights, tokens, ref, bound);
    Device<uint8_t> w(weights.size());
    Device<float> y(words);
    check(cudaMemcpy(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    Output base(words), test(words), frozen(4 * MaxN, 0xffffffffu);
    void* original = nullptr;
    void* narrow = nullptr;
    double max_abs = 0, max_rel = 0;
    struct Shape { int t, n; };
    // Width 4 first freezes all four tokens over the longest prefix for every later case.
    constexpr Shape shapes[] = {{4,16384}, {4,13824}, {4,14336}, {4,15360},
                       {1,13824}, {1,15360}, {2,13824}, {2,14336}, {2,14848}, {2,15360},
                       {3,13824}, {3,14336}, {3,15360}, {3,15872}};
    for (auto shape : shapes) {
        const int t = shape.t, n = shape.n;
        Device<uint32_t> q(t * Q);  // No extra columns for accidental reads.
        for (int shift = 0; shift < 4; ++shift) {
            for (int c = 0; c < t; ++c)
                check(cudaMemcpy(q.p + c * Q, tokens.data() + ((c + shift) % 4) * Q,
                                 Q * sizeof(uint32_t), cudaMemcpyHostToDevice));
            void* a = run(w.p, q.p, y.p, n, t, st, 1, base);
            void* b = run(w.p, q.p, y.p, n, t, st, 3, test);
            if (!original) original = a;
            if (t < 4 && !narrow) narrow = b;
            require(a == original && (t == 4 ? b == original : b != original && b == narrow),
                    "wrong kernel selected");
            if (!shift) std::printf("T=%d n=%d mode1=%p mode3=%p\n", t, n, a, b);
            for (int i = 0; i < words; ++i) {
                const int j = i - guard;
                const int c = j / LD, r = j % LD;
                if (base[i] != test[i]) {
                    std::printf("T=%d n=%d shift=%d offset=%d base=%08x test=%08x\n",
                                t, n, shift, j, unsigned(base[i]), unsigned(test[i]));
                    throw std::runtime_error("FP32 bits differ");
                }
                if (j < 0 || c >= t || r >= n) {
                    require(test[i] == 0xffffffffu, "output guard or helper suffix overwritten");
                    continue;
                }
                const int k = ((c + shift) % 4) * MaxN + r;
                if (t == 4 && n == MaxN && shift == 0) frozen[k] = base[i];
                require(test[i] == frozen[k], "token changed with position, width or split");
                float val;
                std::memcpy(&val, &test[i], sizeof(val));
                const double err = std::abs(double(val) - ref[k]);
                require(std::isfinite(val) && err <= (exact ? 0.0 : 1e-5 * bound[k]), "CPU mismatch");
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(1e-30, std::abs(ref[k])));
            }
        }
    }
    std::printf("exact=%d G2 max_abs=0 max_rel=0 CPU max_abs=%.9g max_rel=%.9g\n",
                int(exact), max_abs, max_rel);
}
}  // namespace

int main() try {
    int devices = 0;
    const auto rc = cudaGetDeviceCount(&devices);
    if (rc == cudaErrorNoDevice || (rc == cudaSuccess && !devices)) return 77;
    check(rc);
    check(cudaSetDevice(0));
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    parity(st, true);
    parity(st, false);
    check(cudaStreamDestroy(st));
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
