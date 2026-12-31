#pragma once
#include "basalt/models/mistral5/kernels.hpp"
namespace basalt::models::mistral5 {
struct NsLocalPlan {
    void* q8;
    unsigned long long* ptr;
    int32_t *start, *ng, *dst, *tok;
};
void ns_dispatch(int mode, const int32_t* ids, int rows, const unsigned long long* tab, const float* x, int layer,
                 float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, NsLocalPlan plan, void* stream);
}
