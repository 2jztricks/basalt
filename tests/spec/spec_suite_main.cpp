#ifdef BASALT_NANO_R86
// The standalone policy tests do not link the GPU MTP producer.
// Reproduce its cold per-thread state, with probability correction disabled.
namespace basalt::spec {
thread_local float ns_prob[3], ns_orig[3];
thread_local int ns_prob_n=0, ns_prob_mode=0;
}
#endif

#include "../common/suite_main.hpp"

int run_suffix_drafter_test();
int run_controller_test();
int run_draft_policy_test();
int run_wide_copy_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("spec", {
        {"suffix_drafter", run_suffix_drafter_test},
        {"controller", run_controller_test},
        {"draft_policy", run_draft_policy_test},
        {"wide_copy", run_wide_copy_test},
    }, argc, argv);
}
