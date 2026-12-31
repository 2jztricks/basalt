// src/models/mistral5/experts_learn.hpp - layer-by-layer learn, refill fence and promotion-drain ordering for TierExperts,
// and the order it computes a visit's jobs in.
//
// Factored out of experts.cpp so CPU tests can pin merge-event fencing, final async-read completion, failure
// handling (including a failed last-layer read before promotions drain) and late experts without a CUDA device.
#pragma once

#include <algorithm>
#include <string>
#include <utility>

namespace basalt::models::mistral5 {

// Runs the pending window's per-layer lookups/promotions. When file-backed refills are active (`refill`), each layer
// with choices waits for its merge group (`wait_merge`) before its lookup and promotions can change the layer's RAM
// slots in place, and any trailing async file read completes (`await_reads`) before returning.
template <class HasLayer, class SyncMerge, class LearnLayer, class AwaitReads>
bool learn_layers_ordered(int learn_layers, int layers_per_event, bool refill, bool wait_merge, HasLayer&& has_layer,
                          SyncMerge&& sync_merge, LearnLayer&& learn_layer, AwaitReads&& await_reads, std::string& err) {
    int synced_group = -1;
    for (int l = 0; l < learn_layers; ++l) {
        if (!has_layer(l)) continue;
        if (refill && wait_merge) {
            const int group = l / layers_per_event;
            if (group != synced_group) {
                if (!sync_merge(group, err)) return false;
                synced_group = group;
            }
        }
        if (!learn_layer(l, err)) return false;
    }
    if (refill && !await_reads(err)) return false;
    return true;
}

// A group of writes normally waits on its own merge. Staged evictions may start inside a group
// and must wait for the last merge. Each nonempty range is issued only at its first layer.
struct CopyRange {
    int end, event;
};

inline CopyRange copy_range(int layer, int group, int layers, int per_event, int first_staged) {
    if (layer == first_staged) return {layers, (layers - 1) / per_event};
    if (layer > first_staged || layer != group * per_event) return {layer, group};
    return {std::min({layer + per_event, first_staged, layers}), group};
}

// Runs `learn_fn` (which awaits all file-backed reads when active) and drains queued promotions via `issue_after` only
// if it succeeds. Any failure latches via `fail_fn` and skips draining promotions.
template <class LearnFn, class IssueAfterFn, class FailFn>
bool learn_and_issue_ordered(int learn_layers, int layers_per_event, LearnFn&& learn_fn, IssueAfterFn&& issue_after,
                             FailFn&& fail_fn) {
    std::string err;
    if (!learn_fn(err)) {
        fail_fn(err);
        return false;
    }
    for (int l = 0; l < learn_layers; ++l) issue_after(l, l / layers_per_event);
    return true;
}

// Restrict the peer experiment to short target windows with resident sector weights.
// A short window has at most 40 pairs and cannot split an expert across jobs.
constexpr bool heavy_peer_queue(int rows, int jobs, int layer, bool sectors) {
    return jobs >= 5 && rows >= 2 && rows <= 4 && layer >= 0 && layer < 28 && sectors;
}

// Publish long jobs first. Keep ties in router order and carry each job's ordered inputs and destinations together.
template <class Job>
bool heavy_first(Job* jobs, int n) {
    bool changed = false;
    for (int i = 1; i < n; ++i) {
        if (jobs[i - 1].nt >= jobs[i].nt) continue;
        const Job job = jobs[i];
        int j = i;
        do {
            jobs[j] = jobs[j - 1];
            --j;
        } while (j > 0 && jobs[j - 1].nt < job.nt);
        jobs[j] = job;
        changed = true;
    }
    return changed;
}

// Computes the `n` jobs of a visit: those whose experts are in RAM while the others are read, then each late expert's as
// it lands. Job i needs entry job_miss[i] of the visit's experts, which `reading` marks while it is read. `blob_of(entry)`
// is asked for an expert's bytes once they are there, `compute(jobs, n)` runs jobs side by side, and `next_landed()` waits
// for more and leaves in `landed` only those (ExpertTier::next_landed). False when one could not be read.
template <class Job, class BlobOf, class Compute, class NextLanded>
bool compute_as_landed(Job* jobs, int* job_miss, int n, const bool* reading, bool* landed, int n_miss, BlobOf&& blob_of,
                       Compute&& compute, NextLanded&& next_landed) {
    for (int m = 0; m < n_miss; ++m) landed[m] = !reading[m];
    int more = 0;
    do {
        int ready = 0;   // the jobs whose experts have just landed go to the front
        for (int i = 0; i < n; ++i) {
            if (!landed[job_miss[i]]) continue;
            jobs[i].blob = blob_of(job_miss[i]);
            std::swap(jobs[i], jobs[ready]);
            std::swap(job_miss[i], job_miss[ready++]);
        }
        if (ready > 0) compute(jobs, ready);
        more = next_landed();
    } while (more > 0);
    return more == 0;
}

}  // namespace basalt::models::mistral5
