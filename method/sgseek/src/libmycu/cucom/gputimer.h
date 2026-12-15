/* Attribute GPU time to groups of kernels, to decide what is worth * rewriting before rewriting it. * */

#ifndef __gputimer_h__
#define __gputimer_h__

#include "libutil/mybase.h"
#include "libutil/mptimer.h"

#include <cuda_runtime_api.h>

#include <map>
#include <mutex>
#include <string>

// Only at verbosity 3, because it synchronizes the stream to close each interval and so serializes what the stream
// would otherwise overlap.
class GpuTimer {
public:
    GpuTimer(cudaStream_t stream): stream_(stream), active_(3 <= VERBOSE) {
        // Drain first. Without this the opening interval absorbs whatever the caller queued and the stream had not yet
        // run, which lands on the first group and reads as its cost.
        if(active_) { cudaStreamSynchronize(stream_); timer_.Start(); }
    }

    void Mark(const char* group) {
        if(!active_) return;
        cudaStreamSynchronize(stream_);
        timer_.Stop();
        {   std::lock_guard<std::mutex> lck(Mutex());
            Totals()[group] += timer_.GetElapsedTime();
        }
        timer_.Start();
    }

    // Discard what elapsed since the last mark, for a section that belongs to no group.
    void Skip() { if(active_) timer_.Start(); }

    static void Report(const char* preamb) {
        if(VERBOSE < 3) return;
        std::lock_guard<std::mutex> lck(Mutex());
        double total = 0.0;
        for(const auto& entry: Totals()) total += entry.second;
        for(const auto& entry: Totals()) {
            char msgbuf[BUF_MAX];
            sprintf(msgbuf, "%s %-26s %8.3f s  %5.1f%%",
                preamb, entry.first.c_str(), entry.second,
                total > 0.0? 100.0 * entry.second / total: 0.0);
            MYMSG(msgbuf, 3);
        }
    }

private:
    static std::map<std::string,double>& Totals() {
        static std::map<std::string,double> totals;
        return totals;
    }
    static std::mutex& Mutex() { static std::mutex mx; return mx; }

    cudaStream_t stream_;
    const bool active_;
    MyMpTimer<> timer_;
};

#endif// __gputimer_h__
