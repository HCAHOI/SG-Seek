/* Attribute the wall clock that no GPU stage accounts for, so the * 12% outside the stage timers is a breakdown
 * rather than a remainder. * */

#ifndef __hostledger_h__
#define __hostledger_h__

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define HOSTLEDGER_RANGE_PUSH(name) nvtxRangePushA(name)
#define HOSTLEDGER_RANGE_POP() nvtxRangePop()
#else
#define HOSTLEDGER_RANGE_PUSH(name) ((void)0)
#define HOSTLEDGER_RANGE_POP() ((void)0)
#endif
#include "libutil/mybase.h"
#include "libutil/mptimer.h"
#include "libutil/profile_scope.h"

#include <atomic>
#include <map>
#include <mutex>
#include <string>

struct LedgerEntry {
    double seconds = 0.0, maxseconds = 0.0;
    size_t calls = 0;
};

// CuBatch's stagemark accounts the inside of CuBatch::ProcessPairset and nothing else.
class HostLedger {
public:
    // Time the enclosing scope into a named group; group must outlive the program (a literal).
    class Scope {
    public:
        // also an NVTX range of the group's name on this thread, so a profile's timeline shows what the host did during
        // each GPU gap; nothing is recorded without a profiler attached
        Scope(const char* group): group_(group), profiling_(group) { HOSTLEDGER_RANGE_PUSH(group); timer_.Start(); }
        ~Scope() { timer_.Stop(); HostLedger::Add(group_, timer_.GetElapsedTime()); HOSTLEDGER_RANGE_POP(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        const char* const group_;
        ProfileScope profiling_;
        MyMpTimer<> timer_;
    };

    static void Add(const char* group, double seconds) {
        std::lock_guard<std::mutex> lck(Mutex());
        LedgerEntry& entry = Totals()[group];
        entry.seconds += seconds;
        if(entry.maxseconds < seconds) entry.maxseconds = seconds;
        entry.calls++;
    }

    // Start the totals again (a second round reported on its own).
    static void Reset() { std::lock_guard<std::mutex> lck(Mutex()); Totals().clear(); }

    // The pairs the launcher dispatched (the sum of its "Batch pairs" lines), read and reset by the caller between
    // rounds.
    static std::atomic<unsigned long long>& DispatchedPairs() { static std::atomic<unsigned long long> pairs{0}; return pairs; }

    // The totals as lines on the log, and the same seconds as a JSON object, group -> seconds at three decimals
    // ("since-program-start" among them: the call's start, a session's), for the call's report.
    static std::string Report(const char* preamb, int minlevel) {
        char msgbuf[BUF_MAX];
        std::string json = "{";
        std::lock_guard<std::mutex> lck(Mutex());
        auto add = [&json](const std::string& group, double seconds) {
            char number[64];
            snprintf(number, sizeof(number), "%.3f", seconds);
            json += (json.size() > 1? ", \"": "\"") + group + "\": " + number;
        };
        for(const auto& entry: Totals()) {
            // the longest single occurrence separates one startup-sized wait from a per-portion one, which are
            // different findings and want different fixes
            sprintf(msgbuf, "%s %-24s %9.3f s  %7zu calls  max %8.3f s",
                preamb, entry.first.c_str(), entry.second.seconds, entry.second.calls,
                entry.second.maxseconds);
            if(minlevel <= VERBOSE) MYMSG(msgbuf, minlevel);
            add(entry.first, entry.second.seconds);
        }
        std::chrono::duration<double> elapsed =
            std::chrono::high_resolution_clock::now() - gtSTART;
        sprintf(msgbuf, "%s %-24s %9.3f s", preamb, "since-program-start", elapsed.count());
        if(minlevel <= VERBOSE) MYMSG(msgbuf, minlevel);
        add("since-program-start", elapsed.count());
        return json + "}";
    }

private:
    static std::map<std::string,LedgerEntry>& Totals() { static std::map<std::string,LedgerEntry> totals; return totals; }
    static std::mutex& Mutex() { static std::mutex mx; return mx; }
};

#endif// __hostledger_h__
