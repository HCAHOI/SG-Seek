/* The scan gate (ScanGate.h): a flag and a condition variable. * */
#include "ScanGate.h"

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace {
std::mutex gate;
std::condition_variable opened;
bool gateclosed = false;
}// namespace

void ScanGate(bool closed)
{
    {   std::lock_guard<std::mutex> lock(gate);
        gateclosed = closed;
    }
    if(!closed) opened.notify_all();
}

double AwaitScanGate()
{
    const auto began = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(gate);
    opened.wait(lock, []() { return !gateclosed; });
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
}
