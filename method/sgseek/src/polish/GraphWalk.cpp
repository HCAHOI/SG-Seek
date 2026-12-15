/* --graph-walk's search graph, mapped from the directory run.py writes * (GraphWalk.h). * */
#include "GraphWalk.h"

#include <cstdint>
#include <cstring>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fstream>

#include "prefilter/Letters.h"
#include "libutil/hostledger.h"
#include "libgenp/gproc/HitsTable.h"

namespace {

// A .npy file mapped rather than read (--graph-walk's graph). head holds the dtype and shape, no data.
struct MappedNpy {
    Npy head;
    const char* data = nullptr;
    void* base = MAP_FAILED;
    size_t length = 0;
    MappedNpy() = default;
    MappedNpy(const MappedNpy&) = delete;
    MappedNpy& operator=(const MappedNpy&) = delete;
    ~MappedNpy() { if(base != MAP_FAILED) munmap(base, length); }
    bool Open(const std::string& path, std::string* reason) {
        const int fd = open(path.c_str(), O_RDONLY);
        if(fd < 0) { *reason = "cannot read " + path; return false; }
        struct stat st;
        if(fstat(fd, &st) != 0 || st.st_size < 12) { close(fd); *reason = path + " is not a .npy file"; return false; }
        length = (size_t)st.st_size;
        base = mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if(base == MAP_FAILED) { *reason = "cannot map " + path; return false; }
        const char* bytes = static_cast<const char*>(base);
        if(memcmp(bytes, "\x93NUMPY", 6) != 0) { *reason = path + " is not a .npy file"; return false; }
        size_t hlen = 0, at = 0;
        if(bytes[6] == 1) { uint16_t h; memcpy(&h, bytes + 8, 2); hlen = h; at = 10; }
        else { uint32_t h; memcpy(&h, bytes + 8, 4); hlen = h; at = 12; }
        if(length < at + hlen) { *reason = path + ": short header"; return false; }
        size_t itemsize = 0;
        if(!NpyHeader(std::string(bytes + at, hlen), path, head, itemsize, reason)) return false;
        data = bytes + at + hlen;
        if(length - at - hlen < head.count() * itemsize) { *reason = path + ": short file"; return false; }
        return true;
    }
    template<typename T> const T* As() const { return reinterpret_cast<const T*>(data); }
};

}// namespace

bool LoadWalkGraph(const std::string& dir, const std::string& keys, WalkGraph& graph, std::string* reason)
{
    HostLedger::Scope loading("tmbeam-graph-load");
    std::string why;
    MappedNpy ptr, dst, key;
    if(!ptr.Open(dir + "/ptr.npy", &why) || !dst.Open(dir + "/dst.npy", &why) || !key.Open(keys, &why)) { *reason = why; return false; }
    const size_t nodes = key.head.count();
    if(ptr.head.descr != "<i8" || dst.head.descr != "<i4" || key.head.descr != "<i8" || ptr.head.count() != nodes + 1) {
        *reason = "--graph-walk's graph: ptr int64 of nodes + 1, dst int32, the keys int64 of nodes"; return false;
    }
    graph.ptr.assign(ptr.As<int64_t>(), ptr.As<int64_t>() + nodes + 1);
    graph.dst.assign(dst.As<int32_t>(), dst.As<int32_t>() + dst.head.count());
    graph.keyof.assign(key.As<int64_t>(), key.As<int64_t>() + nodes);
    if(graph.ptr.front() != 0 || (size_t)graph.ptr.back() != graph.dst.size()) { *reason = "--graph-walk's graph: ptr does not span dst"; return false; }
    for(int32_t d: graph.dst) if(d < 0 || (size_t)d >= nodes) { *reason = "--graph-walk's graph names a node past its " + std::to_string(nodes); return false; }
    graph.Index();
    return true;
}

bool LoadGradedEdges(const std::string& dir, GradedEdges& edges, std::string* reason)
{
    HostLedger::Scope loading("graded-edges-load");
    std::string why;
    MappedNpy ptr, dst, w;
    if(!ptr.Open(dir + "/ptr.npy", &why) || !dst.Open(dir + "/dst.npy", &why) || !w.Open(dir + "/w.npy", &why)) { *reason = why; return false; }
    if(ptr.head.descr != "<i8" || dst.head.descr != "<i4" || w.head.descr != "<f4" || w.head.count() != dst.head.count()) {
        *reason = dir + ": ptr int64, dst int32 and w float32, one w per dst"; return false;
    }
    std::ifstream names(dir + "/names.txt");
    if(!names) { *reason = "cannot read " + dir + "/names.txt"; return false; }
    edges.id.clear();
    std::string line;
    for(int32_t i = 0; std::getline(names, line); i++) edges.id.emplace(line, i);
    const size_t nodes = edges.id.size();
    if(ptr.head.count() != nodes + 1) { *reason = dir + ": ptr is not one longer than names.txt"; return false; }
    edges.ptr.assign(ptr.As<int64_t>(), ptr.As<int64_t>() + nodes + 1);
    edges.dst.assign(dst.As<int32_t>(), dst.As<int32_t>() + dst.head.count());
    edges.w.assign(w.As<float>(), w.As<float>() + w.head.count());
    if(edges.ptr.front() != 0 || (size_t)edges.ptr.back() != edges.dst.size()) { *reason = dir + ": ptr does not span dst"; return false; }
    for(int32_t d: edges.dst) if(d < 0 || (size_t)d >= nodes) { *reason = dir + ": an edge past the nodes"; return false; }
    return true;
}

bool LoadEdgeKinds(const std::string& dir, WalkGraph& graph, std::string* reason)
{
    std::string why;
    MappedNpy kinds;
    if(!kinds.Open(dir + "/aligned.npy", &why)) { *reason = why + " (scripts/edge_kinds.py <index>)"; return false; }
    if(kinds.head.descr != "|u1" || kinds.head.count() != graph.dst.size()) {
        *reason = dir + "/aligned.npy: uint8, one per edge (" + std::to_string(graph.dst.size()) + ")"; return false;
    }
    graph.aligned.assign(kinds.As<uint8_t>(), kinds.As<uint8_t>() + graph.dst.size());
    return true;
}
