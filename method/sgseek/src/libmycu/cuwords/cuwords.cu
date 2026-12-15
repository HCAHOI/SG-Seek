/* The clustering's word index on the device (see cuwords.cuh). */
#include "cuwords.cuh"
#include "cuwords_rule.cuh"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
#include <mutex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using cuwords::Shape;

namespace {

constexpr int kThreads = 256;
// Bytes an add works in a window of its chunk
constexpr long long kAddBytes = 96;
// Bytes a rank part works in a posting: the keys and their sort's second buffer (16), the runs' keys and counts (16),
// the pairs' keys and hits (16)
constexpr long long kPostingBytes = 48;
// A rank's query windows, its fresh segment and its counts beside a part
constexpr long long kRankWindowsBytes = 1LL << 30;
// Left free beside a merge's output (the reference's margin)
constexpr long long kMergeMargin = 1LL << 30;

void Check(cudaError_t e, const char* what)
{
    if(e == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("the word index: ") + what + ": " + cudaGetErrorString(e));
}

void Launched(const char* kernel) { Check(cudaGetLastError(), kernel); }

unsigned Blocks(long long n) { return (unsigned)((n + kThreads - 1) / kThreads); }

// The word index's own memory pool, one a device
cudaMemPool_t WordsPool()
{
    static std::mutex lock;
    static cudaMemPool_t pools[64] = {};
    int dev = 0;
    Check(cudaGetDevice(&dev), "cudaGetDevice");
    if(dev < 0 || dev >= 64) throw std::runtime_error("the word index: device id out of range");
    std::lock_guard<std::mutex> hold(lock);
    if(!pools[dev]) {
        cudaMemPoolProps props;
        std::memset(&props, 0, sizeof(props));
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = dev;
        Check(cudaMemPoolCreate(&pools[dev], &props), "cudaMemPoolCreate");
    }
    return pools[dev];
}

// A device array from the word index's pool, freed in its stream's order when it goes
template<typename T> class Buf {
public:
    T* p = nullptr;
    long long n = 0;
    Buf() = default;
    Buf(long long count, cudaStream_t s): n(count), s_(s)
    {
        Check(cudaMallocFromPoolAsync((void**)&p, (size_t)std::max<long long>(count, 1) * sizeof(T), WordsPool(), s),
            "cudaMallocFromPoolAsync");
    }
    ~Buf() { Free(); }
    Buf(Buf&& o) noexcept: p(o.p), n(o.n), s_(o.s_) { o.p = nullptr; o.n = 0; }
    Buf& operator=(Buf&& o) noexcept
    {
        if(this != &o) { Free(); p = o.p; n = o.n; s_ = o.s_; o.p = nullptr; o.n = 0; }
        return *this;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    void Free() { if(p) cudaFreeAsync(p, s_); p = nullptr; n = 0; }
    size_t Bytes() const { return p? (size_t)n * sizeof(T): 0; }
private:
    cudaStream_t s_ = nullptr;
};

template<typename T> Buf<T> Put(const T* host, long long count, cudaStream_t s)
{
    Buf<T> b(count, s);
    if(count > 0) Check(cudaMemcpyAsync(b.p, host, (size_t)count * sizeof(T), cudaMemcpyHostToDevice, s), "upload");
    return b;
}

template<typename T> void Get(T* host, const T* dev, long long count, cudaStream_t s)
{
    if(count > 0) Check(cudaMemcpyAsync(host, dev, (size_t)count * sizeof(T), cudaMemcpyDeviceToHost, s), "download");
    Check(cudaStreamSynchronize(s), "download");
}

// A CUB call: its scratch's size asked, allocated, then the call
template<typename F> void Cub(F call, cudaStream_t s, const char* what)
{
    size_t bytes = 0;
    Check(call(nullptr, bytes), what);
    Buf<unsigned char> temp((long long)bytes, s);
    Check(call((void*)temp.p, bytes), what);
}

int Items(long long n, const char* what)
{
    if(n > INT_MAX) throw std::runtime_error(std::string("the word index: ") + what + " exceed 2^31 items");
    return (int)n;
}

struct MaxOp {
    __host__ __device__ __forceinline__ long long operator()(const long long& a, const long long& b) const { return a < b? b: a; }
};

// A segment as the kernels read it
struct SegView {
    const long long* code;
    const int* tail;       // null: no tail
    const short* p16;      // positions, int16 or int32
    const int* p32;
    const int* sid;
    long long count;
};

// kernels

__global__ void Iota(int* out, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) out[i] = (int)i;
}

template<typename T, typename U>
__global__ void Take(const T* __restrict__ in, const int* __restrict__ perm, long long n, U* __restrict__ out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) out[i] = (U)in[perm[i]];
}

// Each window's flag: 1 when its first two letters are valid. Window w is structure row's residue w - woff[row].
template<typename T>
__global__ void WindowFlags(Shape s, const T* __restrict__ tok, const long long* __restrict__ start,
                            const long long* __restrict__ letters, const long long* __restrict__ woff, int nids,
                            long long count, int* __restrict__ flag)
{
    const long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(w >= count) return;
    const long long row = cuwords::UpperBound(woff, 0, (long long)nids + 1, w) - 1;
    long long code;
    int tail;
    flag[w] = cuwords::Window(s, tok, start[row] + (w - woff[row]) * s.step, start[row] + letters[row], code, tail)? 1: 0;
}

// The kept windows at their places, in window order: code, tail (null: none), position, row (null: none) and structure
// id (ids null: none)
template<typename T>
__global__ void WindowsKept(Shape s, const T* __restrict__ tok, const long long* __restrict__ start,
                            const long long* __restrict__ letters, const long long* __restrict__ woff, int nids,
                            long long count, const int* __restrict__ flag, const int* __restrict__ place,
                            const long long* __restrict__ ids, long long* __restrict__ code, int* __restrict__ tail,
                            int* __restrict__ pos, int* __restrict__ row, int* __restrict__ sid)
{
    const long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(w >= count || !flag[w]) return;
    const long long r = cuwords::UpperBound(woff, 0, (long long)nids + 1, w) - 1;
    const long long p = w - woff[r];
    long long c;
    int t;
    cuwords::Window(s, tok, start[r] + p * s.step, start[r] + letters[r], c, t);
    const long long i = place[w];
    code[i] = c;
    if(tail) tail[i] = t;
    pos[i] = (int)p;
    if(row) row[i] = (int)r;
    if(sid) sid[i] = (int)ids[r];
}

// Each element of one segment at its place in the merge of two: its index plus the other's elements before it, the
// older segment's first among equal (code, tail) (upper: this is the newer)
__global__ void MergePlace(SegView x, SegView o, bool upper, long long* __restrict__ mcode, int* __restrict__ mtail,
                           short* __restrict__ m16, int* __restrict__ m32, int* __restrict__ msid)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= x.count) return;
    const long long c = x.code[i];
    const int t = x.tail? x.tail[i]: 0;
    const long long at = i + cuwords::RankOf(o.code, o.tail, o.count, c, t, upper);
    mcode[at] = c;
    if(mtail) mtail[at] = t;
    if(m16) m16[at] = x.p16[i]; else m32[at] = x.p32[i];
    msid[at] = x.sid[i];
}

// Each query window's word
__global__ void Choose(Shape s, const SegView* __restrict__ segs, int nseg, const long long* __restrict__ qcode,
                       const int* __restrict__ qtail, long long nw, long long m, const long long* __restrict__ totals,
                       long long cap, long long* __restrict__ counts, signed char* __restrict__ chosen,
                       long long* __restrict__ own)
{
    const long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(w >= nw) return;
    const long long c = qcode[w], t = qtail? qtail[w]: 0;
    const int valid = cuwords::ValidLetters(s, c, t);
    const int last = counts? s.kmax: (totals? 0: valid);
    long long total[cuwords::kMaxLetters + 1];
    for(int k = 0; k <= s.kmax; k++) total[k] = 0;
    for(int g = 0; g < nseg && last >= 2; g++) {
        long long lo = 0, hi = segs[g].count;
        for(int k = 2; k <= last && lo < hi; k++) {
            cuwords::Narrow(s, segs[g].code, segs[g].tail, c, t, k, lo, hi);
            total[k] += hi - lo;
        }
    }
    if(counts)
        for(int k = 2; k <= s.kmax; k++) counts[(long long)(k - 2) * nw + w] = total[k] < cap? total[k]: cap;
    int pick = 0;
    for(int k = 2; k <= valid; k++)
        if((totals? totals[(long long)(k - 2) * nw + w]: total[k]) <= m) { pick = k; break; }
    long long mine = 0;
    if(pick && last >= pick) mine = total[pick];
    else if(pick)
        for(int g = 0; g < nseg; g++) {
            long long lo, hi;
            cuwords::Range(s, segs[g].code, segs[g].tail, segs[g].count, c, t, pick, lo, hi);
            mine += hi - lo;
        }
    chosen[w] = (signed char)pick;
    own[w] = mine;
}

// Each query row's first window (rows sorted)
__global__ void RowBounds(const int* __restrict__ qrow, long long nw, long long nq, long long* __restrict__ bounds)
{
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(q <= nq) bounds[q] = cuwords::LowerBound(qrow, 0, nw, q);
}

__global__ void PerQuery(const int* __restrict__ qrow, const long long* __restrict__ own, long long nw,
                         unsigned long long* __restrict__ perq)
{
    const long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(w < nw && own[w]) atomicAdd(perq + qrow[w], (unsigned long long)own[w]);
}

// A part's hit keys, a warp a window
__global__ void Gather(Shape s, const SegView* __restrict__ segs, int nseg, const long long* __restrict__ qcode,
                       const int* __restrict__ qtail, const int* __restrict__ qpos, const int* __restrict__ qrow,
                       const signed char* __restrict__ chosen, const long long* __restrict__ wstart, long long w0,
                       long long nwp, const long long* __restrict__ qids, const unsigned char* __restrict__ allowed,
                       long long a0, long long* __restrict__ keys)
{
    const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if(warp >= nwp) return;
    const long long w = w0 + warp;
    const int k = chosen[w];
    if(!k) return;
    const long long c = qcode[w], t = qtail? qtail[w]: 0;
    const long long qp = qpos[w], row = qrow[w];
    const long long self = qids[row];
    long long base = wstart[warp];
    for(int g0 = 0; g0 < nseg; g0 += 32) {
        const int g = g0 + lane;
        long long lo = 0, cnt = 0;
        if(g < nseg) {
            long long hi;
            cuwords::Range(s, segs[g].code, segs[g].tail, segs[g].count, c, t, k, lo, hi);
            cnt = hi - lo;
        }
        long long inc = cnt;
        for(int d = 1; d < 32; d <<= 1) {
            const long long v = __shfl_up_sync(0xffffffff, inc, d);
            if(lane >= d) inc += v;
        }
        const long long before = inc - cnt;
        const long long sum = __shfl_sync(0xffffffff, inc, 31);
        for(int j = 0; j < 32 && g0 + j < nseg; j++) {
            const long long slo = __shfl_sync(0xffffffff, lo, j);
            const long long scnt = __shfl_sync(0xffffffff, cnt, j);
            const long long sat = base + __shfl_sync(0xffffffff, before, j);
            const SegView& sg = segs[g0 + j];
            for(long long e = lane; e < scnt; e += 32) {
                const long long target = sg.sid[slo + e];
                const long long tpos = sg.p16? (long long)sg.p16[slo + e]: (long long)sg.p32[slo + e];
                const bool keep = target != self && (!allowed || allowed[target]);
                keys[sat + e] = keep? cuwords::HitKey(row - a0, s.n, target, tpos, qp, s.band): cuwords::kNoKey;
            }
        }
        base += sum;
    }
}

// The runs of two hits or more, not the dropped postings'
__global__ void TwoHits(const long long* __restrict__ keys, const long long* __restrict__ hits, long long n,
                        int* __restrict__ flag)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) flag[i] = (hits[i] >= 2 && keys[i] != cuwords::kNoKey)? 1: 0;
}

// The kept runs' pairs (key // kDiagonals) and hits at their places
__global__ void PairsOf(const long long* __restrict__ keys, const long long* __restrict__ hits,
                        const int* __restrict__ flag, const int* __restrict__ place, long long n,
                        long long* __restrict__ pair, long long* __restrict__ phits)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n || !flag[i]) return;
    pair[place[i]] = cuwords::FloorDiv(keys[i], cuwords::kDiagonals);
    phits[place[i]] = hits[i];
}

// A pair's row (pair // n), target (pair % n) and negated score for the descending sort
__global__ void Split(const long long* __restrict__ pk, const long long* __restrict__ best, long long np, long long n,
                      long long* __restrict__ row, long long* __restrict__ target, long long* __restrict__ neg,
                      int* __restrict__ iota)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= np) return;
    row[i] = cuwords::FloorDiv(pk[i], n);
    target[i] = cuwords::FloorMod(pk[i], n);
    neg[i] = -best[i];
    iota[i] = (int)i;
}

// Within its row (rows sorted), a pair's rank below top
__global__ void FirstTop(const long long* __restrict__ rows, long long np, long long top, int* __restrict__ flag)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i < np) flag[i] = (i - cuwords::LowerBound(rows, 0, np, rows[i]) < top)? 1: 0;
}

__global__ void Listed(const long long* __restrict__ rows, const long long* __restrict__ target,
                       const long long* __restrict__ best, const int* __restrict__ perm, const int* __restrict__ flag,
                       const int* __restrict__ place, long long np, long long a0, long long* __restrict__ orow,
                       long long* __restrict__ otarget, long long* __restrict__ oscore)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= np || !flag[i]) return;
    const long long at = place[i];
    orow[at] = rows[i] + a0;
    otarget[at] = target[perm[i]];
    oscore[at] = best[perm[i]];
}

// The count flagged, each flagged element's place among them
long long Compact(const int* flag, int* place, long long n, cudaStream_t s)
{
    if(n <= 0) return 0;
    const int items = Items(n, "a compaction's elements");
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceScan::ExclusiveSum(temp, bytes, flag, place, items, s); }, s,
        "a compaction's scan");
    int last[2] = {0, 0};
    Check(cudaMemcpyAsync(last, place + n - 1, sizeof(int), cudaMemcpyDeviceToHost, s), "download");
    Check(cudaMemcpyAsync(last + 1, flag + n - 1, sizeof(int), cudaMemcpyDeviceToHost, s), "download");
    Check(cudaStreamSynchronize(s), "download");
    return (long long)last[0] + last[1];
}

// Hands the word index's pool's unused memory back to the device, so the free memory read next (the session's arena) is
// all but the segments
void TrimPool()
{
    try { cudaMemPoolTrimTo(WordsPool(), 0); } catch(const std::exception&) {}
    cudaGetLastError();
}

}// namespace

// the index

struct Segment {
    Buf<long long> code;
    Buf<int> tail;
    Buf<short> p16;
    Buf<int> p32;
    Buf<int> sid;
    long long count = 0, batches = 0;
    SegView View() const { return {code.p, tail.p, p16.p, p32.p, sid.p, count}; }
    size_t Bytes() const { return code.Bytes() + tail.Bytes() + p16.Bytes() + p32.Bytes() + sid.Bytes(); }
};

// Windows as they are made: code, tail (codes read by factors), position, row in the ids given or structure id
struct WindowSet {
    Buf<long long> code;
    Buf<int> tail, pos, row, sid;
    long long count = 0;
};

struct DeviceWords::Impl {
    const void* letters = nullptr;
    long long trackstride = 0;   // track-major letters' row stride in letters (0: residue-major)
    int letterbytes = 1, posbytes = 2;
    int device = 0;// the device the index lives on, made current by each call
    std::vector<long long> lens, toff;
    Shape shape;
    cudaStream_t stream = nullptr;
    std::vector<Segment> segments;
    std::string error;

    bool Tail() const { return shape.head < shape.kmax; }
    WindowSet Make(const long long* ids, long long nids, bool segment);
    template<typename T> void MakeT(const std::vector<unsigned char>& host, const std::vector<long long>& start,
                                    const std::vector<long long>& count, const std::vector<long long>& woff,
                                    const long long* ids, long long nids, bool segment, WindowSet& w);
    Segment Build(const long long* ids, long long nids, long long batches);
    Segment Merge(const Segment& x, const Segment& y);
    void Add(const long long* ids, long long nids);
    void Rank(const long long* queries, long long nq, const long long* fresh, long long nfresh, long long top,
              const unsigned char* allowed, long long m, const long long* totals, long long ntotals, long long cap,
              long long part, Ranked& out);
    void Part(const Buf<SegView>& views, int nseg, const WindowSet& q, const Buf<signed char>& chosen,
              const Buf<long long>& own, const Buf<long long>& qids, const Buf<unsigned char>& allow, long long a0,
              long long w0, long long w1, long long postings, long long top, std::vector<long long>& rows,
              std::vector<long long>& targets, std::vector<long long>& scores);
    void Finish() { if(stream) cudaStreamSynchronize(stream); cudaGetLastError(); TrimPool(); }
    // the index's device current for a call, the caller's back after it; an earlier call's error cleared
    struct OnDevice {
        int was = -1;
        explicit OnDevice(int device)
        {
            if(cudaGetDevice(&was) != cudaSuccess) was = -1;
            if(was != device) cudaSetDevice(device);
            cudaGetLastError();
        }
        ~OnDevice() { if(was >= 0) cudaSetDevice(was); }
    };
};

DeviceWords::DeviceWords(const void* letters, int letterbytes, const long long* lens, long long n, const int* sizes,
                         int step, int kmax, int head, int band, long long trackstride): impl_(new Impl)
{
    Impl& d = *impl_;
    d.letters = letters;
    d.trackstride = trackstride;
    d.letterbytes = letterbytes;
    Shape& s = d.shape;
    s.step = step; s.kmax = kmax; s.head = head; s.band = band; s.n = n;
    if(letterbytes != 1 && letterbytes != 2) { d.error = "letters take one or two bytes"; return; }
    if(n < 0 || n >= (1LL << 31)) { d.error = "structure ids are int32"; return; }
    if(step < 1 || kmax < 2 || kmax > cuwords::kMaxLetters || head < 2 || head > kmax || band < 1) {
        d.error = "words of 2 to " + std::to_string(cuwords::kMaxLetters) + " letters, a head of at least 2, a band";
        return;
    }
    for(int j = 0; j < step; j++)
        if(sizes[j] < 1) { d.error = "letter sizes are positive"; return; }
    for(int j = 0; j < kmax; j++) s.size[j] = sizes[j % step];
    bool over = false;
    for(int k = 0; k <= kmax; k++) {
        long long span = 1, tail = 1;
        for(int j = k; j < head; j++) over = __builtin_mul_overflow(span, (long long)s.size[j] + 2, &span) || over;
        for(int j = std::max(k, head); j < kmax; j++) over = __builtin_mul_overflow(tail, (long long)s.size[j] + 2, &tail) || over;
        s.span[k] = span;
        s.tailspan[k] = tail;
    }
    if(over || s.tailspan[head] >= (1LL << 31)) { d.error = "a word's code does not fit an int64 and an int32"; return; }
    d.lens.assign(lens, lens + n);
    d.toff.assign(n + 1, 0);
    long long longest = 1;
    for(long long i = 0; i < n; i++) {
        if(lens[i] < 0) { d.error = "lengths are not negative"; return; }
        d.toff[i + 1] = d.toff[i] + lens[i] * step;
        longest = std::max(longest, lens[i]);
    }
    if(trackstride < 0 || (trackstride > 0 && trackstride < d.toff[n] / step)) {
        d.error = "a track's row holds every residue";
        return;
    }
    d.posbytes = longest < (1LL << 15)? 2: 4;
    if(cudaGetDevice(&d.device) != cudaSuccess) { cudaGetLastError(); d.error = "no current device"; return; }
    if(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        d.stream = nullptr;
        d.error = "cannot create the word index's stream";
    }
}

DeviceWords::~DeviceWords()
{
    Impl::OnDevice on(impl_->device);
    impl_->segments.clear();
    impl_->Finish();
    if(impl_->stream) cudaStreamDestroy(impl_->stream);
    delete impl_;
}

bool DeviceWords::Ok(std::string* reason) const
{
    if(impl_->error.empty()) return true;
    if(reason) *reason = impl_->error;
    return false;
}

template<typename T>
void DeviceWords::Impl::MakeT(const std::vector<unsigned char>& host, const std::vector<long long>& start,
                              const std::vector<long long>& count, const std::vector<long long>& woff,
                              const long long* ids, long long nids, bool segment, WindowSet& w)
{
    cudaStream_t s = stream;
    const long long total = woff[nids];
    Items(total, "a call's windows");
    Buf<T> dtok = Put(reinterpret_cast<const T*>(host.data()), (long long)(host.size() / sizeof(T)), s);
    Buf<long long> dstart = Put(start.data(), nids, s), dcount = Put(count.data(), nids, s);
    Buf<long long> dwoff = Put(woff.data(), nids + 1, s);
    Buf<long long> dids = segment? Put(ids, nids, s): Buf<long long>();
    Buf<int> flag(total, s), place(total, s);
    if(total) {
        WindowFlags<T><<<Blocks(total), kThreads, 0, s>>>(shape, dtok.p, dstart.p, dcount.p, dwoff.p, (int)nids, total, flag.p);
        Launched("WindowFlags");
    }
    w.count = Compact(flag.p, place.p, total, s);
    w.code = Buf<long long>(w.count, s);
    if(Tail()) w.tail = Buf<int>(w.count, s);
    w.pos = Buf<int>(w.count, s);
    if(segment) w.sid = Buf<int>(w.count, s); else w.row = Buf<int>(w.count, s);
    if(w.count) {
        WindowsKept<T><<<Blocks(total), kThreads, 0, s>>>(shape, dtok.p, dstart.p, dcount.p, dwoff.p, (int)nids, total,
            flag.p, place.p, dids.p, w.code.p, w.tail.p, w.pos.p, w.row.p, w.sid.p);
        Launched("WindowsKept");
    }
}

// The structures' windows (ids in order, each structure's in residue order), those whose first two letters are valid
WindowSet DeviceWords::Impl::Make(const long long* ids, long long nids, bool segment)
{
    Items(nids, "a call's structures");
    std::vector<long long> start(nids), count(nids), woff(nids + 1, 0);
    long long letters_total = 0;
    for(long long i = 0; i < nids; i++) {
        const long long id = ids[i];
        if(id < 0 || id >= shape.n) throw std::runtime_error("the word index: structure " + std::to_string(id) + " out of range");
        count[i] = lens[id] * shape.step;
        start[i] = letters_total;
        letters_total += count[i];
        woff[i + 1] = woff[i] + std::max(0LL, count[i] - 2 + shape.step) / shape.step;
    }
    // the structures' letters gathered, as the reference's tok[gather]
    std::vector<unsigned char> host((size_t)letters_total * letterbytes);
    const unsigned char* all = static_cast<const unsigned char*>(letters);
    if(!trackstride) {
        for(long long i = 0; i < nids; i++)
            if(count[i])
                std::memcpy(host.data() + (size_t)start[i] * letterbytes, all + (size_t)toff[ids[i]] * letterbytes,
                            (size_t)count[i] * letterbytes);
    } else {
        // track-major: residue r's letters interleaved from each track's row
        const int step = shape.step;
        for(long long i = 0; i < nids; i++) {
            const size_t r0 = (size_t)(toff[ids[i]] / step);
            unsigned char* to = host.data() + (size_t)start[i] * letterbytes;
            for(int f = 0; f < step; f++) {
                const unsigned char* from = all + ((size_t)f * (size_t)trackstride + r0) * letterbytes;
                for(long long r = 0; r < lens[ids[i]]; r++)
                    std::memcpy(to + ((size_t)r * step + f) * letterbytes, from + (size_t)r * letterbytes, letterbytes);
            }
        }
    }
    WindowSet w;
    if(letterbytes == 1) MakeT<unsigned char>(host, start, count, woff, ids, nids, segment, w);
    else MakeT<short>(host, start, count, woff, ids, nids, segment, w);
    return w;
}

// A segment: the windows sorted by code, then tail, stable (the reference's two stable sorts: by tail, then by code)
Segment DeviceWords::Impl::Build(const long long* ids, long long nids, long long batches)
{
    cudaStream_t s = stream;
    WindowSet w = Make(ids, nids, true);
    Segment seg;
    seg.count = w.count;
    seg.batches = batches;
    const int n = Items(w.count, "a segment's windows");
    Buf<int> iota(n, s), perm(n, s);
    if(n) { Iota<<<Blocks(n), kThreads, 0, s>>>(iota.p, n); Launched("Iota"); }
    seg.code = Buf<long long>(n, s);
    if(!Tail()) {
        if(n) Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortPairs(temp, bytes, w.code.p,
            seg.code.p, iota.p, perm.p, n, 0, 64, s); }, s, "a segment's sort");
    } else {
        Buf<int> tails(n, s), first(n, s);
        if(n) Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortPairs(temp, bytes, w.tail.p,
            tails.p, iota.p, first.p, n, 0, 32, s); }, s, "a segment's sort by tail");
        tails.Free();
        Buf<long long> code(n, s);
        if(n) { Take<long long, long long><<<Blocks(n), kThreads, 0, s>>>(w.code.p, first.p, n, code.p); Launched("Take"); }
        w.code.Free();
        if(n) Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortPairs(temp, bytes, code.p,
            seg.code.p, first.p, perm.p, n, 0, 64, s); }, s, "a segment's sort by code");
        seg.tail = Buf<int>(n, s);
        if(n) { Take<int, int><<<Blocks(n), kThreads, 0, s>>>(w.tail.p, perm.p, n, seg.tail.p); Launched("Take"); }
    }
    seg.sid = Buf<int>(n, s);
    if(posbytes == 2) seg.p16 = Buf<short>(n, s); else seg.p32 = Buf<int>(n, s);
    if(n) {
        Take<int, int><<<Blocks(n), kThreads, 0, s>>>(w.sid.p, perm.p, n, seg.sid.p);
        if(posbytes == 2) Take<int, short><<<Blocks(n), kThreads, 0, s>>>(w.pos.p, perm.p, n, seg.p16.p);
        else Take<int, int><<<Blocks(n), kThreads, 0, s>>>(w.pos.p, perm.p, n, seg.p32.p);
        Launched("Take");
    }
    return seg;
}

// The stable merge of x (older) and y: each element placed at its rank in the other
Segment DeviceWords::Impl::Merge(const Segment& x, const Segment& y)
{
    cudaStream_t s = stream;
    Segment m;
    m.count = x.count + y.count;
    m.batches = x.batches + y.batches;
    m.code = Buf<long long>(m.count, s);
    if(Tail()) m.tail = Buf<int>(m.count, s);
    if(posbytes == 2) m.p16 = Buf<short>(m.count, s); else m.p32 = Buf<int>(m.count, s);
    m.sid = Buf<int>(m.count, s);
    if(x.count) {
        MergePlace<<<Blocks(x.count), kThreads, 0, s>>>(x.View(), y.View(), false, m.code.p, m.tail.p, m.p16.p, m.p32.p, m.sid.p);
        Launched("MergePlace");
    }
    if(y.count) {
        MergePlace<<<Blocks(y.count), kThreads, 0, s>>>(y.View(), x.View(), true, m.code.p, m.tail.p, m.p16.p, m.p32.p, m.sid.p);
        Launched("MergePlace");
    }
    return m;
}

void DeviceWords::Impl::Add(const long long* ids, long long nids)
{
    segments.push_back(Build(ids, nids, 1));
    // a binary counter: two of equal batch count become one, while the union fits beside the device's other users
    while(segments.size() >= 2 && segments.back().batches >= segments[segments.size() - 2].batches) {
        const Segment& x = segments[segments.size() - 2];
        const Segment& y = segments.back();
        Check(cudaStreamSynchronize(stream), "a merge's wait");
        TrimPool();
        if((long long)(x.Bytes() + y.Bytes()) + kMergeMargin > (long long)DeviceWords::DeviceFree()) break;
        Segment merged;
        try { merged = Merge(x, y); }
        catch(std::exception const&) {
            // the device lacked the union after all: the segments stay apart (the lists do not depend on it)
            cudaStreamSynchronize(stream);
            cudaGetLastError();
            break;
        }
        segments.pop_back();
        segments.pop_back();
        segments.push_back(std::move(merged));
    }
}

void DeviceWords::Impl::Rank(const long long* queries, long long nq, const long long* fresh, long long nfresh,
                             long long top, const unsigned char* allowed, long long m, const long long* totals,
                             long long ntotals, long long cap, long long part, Ranked& out)
{
    cudaStream_t s = stream;
    const int K = shape.kmax - 1;
    WindowSet q = Make(queries, nq, false);
    const long long nw = q.count;
    // the batch's own structures not added, targets of one another
    Segment own_segment;
    if(nfresh) own_segment = Build(fresh, nfresh, 0);
    std::vector<SegView> views;
    for(const Segment& seg: segments) views.push_back(seg.View());
    if(nfresh) views.push_back(own_segment.View());
    const int nseg = (int)views.size();
    Buf<SegView> dviews = Put(views.data(), nseg, s);
    if(totals && ntotals != (long long)K * nw)
        throw std::runtime_error("the word index: totals need a count for each word length and query window (" +
                                 std::to_string(K) + " x " + std::to_string(nw) + "), not " + std::to_string(ntotals));
    Buf<long long> dtotals = totals? Put(totals, ntotals, s): Buf<long long>();
    Buf<signed char> chosen(nw, s);
    Buf<long long> own(nw, s);
    Buf<long long> counts(cap >= 0? (long long)K * nw: 0, s);
    if(nw) {
        Choose<<<Blocks(nw), kThreads, 0, s>>>(shape, dviews.p, nseg, q.code.p, q.tail.p, nw, m, dtotals.p,
            cap, cap >= 0? counts.p: nullptr, chosen.p, own.p);
        Launched("Choose");
    }
    std::vector<signed char> picked(nw);
    Get(picked.data(), chosen.p, nw, s);
    out.windows = nw;
    out.read.assign(K, 0);
    long long read = 0;
    for(signed char k: picked) if(k) { out.read[k - 2]++; read++; }
    out.skipped = 0;
    out.offsets.clear(); out.targets.clear(); out.scores.clear(); out.counts.clear();
    out.postings = 0;
    if(cap >= 0) {
        out.counts.resize((size_t)K * nw);
        Get(out.counts.data(), counts.p, (long long)K * nw, s);
        return;
    }
    out.skipped = nw - read;
    // each query's windows and postings
    Buf<long long> bounds(nq + 1, s);
    Buf<unsigned long long> perq(nq, s);
    RowBounds<<<Blocks(nq + 1), kThreads, 0, s>>>(q.row.p, nw, nq, bounds.p);
    Launched("RowBounds");
    if(nq) Check(cudaMemsetAsync(perq.p, 0, (size_t)nq * sizeof(unsigned long long), s), "memset");
    if(nw) { PerQuery<<<Blocks(nw), kThreads, 0, s>>>(q.row.p, own.p, nw, perq.p); Launched("PerQuery"); }
    std::vector<long long> hb(nq + 1);
    std::vector<unsigned long long> hp(nq);
    Get(hb.data(), bounds.p, nq + 1, s);
    Get(hp.data(), perq.p, nq, s);
    std::vector<long long> cum(nq + 1, 0);
    for(long long i = 0; i < nq; i++) cum[i + 1] = cum[i] + (long long)hp[i];
    out.postings = cum[nq];
    Buf<long long> qids = Put(queries, nq, s);
    Buf<unsigned char> allow = allowed? Put(allowed, shape.n, s): Buf<unsigned char>();
    std::vector<long long> rows;
    // the queries in parts of about `part` postings (at least one query a part), as the reference cuts them
    for(long long a0 = 0; a0 < nq;) {
        const long long after = (long long)(std::upper_bound(cum.begin(), cum.end(), cum[a0] + part) - cum.begin()) - 1;
        const long long b0 = std::min(std::max(a0 + 1, after), nq);
        if(cum[b0] > cum[a0])
            Part(dviews, nseg, q, chosen, own, qids, allow, a0, hb[a0], hb[b0], cum[b0] - cum[a0], top, rows,
                 out.targets, out.scores);
        a0 = b0;
    }
    out.offsets.assign(nq + 1, 0);
    for(long long r: rows) out.offsets[r + 1]++;
    for(long long i = 0; i < nq; i++) out.offsets[i + 1] += out.offsets[i];
}

void DeviceWords::Impl::Part(const Buf<SegView>& views, int nseg, const WindowSet& q, const Buf<signed char>& chosen,
                             const Buf<long long>& own, const Buf<long long>& qids, const Buf<unsigned char>& allow,
                             long long a0, long long w0, long long w1, long long postings, long long top,
                             std::vector<long long>& rows, std::vector<long long>& targets,
                             std::vector<long long>& scores)
{
    cudaStream_t s = stream;
    const long long nwp = w1 - w0;
    const int items = Items(postings, "a part's postings (a smaller part)");
    // the reference's hit key (row * n + target) * 100000 + band must not wrap, nor reach the dropped postings' mark
    if((__int128)qids.n * shape.n * cuwords::kDiagonals >= (__int128)LLONG_MAX)
        throw std::runtime_error("the word index: a part's hit keys exceed an int64 (fewer queries a call)");
    // each window's first posting
    Buf<long long> wstart(nwp, s);
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceScan::ExclusiveSum(temp, bytes, own.p + w0, wstart.p,
        Items(nwp, "a part's windows"), s); }, s, "a part's scan");
    Buf<long long> keys(postings, s), alt(postings, s);
    Gather<<<Blocks(nwp * 32), kThreads, 0, s>>>(shape, views.p, nseg, q.code.p, q.tail.p, q.pos.p, q.row.p,
        chosen.p, wstart.p, w0, nwp, qids.p, allow.p, a0, keys.p);
    Launched("Gather");
    wstart.Free();
    // torch.unique: the keys sorted, each distinct key with its count
    cub::DoubleBuffer<long long> sorting(keys.p, alt.p);
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortKeys(temp, bytes, sorting, items, 0, 64, s); },
        s, "a part's sort");
    Buf<long long>& sorted = sorting.Current() == keys.p? keys: alt;
    (sorting.Current() == keys.p? alt: keys).Free();
    Buf<long long> uk(postings, s), hits(postings, s);
    Buf<int> nruns(1, s);
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceRunLengthEncode::Encode(temp, bytes, sorted.p, uk.p, hits.p,
        nruns.p, items, s); }, s, "a part's runs");
    int nr = 0;
    Get(&nr, nruns.p, 1, s);
    sorted.Free();
    // the keys with two hits or more, their pairs (query row, target), each pair's most hits in one band
    Buf<int> flag(nr, s), place(nr, s);
    if(nr) { TwoHits<<<Blocks(nr), kThreads, 0, s>>>(uk.p, hits.p, nr, flag.p); Launched("TwoHits"); }
    const long long np = Compact(flag.p, place.p, nr, s);
    if(!np) return;
    Buf<long long> pair(np, s), phits(np, s);
    PairsOf<<<Blocks(nr), kThreads, 0, s>>>(uk.p, hits.p, flag.p, place.p, nr, pair.p, phits.p);
    Launched("PairsOf");
    uk.Free(); hits.Free(); flag.Free(); place.Free();
    Buf<long long> pk(np, s), best(np, s);
    Buf<int> npairs(1, s);
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceReduce::ReduceByKey(temp, bytes, pair.p, pk.p, phits.p,
        best.p, npairs.p, MaxOp(), (int)np, s); }, s, "a part's pairs");
    int npk = 0;
    Get(&npk, npairs.p, 1, s);
    pair.Free(); phits.Free();
    // per query by score descending, then target: the reference's stable sort by -score, then stable by row
    Buf<long long> row(npk, s), target(npk, s), neg(npk, s);
    Buf<int> iota(npk, s);
    Split<<<Blocks(npk), kThreads, 0, s>>>(pk.p, best.p, npk, shape.n, row.p, target.p, neg.p, iota.p);
    Launched("Split");
    Buf<long long> negsorted(npk, s);
    Buf<int> first(npk, s);
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortPairs(temp, bytes, neg.p, negsorted.p,
        iota.p, first.p, npk, 0, 64, s); }, s, "a part's sort by score");
    negsorted.Free(); neg.Free(); iota.Free();
    Buf<long long> byrow(npk, s), rowsorted(npk, s);
    Buf<int> perm(npk, s);
    Take<long long, long long><<<Blocks(npk), kThreads, 0, s>>>(row.p, first.p, npk, byrow.p);
    Launched("Take");
    Cub([&](void* temp, size_t& bytes) { return cub::DeviceRadixSort::SortPairs(temp, bytes, byrow.p, rowsorted.p,
        first.p, perm.p, npk, 0, 64, s); }, s, "a part's sort by query");
    byrow.Free(); first.Free(); row.Free();
    // the first top of each query
    Buf<int> keep(npk, s), at(npk, s);
    FirstTop<<<Blocks(npk), kThreads, 0, s>>>(rowsorted.p, npk, top, keep.p);
    Launched("FirstTop");
    const long long nl = Compact(keep.p, at.p, npk, s);
    Buf<long long> orow(nl, s), otarget(nl, s), oscore(nl, s);
    Listed<<<Blocks(npk), kThreads, 0, s>>>(rowsorted.p, target.p, best.p, perm.p, keep.p, at.p, npk, a0, orow.p,
        otarget.p, oscore.p);
    Launched("Listed");
    const size_t was = rows.size();
    rows.resize(was + nl); targets.resize(was + nl); scores.resize(was + nl);
    Get(rows.data() + was, orow.p, nl, s);
    Get(targets.data() + was, otarget.p, nl, s);
    Get(scores.data() + was, oscore.p, nl, s);
}

bool DeviceWords::Add(const long long* ids, long long nids, std::string* reason)
{
    if(!Ok(reason)) return false;
    Impl::OnDevice on(impl_->device);
    try { impl_->Add(ids, nids); }
    catch(std::exception const& ex) { impl_->Finish(); if(reason) *reason = ex.what(); return false; }
    impl_->Finish();
    return true;
}

bool DeviceWords::Rank(const long long* queries, long long nq, const long long* fresh, long long nfresh, long long top,
                       const unsigned char* allowed, long long m, const long long* totals, long long ntotals,
                       long long cap, long long part, Ranked& out, std::string* reason)
{
    if(!Ok(reason)) return false;
    Impl::OnDevice on(impl_->device);
    try { impl_->Rank(queries, nq, fresh, nfresh, top, allowed, m, totals, ntotals, cap, std::max(1LL, part), out); }
    catch(std::exception const& ex) { impl_->Finish(); if(reason) *reason = ex.what(); return false; }
    impl_->Finish();
    return true;
}

size_t DeviceWords::Resident() const
{
    size_t bytes = 0;
    for(const Segment& seg: impl_->segments) bytes += seg.Bytes();
    return bytes;
}

size_t DeviceWords::WindowBytes() const
{
    return 8 + (size_t)impl_->posbytes + 4 + (impl_->Tail()? 4: 0);
}

long long DeviceWords::Windows() const
{
    long long n = 0;
    for(const Segment& seg: impl_->segments) n += seg.count;
    return n;
}

int DeviceWords::Segments() const { return (int)impl_->segments.size(); }

size_t DeviceWords::Room(long long chunk, long long part)
{
    return (size_t)std::max(std::max(chunk, 0LL) * kAddBytes, std::max(part, 0LL) * kPostingBytes + kRankWindowsBytes);
}

size_t DeviceWords::DeviceFree()
{
    size_t freemem = 0, total = 0;
    unsigned long long reserved = 0, used = 0;
    cudaMemPool_t pool;
    int dev = 0;
    if(cudaMemGetInfo(&freemem, &total) != cudaSuccess) freemem = 0;
    if(cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess &&
       cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
       cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess)
        freemem += (size_t)(reserved - std::min(reserved, used));
    cudaGetLastError();
    return freemem;
}
