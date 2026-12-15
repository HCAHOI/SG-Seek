/* libsgseek.so's calls, a stub for the dev box's tests
 * (tests/engine_stub.py builds it with gcc): no GPU, no databases. sgseek_align answers from a table of TM-scores,
 * (query key, target key, tm_query, tm_refn) rows of int64, int64, float64, float64 in the file $STUB_SGSEEK_TM; a
 * pair not in the table gives no row. When $TEST_GPU_LOCK names a lock file, sgseek_align fails unless the caller
 * holds it. sgseek_search waits for sgseek_entrance (not with --segment-index),
 * then writes $STUB_SGSEEK_HITS's bytes at --hits-table.
 * sgseek_report returns $STUB_SGSEEK_REPORT (a JSON object) with "call", "argv" and "entrance" ([queries, targets])
 * added. Every open's argv is appended to $STUB_SGSEEK_ARGV, one line, words tab-separated.
 * sgseek_seq_align answers each pair (q, t) with t % 5 runs, run r (r, r + t, r + 1), score 10 t, its call count in
 * status, tmcover in qtm, dbresidues in evalue and budget in ttm; no session needed. The word index's calls are logged
 * (see sgseek_words_open). */
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

typedef struct { long long q, t; double tmq, tmr; } Row;

static struct {
    int open;
    char hits[4096];
    char argv[16384];
    char error[512];
    char report[65536];
    const char* call;
    pthread_mutex_t m;
    pthread_cond_t c;
    int entered, withdrawn, native;
    long long entrance_queries, entrance_targets;
} S = {0, "", "", "", "", "", PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0, 0, 0};

static int fail(const char* why) { snprintf(S.error, sizeof S.error, "%s", why); return -1; }

void* sgseek_open(int argc, char** argv)
{
    if(S.open) { snprintf(S.error, sizeof S.error, "a session is open: one at a time a process"); return NULL; }
    S.open = 1; S.hits[0] = S.argv[0] = S.error[0] = 0; S.call = ""; S.entered = S.withdrawn = S.native = 0;
    size_t at = 0;
    for(int i = 1; i < argc; i++) {
        if(!strncmp(argv[i], "--hits-table=", 13)) snprintf(S.hits, sizeof S.hits, "%s", argv[i] + 13);
        if(!strncmp(argv[i], "--segment-index=", 16)) S.native = 1;
        at += snprintf(S.argv + at, sizeof S.argv - at, "%s\"%s\"", i > 1? ", ": "", argv[i]);
    }
    const char* log = getenv("STUB_SGSEEK_ARGV");
    if(log) {
        FILE* f = fopen(log, "a");
        for(int i = 1; i < argc; i++) fprintf(f, "%s%s", i > 1? "\t": "", argv[i]);
        fprintf(f, "\n");
        fclose(f);
    }
    return &S;
}

long long sgseek_align(void* h, const long long* qkeys, const long long* offsets, long long nq, const long long* tkeys,
                        Row* rows, long long capacity)
{
    if(h != &S) return -1;
    S.call = "align";
    const char* lock = getenv("TEST_GPU_LOCK");
    if(lock) {
        int fd = open(lock, O_RDWR | O_CREAT, 0644);
        int free_ = flock(fd, LOCK_EX | LOCK_NB) == 0;
        close(fd);
        if(free_) return fail("the GPU lock is free during the alignment");
    }
    const char* path = getenv("STUB_SGSEEK_TM");
    FILE* f = path? fopen(path, "rb"): NULL;
    Row table[4096];
    size_t n = f? fread(table, sizeof(Row), 4096, f): 0;
    if(f) fclose(f);
    long long out = 0;
    for(long long i = 0; i < nq; i++)
        for(long long k = offsets[i]; k < offsets[i + 1]; k++) {
            if(tkeys[k] == qkeys[i]) return fail("a pair of a structure with itself");
            for(size_t r = 0; r < n; r++)
                if(table[r].q == qkeys[i] && table[r].t == tkeys[k]) {
                    if(out == capacity) return fail("the rows exceed the capacity given");
                    rows[out++] = table[r];
                }
        }
    return out;
}

int sgseek_entrance(void* h, const long long* qkeys, const long long* offsets, long long nq, const long long* tkeys,
                     const char* reason)
{
    (void)qkeys; (void)tkeys;
    if(h != &S) return -1;
    pthread_mutex_lock(&S.m);
    S.entered = 1; S.withdrawn = reason != NULL;
    S.entrance_queries = nq; S.entrance_targets = nq? offsets[nq]: 0;
    pthread_cond_broadcast(&S.c);
    pthread_mutex_unlock(&S.m);
    return 0;
}

long long sgseek_search(void* h)
{
    if(h != &S) return -1;
    S.call = "search";
    pthread_mutex_lock(&S.m);
    while(!S.entered && !S.native) pthread_cond_wait(&S.c, &S.m);
    int withdrawn = S.withdrawn;
    pthread_mutex_unlock(&S.m);
    if(withdrawn) return fail("The caller withdrew the segment search's list");
    const char* source = getenv("STUB_SGSEEK_HITS");
    FILE* in = source? fopen(source, "rb"): NULL;
    FILE* out = fopen(S.hits, "wb");
    if(!out) return fail("cannot write the hits table");
    char buf[65536];
    size_t n;
    while(in && (n = fread(buf, 1, sizeof buf, in)) > 0) fwrite(buf, 1, n, out);
    if(in) fclose(in);
    fclose(out);
    return 0;
}

const char* sgseek_report(void* h)
{
    if(h != &S) return "{}";
    const char* extra = getenv("STUB_SGSEEK_REPORT");
    if(!extra || !*extra) extra = "{}";
    const char* inner = strchr(extra, '{') + 1;
    snprintf(S.report, sizeof S.report, "{\"call\": \"%s\", \"argv\": [%s], \"entrance\": [%lld, %lld]%s%s",
             S.call, S.argv, S.entrance_queries, S.entrance_targets, strspn(inner, " }") == strlen(inner)? "": ", ", inner);
    return S.report;
}

typedef struct {
    long long q, t; double evalue, qtm, ttm;
    int score, bits, qstart, qend, tstart, tend, alnlen, nmatch, nseg, qlen, tlen, status;
} SeqRow;

static int seq_calls = 0;

long long sgseek_seq_align(const char* query, const char* target, const long long* qkeys, const long long* offsets,
                             long long nq, const long long* tkeys, int segcap, double tmcover, long long dbresidues,
                             long long budget, SeqRow* rows, int* segs, double* seconds)
{
    if(!query || !target) return fail("no databases");
    seq_calls++;
    for(long long i = 0; i < nq; i++)
        for(long long k = offsets[i]; k < offsets[i + 1]; k++) {
            SeqRow* r = rows + k;
            memset(r, 0, sizeof *r);
            r->q = qkeys[i]; r->t = tkeys[k]; r->score = (int)(10 * tkeys[k]); r->nseg = (int)(tkeys[k] % 5);
            r->status = seq_calls; r->qtm = tmcover; r->evalue = (double)dbresidues; r->ttm = (double)budget;
            for(int j = 0; j < r->nseg && j < segcap; j++) {
                int* g = segs + (k * segcap + j) * 3;
                g[0] = j; g[1] = j + (int)tkeys[k]; g[2] = j + 1;
            }
        }
    if(seconds) { seconds[0] = 0.5; seconds[1] = 0.25; seconds[2] = 0.125; seconds[3] = 0.0625; }
    return nq? offsets[nq]: 0;
}

/* sgseek_local_alignments answers each pair (q, t) with score 10 t, bits (37 t) % 101, the alignment "1 1 <t % 5>M"
 * (none, "0 0 *", where t % 5 is 0), TM-score 0.5 and LDDT 0.25, a line each at path in the list's order. */
long long sgseek_local_alignments(void* h, const long long* qkeys, const long long* offsets, long long nq,
                                    const long long* tkeys, const char* path)
{
    if(h != &S) return -1;
    S.call = "local_alignments";
    FILE* out = path? fopen(path, "w"): NULL;
    if(!out) return fail("cannot write the local alignments");
    for(long long i = 0; i < nq; i++)
        for(long long k = offsets[i]; k < offsets[i + 1]; k++) {
            const long long t = tkeys[k];
            if(t % 5) fprintf(out, "%lld\t1\t1\t%lldM\t%lld\t0.5\t0.25\n", (37 * t) % 101, t % 5, 10 * t);
            else fprintf(out, "0\t0\t0\t*\t%lld\t0.0\t0.0\n", 10 * t);
        }
    fclose(out);
    return nq? offsets[nq]: 0;
}

/* The word index (sgseek_words_*): every call appended to $STUB_SGSEEK_WORDS as a line, its arguments as words.
 * rank lists query q's targets (q + 1) % n and (q + 2) % n, scores 3 and 2, those allowed; with cap >= 0 two windows a
 * query, each count min(cap, 7). A rank with m < 0 fails. */
typedef struct { void* session; long long n, nq, listed, counts; int kmax; long long* rows[4]; } Words;

static void words_log(const char* fmt, ...)
{
    const char* log = getenv("STUB_SGSEEK_WORDS");
    if(!log) return;
    FILE* f = fopen(log, "a");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fclose(f);
}

void* sgseek_words_open(void* h, const void* letters, int letterbytes, const long long* lens, long long n,
                          const int* sizes, int step, int kmax, int head, int band)
{
    if(h && h != &S) { fail("the word index: not the open session"); return NULL; }
    long long residues = 0;
    for(long long i = 0; i < n; i++) residues += lens[i];
    words_log("open %d %d %lld %lld %d %d %d %d %d %d\n", h == &S, letterbytes, n, residues, step, kmax, head, band,
              sizes[0], (int)(letterbytes == 1? ((const unsigned char*)letters)[0]: ((const short*)letters)[0]));
    Words* w = calloc(1, sizeof(Words));
    w->session = h; w->n = n; w->kmax = kmax;
    return w;
}

int sgseek_words_plan(void* x, long long chunk, long long part)
{
    (void)x;
    words_log("plan %lld %lld\n", chunk, part);
    return 0;
}

int sgseek_words_add(void* x, const long long* ids, long long nids)
{
    (void)x;
    words_log("add");
    for(long long i = 0; i < nids; i++) words_log(" %lld", ids[i]);
    words_log("\n");
    return 0;
}

long long sgseek_words_rank(void* x, const long long* queries, long long nq, const long long* fresh, long long nfresh,
                              long long top, const unsigned char* allowed, long long m, const long long* totals,
                              long long ntotals, long long cap, long long* stats)
{
    Words* w = x;
    long long allowedn = 0;
    if(allowed) for(long long i = 0; i < w->n; i++) allowedn += allowed[i];
    words_log("rank %lld %lld %lld %lld %lld %lld %lld %lld:", nq, nfresh, top, allowed? allowedn: -1, m, ntotals,
              ntotals? totals[ntotals - 1]: -1, cap);
    for(long long i = 0; i < nfresh; i++) words_log(" %lld", fresh[i]);
    words_log("\n");
    if(m < 0) { snprintf(S.error, sizeof S.error, "the word index: m below zero"); return -1; }
    for(int i = 0; i < 4; i++) { free(w->rows[i]); w->rows[i] = NULL; }
    w->nq = nq;
    stats[0] = 2 * nq; stats[1] = nq; stats[2] = 5 * nq;
    for(int k = 2; k <= w->kmax; k++) stats[3 + k - 2] = k == 2? nq: 0;
    if(cap >= 0) {
        w->counts = (long long)(w->kmax - 1) * 2 * nq;
        w->rows[3] = malloc(sizeof(long long) * (w->counts + 1));
        for(long long i = 0; i < w->counts; i++) w->rows[3][i] = cap < 7? cap: 7;
        return 2 * nq;
    }
    w->rows[0] = calloc(nq + 1, sizeof(long long));
    w->rows[1] = malloc(sizeof(long long) * (2 * nq + 1));
    w->rows[2] = malloc(sizeof(long long) * (2 * nq + 1));
    long long listed = 0;
    for(long long i = 0; i < nq; i++) {
        for(long long d = 1; d <= 2 && d <= top; d++) {
            long long t = (queries[i] + d) % w->n;
            if(allowed && !allowed[t]) continue;
            w->rows[1][listed] = t; w->rows[2][listed] = 4 - d; listed++;
        }
        w->rows[0][i + 1] = listed;
    }
    w->listed = listed;
    return listed;
}

long long sgseek_words_take(void* x, long long* offsets, long long* targets, long long* scores, long long* counts)
{
    Words* w = x;
    words_log("take %d %d %d %d\n", offsets != NULL, targets != NULL, scores != NULL, counts != NULL);
    if(offsets && w->rows[0]) memcpy(offsets, w->rows[0], sizeof(long long) * (w->nq + 1));
    if(targets && w->rows[1]) memcpy(targets, w->rows[1], sizeof(long long) * w->listed);
    if(scores && w->rows[2]) memcpy(scores, w->rows[2], sizeof(long long) * w->listed);
    if(counts && w->rows[3]) memcpy(counts, w->rows[3], sizeof(long long) * w->counts);
    return w->listed;
}

int sgseek_words_bytes(void* x, long long* out)
{
    (void)x;
    for(int i = 0; i < 6; i++) out[i] = 10 * (i + 1);
    return 0;
}

void sgseek_words_close(void* x)
{
    Words* w = x;
    words_log("close %d\n", w->session != NULL);
    for(int i = 0; i < 4; i++) free(w->rows[i]);
    free(w);
}

const char* sgseek_error(void* h) { return h == &S || !h? S.error: "not the open session"; }

void sgseek_close(void* h) { if(h == &S) S.open = 0; }
