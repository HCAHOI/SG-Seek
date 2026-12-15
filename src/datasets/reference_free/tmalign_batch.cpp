// Each structure file is parsed once (as the CLI parses it
#define main tmalign_cli_main
#include "TMalign.cpp"
#undef main

#include <map>
#include <chrono>
#include <ctime>

struct Chain {
    double** xa = nullptr;
    char* seq = nullptr;
    char* sec = nullptr;
    int len = 0;
};

static Chain& load(std::map<string, Chain>& cache, const string& path)
{
    auto found = cache.find(path);
    if (found != cache.end()) return found->second;
    vector<vector<string> > lines;
    vector<string> ids;
    vector<int> mol;
    vector<string> resi;
    const int chains = get_PDB_lines(path, lines, ids, mol, 3, -1, "auto", 0, 0);
    if (chains != 1) PrintErrorAndQuit("ERROR! " + path + " is not one chain");
    Chain c;
    c.len = lines[0].size();
    if (c.len < 3) PrintErrorAndQuit("ERROR! " + path + " has fewer than 3 residues");
    NewArray(&c.xa, c.len, 3);
    c.seq = new char[c.len + 1];
    c.sec = new char[c.len + 1];
    c.len = read_PDB(lines[0], c.xa, c.seq, resi, 0);
    make_sec(c.xa, c.len, c.sec);
    return cache.emplace(path, c).first->second;
}

int main(int argc, char* argv[])
{
    const bool search = argc == 3 && string(argv[1]) == "--search";
    if (argc != 2 && !search) PrintErrorAndQuit("usage: tmalign_batch [--search] TASKS");
    const char* taskpath = argv[search? 2: 1];
    std::ifstream in(taskpath);
    if (!in.is_open()) PrintErrorAndQuit(string("ERROR! cannot open ") + taskpath);
    std::map<string, Chain> cache;
    string line;
    while (getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream fields(line);
        string q, t, qrow, trow;
        if (!getline(fields, q, '\t') || !getline(fields, t, '\t') || (!search &&
            (!getline(fields, qrow, '\t') || !getline(fields, trow, '\t'))))
            PrintErrorAndQuit("ERROR! a task needs four tab-separated fields: " + line);
        vector<string> sequence;
        if (!search) sequence = {qrow, trow};
        if (!search && qrow.size() != trow.size()) PrintErrorAndQuit("ERROR! alignment rows differ in length: " + q + " " + t);
        int aligned = 0;
        for (size_t i = 0; i < qrow.size(); ++i) aligned += (qrow[i] != '-' && trow[i] != '-');
        if (!search && aligned < 3) PrintErrorAndQuit("ERROR! Superposition is undefined for <3 aligned residues.");
        const auto wall_start = std::chrono::steady_clock::now();
        const clock_t cpu_start = clock();
        Chain& x = load(cache, q);
        Chain& y = load(cache, t);
        double t0[3], u0[3][3], TM1, TM2, TM3, TM4, TM5, d0_0, TM_0, d0A, d0B, d0u, d0a, d0_out = 5.0;
        string seqM, seqxA, seqyA;
        double rmsd0 = 0.0, Liden = 0, TM_ali, rmsd_ali;
        int L_ali, n_ali = 0, n_ali8 = 0;
        TMalign_main(x.xa, y.xa, x.seq, y.seq, x.sec, y.sec, t0, u0, TM1, TM2, TM3, TM4, TM5, d0_0, TM_0, d0A, d0B,
                     d0u, d0a, d0_out, seqM, seqxA, seqyA, rmsd0, L_ali, Liden, TM_ali, rmsd_ali, n_ali, n_ali8,
                     x.len, y.len, sequence, 0, 0, search? 0: 3, 0, false, false, false, -2, -1);
        if (search) {
            const double cpu = double(clock() - cpu_start) / CLOCKS_PER_SEC;
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
            printf("%6.5f\t%6.5f\t%s\t%s\t%.9f\t%.9f\t%d\t%d\n", TM2, TM1,
                   seqxA.c_str(), seqyA.c_str(), cpu, wall, x.len, y.len);
        }
        else printf("%6.5f\t%6.5f\n", TM2, TM1);   // Chain_1's line prints TM2, Chain_2's TM1
    }
    return 0;
}
