/* Foldseek in this process */
#ifndef __FoldseekPlan_h__
#define __FoldseekPlan_h__

#include <mutex>
#include <string>
#include <vector>

struct Command;

struct FoldseekOptions {
    std::string queries;   // Foldseek query database prefix
    std::string targets;   // Foldseek target database prefix (the padded copy for the GPU prefilter)
    std::string tmpdir;    // an existing directory the parse is given for the steps' files; nothing is written there
    std::string arguments; // Foldseek search options, one string (-s 9.5 -e 10 --gpu 1 ...)
};

struct FoldseekPlan {
    std::string query, target, indexext;
    std::string alignPar;
    const Command* alignCommand = nullptr;
};

extern FoldseekPlan PLAN;
bool PrepareFoldseekPlan(const FoldseekOptions& options, std::string* reason);

// MMseqs2's parameter singleton and the plan are the process's: threads parse and read them under this
std::recursive_mutex& FoldseekParamsMutex();

// Shared with the coarse alignment: clearing a command's set flags before a parse, splitting an argument string.
void FoldseekClearSetFlags(const Command& command);
std::vector<std::string> FoldseekTokens(const std::string& text);

#endif// __FoldseekPlan_h__
