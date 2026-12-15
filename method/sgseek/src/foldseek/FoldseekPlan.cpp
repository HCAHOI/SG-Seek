#include "FoldseekPlan.h"

#include <cstring>
#include <sstream>
#include <mutex>
#include <string>
#include <vector>

#include "Command.h"
#include "CommandDeclarations.h"
#include "LocalCommandDeclarations.h"
#include "LocalParameters.h"
#include "FileUtil.h"
#include "MMseqsMPI.h"
#include "PrefilteringIndexReader.h"


// What Foldseek's own executable defines for its framework (foldseek.cpp); the framework reads these when it prints
// usage and when it creates its parameter singleton.
const char* binary_name = "sgseek";
const char* tool_name = "sgseek";
const char* tool_introduction = "sgseek with Foldseek's search steps as library code";
const char* main_author = "";
const char* show_extended_help = NULL;
const char* show_bash_info = NULL;
const char* index_version_compatible = "fs1";
bool hide_base_commands = true;
bool hide_base_downloads = true;
void (*initCommands)(void) = NULL;
const char* version = "foldseek e28c8d2, inside sgseek";
void initParameterSingleton() { new LocalParameters; }

// The command tables, Foldseek's own entries for the steps run here (parameter lists, database validators). Foldseek's
// executable registers them; here they are read by name.
extern std::vector<Command> baseCommands;
extern std::vector<Command> foldseekCommands;

// The workflow's own defaults for its parameters (StructureSearch.cpp, external linkage).
void setStructureSearchWorkflowDefaults(LocalParameters* p);
void setStructureSearchMustPassAlong(LocalParameters* p);

namespace {

// createParameterString writes one token per space and base64-encodes any value that would need quoting, so the string
// splits on spaces.
std::vector<std::string> Tokens(const std::string& text)
{
    std::vector<std::string> tokens;
    std::istringstream stream(text);
    std::string token;
    while(stream >> token) tokens.push_back(token);
    return tokens;
}

// Each step parses its own argument list into the one parameter singleton; a parameter the previous parse set would
// count as a duplicate, so the flags are cleared first, as a fresh process would have them.
void ClearSetFlags(const Command& command)
{
    for(MMseqsParameter* parameter: *command.params) parameter->wasSet = false;
}

}// namespace

void FoldseekClearSetFlags(const Command& command) { ClearSetFlags(command); }
std::vector<std::string> FoldseekTokens(const std::string& text) { return Tokens(text); }


namespace {

const Command* FindCommand(const char* name)
{
    for(const std::vector<Command>* table: {&foldseekCommands, &baseCommands})
        for(const Command& entry: *table)
            if(strcmp(entry.cmd, name) == 0) return &entry;
    return nullptr;
}

// The search workflow's parse of the user's options and the argument list it derives for its alignment step
// (StructureSearch.cpp), the 3Di or 3Di+AA alignment whose parameters the coarse alignment takes.
bool MakePlan(const FoldseekOptions& options, FoldseekPlan& plan, std::string* reason)
{
    auto fail = [reason](const std::string& why) { if(reason) *reason = why; return false; };
    LocalParameters& par = LocalParameters::getLocalInstance();
    MMseqsMPI::init(0, NULL);
    const Command* searchCommand = FindCommand("search");
    plan.alignCommand = FindCommand("structurealign");
    if(!searchCommand || !plan.alignCommand)
        return fail("Foldseek's command tables lack the search or its alignment step");
    // the search command's parse wants a directory for its temporary files and creates it when it is missing: the
    // caller names one that exists, and the plan writes nothing there
    if(!FileUtil::directoryExists(options.tmpdir.c_str()))
        return fail("Foldseek's parse needs an existing directory, not " + options.tmpdir);
    const std::string result = options.tmpdir + "/result";

    setStructureSearchWorkflowDefaults(&par);
    ClearSetFlags(*searchCommand);
    {
        std::vector<std::string> arguments = {options.queries, options.targets, result, options.tmpdir};
        for(const std::string& token: Tokens(options.arguments)) arguments.push_back(token);
        std::vector<const char*> argv;
        for(const std::string& argument: arguments) argv.push_back(argument.c_str());
        par.parseParameters((int)argv.size(), argv.data(), *searchCommand, true, Parameters::PARSE_VARIADIC, 0);
    }
    setStructureSearchMustPassAlong(&par);
    if((par.alignmentMode == 1 || par.alignmentMode == 2) && par.sortByStructureBits)
        par.sortByStructureBits = false;
    if(par.numIterations > 1 || par.numIterations == 0 || par.exhaustiveSearch || par.clusterSearch == 1)
        return fail("the coarse alignment takes one alignment step's parameters; iterative, exhaustive and cluster searches are not it");
    if(par.alignmentType != LocalParameters::ALIGNMENT_TYPE_3DI_AA && par.alignmentType != LocalParameters::ALIGNMENT_TYPE_3DI)
        return fail("the coarse alignment aligns with 3Di or 3Di+AA; sgseek's search supplies the TM-scores");

    plan.query = options.queries;
    plan.target = options.targets;
    const bool isIndex = PrefilteringIndexReader::searchForIndex(plan.target).empty() == false;
    plan.indexext = isIndex ? ".idx" : "";
    // the alignment step's composition-bias scale, as the workflow sets it after its prefilter's
    par.compBiasCorrectionScale = 0.5;
    plan.alignPar = par.createParameterString(par.structurealign);
    return true;
}

}// namespace

FoldseekPlan PLAN;// one plan per process, made and read under FoldseekParamsMutex

std::recursive_mutex& FoldseekParamsMutex() {static std::recursive_mutex mx; return mx;}

bool PrepareFoldseekPlan(const FoldseekOptions& options, std::string* reason)
{
    std::lock_guard<std::recursive_mutex> params(FoldseekParamsMutex());
    return MakePlan(options, PLAN, reason);
}
