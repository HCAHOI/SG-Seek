// Modified for SG-Seek, 2026.
/* sgseek's options (a session's, sgseek_open): the options as a table,* its parser and the usage text made
 * from it. */
#ifndef __sgseek_options_h__
#define __sgseek_options_h__

#include <errno.h>
#include <stdlib.h>
#include <string>
#include <vector>

#include "libutil/msg.h"

// An option: its name after - or --; the one value it takes ("" a flag, which takes none; nullptr any value); where the
// value goes (a flag's is "1"; nullptr: nowhere); its line of the usage text.
struct Option {
    const char* name;
    const char* only;
    std::string* value;
    const char* help;
};

// The usage text, from the options.
inline std::string Usage(const char* program, const char* version, const std::vector<Option>& options)
{
    (void)program;
    std::string text = std::string("\nsgseek ") + version + ", the structure alignment of SG-Seek's index and search, "
        "based on GTalign\n(C)2021-2026 Mindaugas Margelevicius, Institute of Biotechnology, Vilnius University\n\n"
        "A session's options (sgseek_open): the search's\n  --qrs=<queries> --rfs=<representatives> -o <directory> "
        "--foldseek-args=<args> --hits-table=<path> --nominate-tm=<t> --entrance-union=<n> [<options>]\nor the index "
        "build's alignment's\n  --qrs=<database> --rfs=<database> --foldseek-args=<args> [<options>]\n\n";
    for(const Option& o: options) {
        std::string head = std::string(o.name[1]? "--": "-") + o.name + (!o.only? "=<value>": *o.only? "=": "");
        head += o.only? o.only: "";
        text += head + (head.size() < 30? std::string(30 - head.size(), ' '): "\n" + std::string(30, ' ')) + o.help + "\n";
    }
    return text;
}

// The command line into the options' values: --name=value, --name value or -name value (one dash or two), -v alone;
// "--" ends it.
inline bool ParseOptions(int argc, char* argv[], const std::vector<Option>& options)
{
    for(int i = 1; i < argc; i++) {
        const std::string word = argv[i];
        if(word == "--") break;
        const size_t dashes = word.compare(0, 2, "--") == 0? 2: word.compare(0, 1, "-") == 0? 1: 0;
        const size_t eq = word.find('=');
        const std::string name = word.substr(dashes, eq == std::string::npos? std::string::npos: eq - dashes);
        const Option* o = nullptr;
        for(const Option& option: options) if(dashes && name == option.name) o = &option;
        if(!o) { error(("Unrecognized option or argument " + word + "; -h lists the options.").c_str()); return false; }
        const std::string as = std::string(o->name[1]? "--": "-") + o->name;
        std::string value = "1";
        if(o->only && !*o->only) {
            if(eq != std::string::npos) { error(("Option " + as + " takes no value.").c_str()); return false; }
        }
        else if(eq != std::string::npos) value = word.substr(eq + 1);
        else if(i + 1 < argc && argv[i + 1][0] && argv[i + 1][0] != '-') value = argv[++i];
        else if(name != "v") { error(("Option " + as + " takes a value.").c_str()); return false; }
        if(o->only && *o->only && value != o->only) {
            error(("Option " + as + " takes " + o->only + " only.").c_str());
            return false;
        }
        if(o->value) *o->value = value;
    }
    return true;
}

// An option's value as a number (strtol's, or strtof's); false with an error when it is not one.
inline bool Number(const std::string& text, const char* option, double* into, bool integer = false)
{
    char* end = nullptr;
    errno = 0;
    *into = integer? (double)strtol(text.c_str(), &end, 10): (double)strtof(text.c_str(), &end);
    if(!errno && !*end) return true;
    error((std::string("Invalid argument of option ") + option + ".").c_str());
    return false;
}

#endif// __sgseek_options_h__
