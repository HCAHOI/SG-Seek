// A structure database written without 3Di (StructureDB.cpp)
#ifndef __StructureDB_h__
#define __StructureDB_h__

#include <string>
#include <vector>

struct StructureDBCounts { long long files = 0, incorrect = 0, tooshort = 0, notprotein = 0, entries = 0; };

// The database at out from inputs (one directory, read recursively, or structure files)
long long WriteStructureDB(const std::vector<std::string>& inputs, const std::string& out, int threads,
                           StructureDBCounts* counts, std::string* why);

#endif// __StructureDB_h__
