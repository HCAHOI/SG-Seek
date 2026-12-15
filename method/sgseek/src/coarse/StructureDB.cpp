// A structure database without 3Di
#include "StructureDB.h"

#include "GemmiWrapper.h"
#include "Coordinate16.h"
#include "DBWriter.h"
#include "LocalParameters.h"
#include "Util.h"
#include "FileUtil.h"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <utility>

#ifdef OPENMP
#include <omp.h>
#endif

namespace {

struct ChainRecord {
    std::string aa, header, ca;
    unsigned int model = 0;
};

struct FileRecord {
    bool read = false;
    bool models = false;   // more than one model
    std::string stem;      // the file's name without its extensions, as createdb's source names it
    std::vector<ChainRecord> chains;
    size_t tooshort = 0, notprotein = 0;
};

// createdb's name without a compression extension, then without the format's
std::string WithoutCompression(const std::string& name)
{
    if(Util::endsWith(".gz", name) || Util::endsWith(".zstd", name) || Util::endsWith(".zst", name))
        return Util::remove_extension(Util::remove_extension(name));
    return Util::remove_extension(name);
}

void ReadFile(const std::string& path, GemmiWrapper& structure, FileRecord& out)
{
    out.read = structure.load(path, false, GemmiWrapper::Format::Detect, GemmiWrapper::CompressionFormat::Detect);
    if(!out.read) return;
    out.models = structure.modelCount > 1;
    const float maskBfactor = 0.0f;  // createdb's --mask-bfactor-threshold
    for(size_t ch = 0; ch < structure.chain.size(); ch++) {
        const size_t start = structure.chain[ch].first, end = structure.chain[ch].second, L = end - start;
        if(L <= 3) { out.tooshort++; continue; }
        bool allx = true;
        for(size_t pos = 0; pos < L && allx; pos++) {
            const char a = structure.ami[start + pos];
            allx = (a == 'X' || a == 'x');
        }
        if(allx) { out.notprotein++; continue; }
        ChainRecord rec;
        rec.aa.reserve(L + 1);
        // createdb reads the B-factor at the chain's position, not the structure's (writeStructureEntry)
        for(size_t pos = 0; pos < L; pos++)
            rec.aa.push_back(structure.ca_bfactor[pos] < maskBfactor? (char)tolower(structure.ami[start + pos]):
                             structure.ami[start + pos]);
        rec.aa.push_back('\n');
        std::string& header = rec.header;
        header.append(WithoutCompression(structure.names[ch]));
        if(structure.modelCount > 1) {  // --model-name-mode 0
            header.append("_MODEL_");
            header.append(SSTR(structure.modelIndices[ch]));
        }
        if(structure.names.size() > 1) {  // --chain-name-mode 0 (auto)
            header.push_back('_');
            header.append(structure.chainNames[ch]);
        }
        if(!structure.title.empty()) { header.push_back(' '); header.append(structure.title); }
        else if(!structure.chainDescriptions[ch].empty()) { header.push_back(' '); header.append(structure.chainDescriptions[ch]); }
        header.push_back('\n');
        rec.model = structure.modelIndices[ch];
        if(out.stem.empty()) out.stem = Util::remove_extension(WithoutCompression(structure.names[ch]));
        // --coord-store-mode 2: CA as int16 differences, as floats where one overflows
        std::vector<int8_t> camol((L - 1) * 3 * sizeof(int16_t) + 3 * sizeof(float) + 1 * sizeof(uint8_t));
        int16_t* f16 = reinterpret_cast<int16_t*>(camol.data());
        double* ca = (double*)(structure.ca.data() + start);
        if(Coordinate16::convertToDiff16(L, ca + 0, f16) || Coordinate16::convertToDiff16(L, ca + 1, f16 + 1 * (L + 1)) ||
           Coordinate16::convertToDiff16(L, ca + 2, f16 + 2 * (L + 1))) {
            std::vector<float> f32(3 * L);
            for(size_t pos = 0; pos < L; pos++) {
                const Vec3& v = structure.ca[start + pos];
                f32[0 * L + pos] = std::isnan(v.x)? 0.0: v.x;
                f32[1 * L + pos] = std::isnan(v.y)? 0.0: v.y;
                f32[2 * L + pos] = std::isnan(v.z)? 0.0: v.z;
            }
            rec.ca.assign(reinterpret_cast<const char*>(f32.data()), 3 * L * sizeof(float));
        } else {
            rec.ca.assign(reinterpret_cast<const char*>(camol.data()), (L - 1) * 3 * sizeof(uint16_t) + 3 * sizeof(float) + 1 * sizeof(uint8_t));
        }
        out.chains.push_back(std::move(rec));
    }
}

// createdb's input list: a directory's files (recursively), else the files given; sorted
bool InputFiles(const std::vector<std::string>& given, std::vector<std::string>& files, std::string* why)
{
    files.clear();
    if(given.size() == 1 && FileUtil::directoryExists(given[0].c_str())) {
        std::vector<std::string> dirs(1, given[0]);
        while(!dirs.empty()) {
            const std::string dir = dirs.back();
            dirs.pop_back();
            DIR* handle = opendir(dir.c_str());
            if(!handle) continue;
            while(dirent* entry = readdir(handle)) {
                const std::string name(entry->d_name);
                if(name == "." || name == "..") continue;
                const std::string full = dir + "/" + name;
                struct stat info;
                stat(full.c_str(), &info);
                if(info.st_mode & S_IFDIR) dirs.push_back(full);
                else files.push_back(full);
            }
            closedir(handle);
        }
    } else {
        for(const std::string& f: given) {
            if(FileUtil::directoryExists(f.c_str())) { if(why) *why = "only one directory, or files: " + f; return false; }
            if(Util::endsWith(".tar", f) || Util::endsWith(".tar.gz", f) || Util::endsWith(".tgz", f) ||
               Util::endsWith(".tsv", f) || FileUtil::fileExists((f + ".dbtype").c_str())) {
                if(why) *why = "structure files only (no archive, list or database): " + f;
                return false;
            }
            files.push_back(f);
        }
    }
    std::sort(files.begin(), files.end());
    return true;
}

}// namespace

long long WriteStructureDB(const std::vector<std::string>& inputs, const std::string& out, int threads,
                           StructureDBCounts* counts, std::string* why)
{
    std::vector<std::string> files;
    if(!InputFiles(inputs, files, why)) return -1;
    if(files.empty()) { if(why) *why = "no structure files"; return -1; }
    threads = std::max(threads, 1);
    DBWriter aadbw(out.c_str(), (out + ".index").c_str(), 1, 0, Parameters::DBTYPE_AMINO_ACIDS);
    DBWriter hdbw((out + "_h").c_str(), (out + "_h.index").c_str(), 1, 0, Parameters::DBTYPE_GENERIC_DB);
    DBWriter cadbw((out + "_ca").c_str(), (out + "_ca.index").c_str(), 1, 0, LocalParameters::DBTYPE_CA_ALPHA);
    aadbw.open(); hdbw.open(); cadbw.open();
    std::string lookup, source;
    std::map<std::pair<size_t, unsigned int>, size_t> filenumber;  // (file, model) -> the source's number
    bool models = false;
    std::vector<std::pair<size_t, unsigned int>> sources;
    std::vector<std::string> stems(files.size());
    StructureDBCounts c;
    unsigned int key = 0;
    // a block of files read in parallel, then written in order
    const size_t block = 4096;
    std::vector<FileRecord> recs;
    for(size_t first = 0; first < files.size(); first += block) {
        const size_t n = std::min(block, files.size() - first);
        recs.assign(n, FileRecord());
#pragma omp parallel num_threads(threads)
        {
            GemmiWrapper structure;
#pragma omp for schedule(dynamic, 8)
            for(size_t i = 0; i < n; i++) ReadFile(files[first + i], structure, recs[i]);
        }
        for(size_t i = 0; i < n; i++) {
            FileRecord& r = recs[i];
            c.files++;
            if(!r.read) { c.incorrect++; continue; }
            c.tooshort += r.tooshort; c.notprotein += r.notprotein;
            models = models || r.models;
            stems[first + i] = r.stem;
            for(ChainRecord& ch: r.chains) {
                aadbw.writeData(ch.aa.data(), ch.aa.size(), key, 0);
                hdbw.writeData(ch.header.data(), ch.header.size(), key, 0);
                cadbw.writeData(ch.ca.data(), ch.ca.size(), key, 0);
                const std::pair<size_t, unsigned int> id(first + i, ch.model);
                auto found = filenumber.find(id);
                size_t number;
                if(found == filenumber.end()) {
                    number = filenumber.size();
                    filenumber.emplace(id, number);
                    sources.push_back(id);
                } else number = found->second;
                lookup.append(SSTR(key)); lookup.push_back('\t');
                lookup.append(Util::parseFastaHeader(ch.header.c_str())); lookup.push_back('\t');
                lookup.append(SSTR(number)); lookup.push_back('\n');
                key++;
            }
            r = FileRecord();
        }
    }
    aadbw.close(true); hdbw.close(true); cadbw.close(true);
    for(size_t s = 0; s < sources.size(); s++) {
        std::string name = FileUtil::baseName(stems[sources[s].first]);
        if(models) { name.append("_MODEL_"); name.append(SSTR(sources[s].second)); }
        source.append(SSTR(s)); source.push_back('\t'); source.append(name); source.push_back('\n');
    }
    for(const auto& part: {std::make_pair(out + ".lookup", &lookup), std::make_pair(out + ".source", &source)}) {
        FILE* f = fopen(part.first.c_str(), "w");
        if(!f || fwrite(part.second->data(), 1, part.second->size(), f) != part.second->size() || fclose(f) != 0) {
            if(why) *why = "cannot write " + part.first;
            return -1;
        }
    }
    c.entries = key;
    if(counts) *counts = c;
    if(key == 0) { if(why) *why = "no structures in the input"; return -1; }
    return (long long)key;
}
