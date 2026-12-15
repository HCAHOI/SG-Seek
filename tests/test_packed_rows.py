"""Packed pair dispatch (CuBatch::ProcessPackedPairset) runs every kernel of sgseek's superposition search over one row
of reference fields, each field's query read through the field table (fields.cuh PQ) and the frg3 score matrix's rows
through BtckRow. A kernel the full search launches (the B2 profile's list) that still reads its query by row number, or
offsets a matrix row by the query's position in the pairset, would read query 0's data for every field, or write past a matrix
sized for the longest query, without any error: this checks the source."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "method/sgseek/src/libmycu"

# the kernels the search without starts launches beyond the started path's
SEARCH_KERNELS = [
    "FindGaplessAlignedFragment", "FragmentBasedAlignmentRefinement", "tile_dp",
    "ProduceAlignmentUsingDynamicIndex2", "CalcScoresSWFTWarp", "CalcCCMatrices64_SWFTscan",
    "CalcCCMatrices64LocallyAligned64", "CalcLocalSimilarity2_frg2",
    "CopyCCDataToWrkMem2_frg2", "CopyCCDataToWrkMem2_SWFTscan", "CopyTfmMtsFromWrkMem2", "InitCCData",
    "SaveBestScoreAmongBests", "SaveBestScoreAndTM", "SaveTopNScoresAndTMsAmongBests",
    "SortBestDPscoresAndTMsAmongDPswifts", "CalcTfmMatrices_DynamicOrientation",
]
ROW_READ = re.compile(r"GetQuery(?:Length|Dst|LenDst)\(\s*(?:pairset\s*,\s*)?(?:qryndx|q)\s*[,)]")


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def bodies():
    sources = {p: strip_comments(p.read_text()) for p in SRC.rglob("*.cu*")}
    for name in SEARCH_KERNELS:
        found = False
        for path, text in sources.items():
            for m in re.finditer(r"__global__[^;{]*?\b" + name + r"\s*\(", text, re.S):
                # the parameter list, then a body (a declaration ends with ';')
                depth, k = 1, m.end()
                while depth:
                    depth += {"(": 1, ")": -1}.get(text[k], 0)
                    k += 1
                rest = text[k:].lstrip()
                if not rest.startswith("{"):
                    continue
                i = k + (len(text[k:]) - len(rest))
                # to the function's closing brace at column 0 (preprocessor branches unbalance a brace count)
                j = text.find("\n}", i)
                j = len(text) if j < 0 else j
                found = True
                yield name, path, text[i:j]
        assert found, f"kernel {name} not found"


def test_no_search_kernel_reads_its_query_by_row():
    bad = [(name, path.name, m.group(0)) for name, path, body in bodies() for m in ROW_READ.finditer(body)]
    assert not bad, bad


def test_no_frg3_matrix_row_is_offset_by_the_query_pairset_position():
    for f in ("cudp/tile_dp.cu", "custgfrg/local_similarity02.cu"):
        assert "(gtoff_t)qrydst" not in strip_comments((SRC / f).read_text()), f
    text = strip_comments((SRC / "custages/covariance.cu").read_text())
    i = text.index("CalcCCMatrices64LocallyAligned64(")
    assert "(gtoff_t)qrydst" not in text[i:text.index("CopyCCDataToWrkMem2Helper(", i)]
