# The prefilter as library code
add_library(prefilter STATIC LetterScan.cpp SegmentSearch.cpp AaPrefilter.cpp AaScan.cpp AaScore.cpp AaReference.cpp ScanGate.cpp)
# The include directories, flags and definitions mmseqs gives a target derived from its framework (its bundled
# libraries among them), the way Foldseek's own targets get them.
list(APPEND CMAKE_MODULE_PATH ${SGSEEK_FOLDSEEK_SOURCE}/lib/mmseqs/cmake)
include(MMseqsSetupDerivedTarget)
mmseqs_setup_derived_target(prefilter)
# The scan's errors past its own checks (an allocation's) reach its caller as exceptions.
if(NOT MSVC)
    set_source_files_properties(LetterScan.cpp SegmentSearch.cpp AaPrefilter.cpp AaScan.cpp AaReference.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
endif()
target_include_directories(prefilter PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${SGSEEK_FOLDSEEK_SOURCE}/src
    ${SGSEEK_FOLDSEEK_SOURCE}/src/commons
    ${SGSEEK_FOLDSEEK_SOURCE}/src/strucclustutils
    ${SGSEEK_FOLDSEEK_SOURCE}/src/workflow
    ${SGSEEK_FOLDSEEK_SOURCE}/lib
    ${SGSEEK_FOLDSEEK_SOURCE}/lib/3di
    ${SGSEEK_FOLDSEEK_SOURCE}/lib/mmseqs/lib/libmarv/src
    ${SGSEEK_FOLDSEEK_SOURCE}/lib/mmseqs/lib/tantan
)
# foldseek: the options the list's databases come in (FoldseekOptions); mycu: libmycu/cuscan.
target_link_libraries(prefilter foldseek foldseek-framework mmseqs-framework tantan util mycu genp)
