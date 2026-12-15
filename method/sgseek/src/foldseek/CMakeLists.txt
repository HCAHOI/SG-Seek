# Foldseek in this process as library code.
add_library(foldseek STATIC FoldseekPlan.cpp)
# The include directories, flags and definitions mmseqs gives a target derived from its framework (its bundled
# libraries among them), the way Foldseek's own targets get them.
list(APPEND CMAKE_MODULE_PATH ${SGSEEK_FOLDSEEK_SOURCE}/lib/mmseqs/cmake)
include(MMseqsSetupDerivedTarget)
mmseqs_setup_derived_target(foldseek)
target_include_directories(foldseek PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${SGSEEK_FOLDSEEK_SOURCE}/src
    ${SGSEEK_FOLDSEEK_SOURCE}/src/commons
    ${SGSEEK_FOLDSEEK_SOURCE}/src/strucclustutils
    ${SGSEEK_FOLDSEEK_SOURCE}/src/workflow
    ${SGSEEK_FOLDSEEK_SOURCE}/lib
    ${SGSEEK_FOLDSEEK_SOURCE}/lib/3di
)
target_link_libraries(foldseek foldseek-framework mmseqs-framework util)
