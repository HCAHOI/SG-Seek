# The coarse alignment as library code
add_library(coarse STATIC CoarseAlign.cpp SeqAlign.cpp StructureDB.cpp)
list(APPEND CMAKE_MODULE_PATH ${SGSEEK_FOLDSEEK_SOURCE}/lib/mmseqs/cmake)
include(MMseqsSetupDerivedTarget)
mmseqs_setup_derived_target(coarse)
# The coarse alignment's thread must forward callback exceptions to its calling thread.
if(NOT MSVC)
    set_source_files_properties(CoarseAlign.cpp SeqAlign.cpp StructureDB.cpp PROPERTIES COMPILE_OPTIONS "-fexceptions")
endif()
target_include_directories(coarse PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${SGSEEK_FOLDSEEK_SOURCE}/src
    ${SGSEEK_FOLDSEEK_SOURCE}/src/commons
    ${SGSEEK_FOLDSEEK_SOURCE}/src/strucclustutils
    ${SGSEEK_FOLDSEEK_SOURCE}/src/workflow
    ${SGSEEK_FOLDSEEK_SOURCE}/lib
    ${SGSEEK_FOLDSEEK_SOURCE}/lib/3di
)
# prefilter: the streamed list; foldseek: the plan and the CPU fallback; mycu: libmycu/cuscore.
target_link_libraries(coarse prefilter foldseek foldseek-framework mmseqs-framework util mycu genp)
