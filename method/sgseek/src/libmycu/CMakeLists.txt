# Modified for SG-Seek, 2026.
# Create a library with the listed source files.
add_library( mycu STATIC
	culayout/CuDeviceMemory.cu
	cubatch/TdCommutator.cpp
	cubatch/CuBatch.cu
	cusupsearch/cusupsearch.cu
	cusupsearch/curefine.cu
	cusupsearch/cusupsearch_frg3.cu
	cusupsearch/cusupsearch_fin.cu
	custages/covariance.cu
	custages/covariance_swift_scan.cu
	custages/transform.cu
	custages/scoring.cu
	curefine/covariance_complete.cu
	curefine/covariance_refn_complete.cu
	curefine/covariance_dp_refn_complete.cu
	custgfrg/local_similarity02.cu
	custgfrg/linear_scoring2.cu
	cudp/tile_dp.cu
	cudp/btck2match.cu
	cudp/constrained_btck2match.cu
	cudp/production_match2aln.cu
	cuss/cusecstr.cu
	cuss/ssk.cu
	cuscore/cuscore.cu
	cuscore/cucoarse.cu
	cuseg/cuseg.cu
	culetters/culetters.cu
	cubatch/starttfm.cu
	cuproc/Devices.cu
	cuproc/cuprocconf.cpp
	cuproc/JobDispatcher.cpp
)

# Make sure the compiler can find include files for the library when other libraries or executables link to it
target_include_directories( mycu PUBLIC 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

set_target_properties( mycu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# The letter scan compiled whole-program: nothing links to its device code, and under separable compilation its
# divergent-shuffle fallbacks become ABI calls that cost the kernels ~12 registers.
add_library( cuscan OBJECT cuscan/cuscan.cu )
target_include_directories( cuscan PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_sources( mycu PRIVATE $<TARGET_OBJECTS:cuscan> )

# The clustering's word index compiled whole-program as the letter scan is: nothing links to its device code, and its
# CUB kernels stay within it.
add_library( cuwords OBJECT cuwords/cuwords.cu )
target_include_directories( cuwords PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_sources( mycu PRIVATE $<TARGET_OBJECTS:cuwords> )
