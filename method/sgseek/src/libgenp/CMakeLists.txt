# Modified for SG-Seek, 2026.
# Create a library with the listed source files.
add_library( genp STATIC
	gdats/PM2DVectorFields.cpp
	gdats/PMBatchStrData.cpp
	gdats/FoldseekDBIndex.cpp
	gdats/FoldseekDBRead.cpp
	gdats/PortionReader.cpp
	goutp/TdFinalizer.cpp
)

set_source_files_properties(goutp/TdFinalizer.cpp PROPERTIES LANGUAGE CUDA)

# Make sure the compiler can find include files for the library when other libraries or executables link to it
target_include_directories( genp PUBLIC 
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
)
