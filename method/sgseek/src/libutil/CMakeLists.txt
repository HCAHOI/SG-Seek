# Modified for SG-Seek, 2026.
# Create a library with the listed source files. Any number of sources could be listed here.
add_library( util STATIC 
	msg.cpp
	myexception.cpp
	alpha.cpp
	myfiler.cpp
	CLOptions.cpp
)

# Make sure the compiler can find include files for the library when other libraries or executables link to it
target_include_directories( util PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
