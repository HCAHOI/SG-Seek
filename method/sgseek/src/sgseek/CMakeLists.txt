# sgseek as a shared library, libsgseek.so, called in its caller's process (src/algorithms/sgseek/engine.py)
file(TO_NATIVE_PATH "${CMAKE_INSTALL_PREFIX}/${LOCALSTATEDIR}" SGSEEKSTATEDIRNAT)
string(REGEX REPLACE "([\\])" "\\\\\\1" SGSEEKSTATEDIRNAT "${SGSEEKSTATEDIRNAT}")

add_library( sgseeklib SHARED sgseek.cpp )
set_target_properties( sgseeklib PROPERTIES OUTPUT_NAME sgseek CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET sgseeklib APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/sgseeklib.map)
set_target_properties( mycu PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories( sgseeklib PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR} )
target_compile_definitions( sgseeklib PUBLIC
	SGSEEK_INSTALL_DIR=${CMAKE_INSTALL_PREFIX}
	SGSEEKSTATEDIR=${SGSEEKSTATEDIRNAT}
)
target_link_libraries( sgseeklib PUBLIC mycu mympbase genp coarse polish prefilter foldseek util Threads::Threads)
target_link_options( sgseeklib PRIVATE -Wl,-Bsymbolic -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/sgseeklib.map)
install(TARGETS sgseeklib DESTINATION lib)
