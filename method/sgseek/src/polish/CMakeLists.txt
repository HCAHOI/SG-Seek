# The polish's own code in sgseek: the graph walk (GraphWalk.h) and its graph's loader.
add_library(polish STATIC GraphWalk.cpp)
target_include_directories(polish PRIVATE ${CMAKE_SOURCE_DIR})
# prefilter: the .npy header reader (Letters.h).
target_link_libraries(polish prefilter util)
