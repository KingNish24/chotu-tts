cmake_minimum_required(VERSION 3.16)
project(chotu_ctts LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED OFF)

add_executable(ctts_cli
    ctts_engine.cpp
    main.cpp
)
target_include_directories(ctts_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
    target_compile_options(ctts_cli PRIVATE /O2 /arch:AVX2)
else()
    target_compile_options(ctts_cli PRIVATE -O3 -march=native -Wall -Wextra)
endif()
