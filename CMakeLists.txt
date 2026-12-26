cmake_minimum_required(VERSION 3.28)

# One GPU: the N1X (compute capability 12.1). The 'a' target unlocks the FP4 block-scaled tensor-core instructions.
set(CMAKE_CUDA_ARCHITECTURES "121a-real" CACHE STRING "CUDA architecture" FORCE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
# The C and C++ runtime linked in too (/MT, also for CUDA's host code): the programs need no Visual C++
# Redistributable on another laptop, only Windows' own DLLs.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

project(nibbler LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(MSVC)
# Host code: full optimisation, no RTTI, warnings are errors. /GL + /LTCG let the linker inline across files.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/Ob3> $<$<COMPILE_LANGUAGE:CXX>:/Oi>
    $<$<COMPILE_LANGUAGE:CXX>:/Gy> $<$<COMPILE_LANGUAGE:CXX>:/Gw> $<$<COMPILE_LANGUAGE:CXX>:/GL>
    $<$<COMPILE_LANGUAGE:CXX>:/GR-> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor> $<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/WX>)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
add_link_options(/LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO)
else()
# Linux, for the DGX Spark (GB10: the N1X's GPU and cores under Linux), built by build.sh with GCC 14 on aarch64.
# The same intent as the MSVC flags: full optimisation, no RTTI, unused code dropped at link time.
# -fsigned-char: char is signed with MSVC on Arm64 and unsigned with GCC on aarch64; the sources were written and
# measured with the signed one (comparisons of bytes, the tokenizer, the JSON scanner), so Linux gets the same.
# NIBBLER_MCPU: the cores to compile for. "native" is right when the machine that builds is the one that runs, and
# when a laptop with the N1X builds for the DGX Spark (the same cores).
set(NIBBLER_MCPU "native" CACHE STRING "GCC -mcpu value for the host code")
# No source is a C++ module: without this CMake has GCC scan every file for modules before it compiles one.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# NIBBLER_OPT: the optimisation level, a variable so that another one can be measured against it.
set(NIBBLER_OPT "-O2" CACHE STRING "GCC optimisation level for the host code")
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:${NIBBLER_OPT}> $<$<COMPILE_LANGUAGE:CXX>:-mcpu=${NIBBLER_MCPU}>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti> $<$<COMPILE_LANGUAGE:CXX>:-fsigned-char>
    # GCC fuses a*b+c into one fma unless told not to (its default for C++ is -ffp-contract=fast); MSVC does not.
    # Host arithmetic must round as it does on Windows: kern_qsa_tests failed 6 of 134 checks against its host
    # twin without this and passes with it (2026-12-19). The same for the host code nvcc hands to GCC.
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections> $<$<COMPILE_LANGUAGE:CXX>:-fdata-sections>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    # #pragma warning(...) lines are for MSVC
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>
    # {.ensure_ascii = false} leaves the other members to their defaults on purpose; GCC's -Wextra calls that out
    # for every designated initialiser (77 times in src/json's users alone).
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-missing-field-initializers>
    # A note, not a warning: GCC says how an ABI of older GCC versions passed some types; one binary, one compiler.
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-psabi>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsigned-char> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unknown-pragmas>)
# The C++ runtime linked in, as /MT does on Windows: the programs need only glibc and the GPU driver where they run.
add_link_options(-static-libstdc++ -static-libgcc -Wl,--gc-sections)
find_package(Threads REQUIRED)
link_libraries(Threads::Threads)
endif()
# A release build for other laptops (tools/release/build-release.ps1): no development folders compiled in
# (src/model/paths.h) and no -lineinfo, whose line tables carry the source files' full paths.
option(NIBBLER_RELEASE "Build for other laptops: no development folders, no CUDA line info" OFF)
if(NIBBLER_RELEASE)
    add_compile_definitions(NIBBLER_RELEASE)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
# Exact arithmetic (design A1): no contraction of a*b+c into one rounding unless the code asks for fmaf.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# Headers are included from the project root: #include "src/text/tokenizer.h"
include_directories(${CMAKE_SOURCE_DIR})
# Code by others is listed in third_party/README.md; its headers are included from the root as well
# ("third_party/stb/stb_image.h").
find_package(CUDAToolkit REQUIRED)

# Diagnostic builds only. The normal build contains no probe hooks or extra graph nodes.
option(NIBBLER_ENABLE_PROBES "Compile opt-in decode and QSA probes" OFF)
if(NIBBLER_ENABLE_PROBES)
    add_compile_definitions(NIBBLER_ENABLE_PROBES)
endif()

include(components.cmake)
set(FP4_COMPONENTS "all" CACHE STRING "component folders joined with +, or all")
if(FP4_COMPONENTS STREQUAL "all")
    set(fp4_components ${FP4_ALL_COMPONENTS})
else()
    string(REPLACE "+" ";" fp4_components "${FP4_COMPONENTS}")
endif()
foreach(component ${fp4_components})
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/${component}/CMakeLists.txt)
        message(FATAL_ERROR "component '${component}' has no CMakeLists.txt")
    endif()
    add_subdirectory(${component})
endforeach()
