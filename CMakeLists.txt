cmake_minimum_required(VERSION 3.26...3.31)
project(kasm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core STABLE_ABI NB_STATIC
  src/cpp/module.cpp src/cpp/burden.cpp src/cpp/covar.cpp src/cpp/fit.cpp src/cpp/linalg.cpp
  src/cpp/panel.cpp src/cpp/sweep.cpp)
if(NOT MSVC)
  target_compile_options(_core PRIVATE -O3 -fopenmp-simd)
endif()
install(TARGETS _core LIBRARY DESTINATION kasm)
