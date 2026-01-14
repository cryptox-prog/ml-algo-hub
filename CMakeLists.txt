cmake_minimum_required(VERSION 3.10)
project(MLALGOHUB)

set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED EXAMPLE_NAME)
    set(EXAMPLE_NAME test_lin_reg)
endif()

set(CPP_DIR ${CMAKE_SOURCE_DIR}/cpp)
set(SRC_DIR ${CPP_DIR}/src)
set(INCLUDE_DIR ${CPP_DIR}/include)
set(EXAMPLES_DIR ${CPP_DIR}/examples)

set(EXAMPLES_SRC "${EXAMPLES_DIR}/${EXAMPLE_NAME}.cpp")

file(GLOB SRC_FILES "${SRC_DIR}/*.cpp")

add_executable(run_test ${EXAMPLES_SRC} ${SRC_FILES})
target_include_directories(run_test PRIVATE ${INCLUDE_DIR})
# cmake -DEXAMPLE_NAME=test_lin_reg -B build && cmake --build build && ./build/run_test