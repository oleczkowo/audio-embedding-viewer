cmake_minimum_required(VERSION 3.12)
project(audio_embedding_browser)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

find_package(Python COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG)

pybind11_add_module(algorithms_cpp
    src/cpp/bind.cpp
)

target_include_directories(algorithms_cpp PRIVATE
    src/cpp/algorithms/headers
)