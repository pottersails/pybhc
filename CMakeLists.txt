cmake_minimum_required(VERSION 3.27)
project(pybhc)

set(CMAKE_CXX_STANDARD 17)

add_subdirectory(extern/pybind11)
add_subdirectory(extern/bellhopcuda)

pybind11_add_module(pybhc src/pybhc.cpp)
target_link_libraries(pybhc PRIVATE bellhopcxxlib)
target_include_directories(pybhc PRIVATE extern/bellhopcuda/include)
