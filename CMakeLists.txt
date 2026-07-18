cmake_minimum_required(VERSION 3.27)
project(pybhc)

set(CMAKE_CXX_STANDARD 17)

find_package(Threads REQUIRED)
add_subdirectory(extern/pybind11)

# Build bellhopcuda via ExternalProject so it runs in its own CMake invocation.
# bellhopcuda's CMakeLists uses CMAKE_SOURCE_DIR throughout, assuming it is the
# top-level project.  ExternalProject gives it a clean build tree where that
# assumption holds, without requiring any changes to the submodule.
include(ExternalProject)

set(BHC_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/bellhopcuda-build)
# bellhopcuda's CMake sets CMAKE_ARCHIVE_OUTPUT_DIRECTORY to ${CMAKE_SOURCE_DIR}/bin,
# which in ExternalProject context is its own source root, not the binary dir.
set(BHC_STATIC_LIB ${CMAKE_CURRENT_SOURCE_DIR}/extern/bellhopcuda/bin/libbellhopcxxstatic.a)

ExternalProject_Add(bellhopcuda_ext
    SOURCE_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/extern/bellhopcuda
    BINARY_DIR  ${BHC_BINARY_DIR}
    CMAKE_ARGS
        -DBHC_ENABLE_CUDA=OFF
        -DBHC_BUILD_EXAMPLES=OFF
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}
    BUILD_COMMAND
        ${CMAKE_COMMAND} --build ${BHC_BINARY_DIR} --target bellhopcxxstatic
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS ${BHC_STATIC_LIB}
)

# Wrap the built static library as an IMPORTED target so _pybhc can link it.
add_library(bellhopcxxstatic STATIC IMPORTED GLOBAL)
add_dependencies(bellhopcxxstatic bellhopcuda_ext)
set_target_properties(bellhopcxxstatic PROPERTIES
    IMPORTED_LOCATION ${BHC_STATIC_LIB}
    INTERFACE_INCLUDE_DIRECTORIES
        "${CMAKE_CURRENT_SOURCE_DIR}/extern/bellhopcuda/include;\
${CMAKE_CURRENT_SOURCE_DIR}/extern/bellhopcuda/glm"
    INTERFACE_LINK_LIBRARIES Threads::Threads
)

pybind11_add_module(_pybhc src/pybhc.cpp)
target_link_libraries(_pybhc PRIVATE bellhopcxxstatic)
install(TARGETS _pybhc DESTINATION pybhc)
