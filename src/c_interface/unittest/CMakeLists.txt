cmake_minimum_required(VERSION 3.14)
project(my_project)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
enable_testing()

# 1. Test executable
add_executable(rgf_c_test rgf_c_unittest.cpp)

# 2. Header path: 1 directory above
target_include_directories(rgf_c_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

# 3. Path to libNEGF_C.so: 3 directories above
set(NEGF_BUNDLE_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../../../LibNEGFCInterfaceBundle/lib")

target_link_directories(rgf_c_test PRIVATE
  "${NEGF_BUNDLE_LIB}"
)
set_target_properties(rgf_c_test PROPERTIES
  BUILD_RPATH "${NEGF_BUNDLE_LIB}"
  INSTALL_RPATH "$ORIGIN/../../../LibNEGFCInterfaceBundle/lib"
)

# 4. Link system GTest, local NEGF_C, system lapacke, and math
target_link_libraries(rgf_c_test PRIVATE
  GTest::gtest_main
  NEGF_C
  lapacke
  m
)

include(GoogleTest)
gtest_discover_tests(rgf_c_test)
