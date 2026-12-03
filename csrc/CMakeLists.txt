include(utils.cmake)
append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
set(PYTHON_SUPPORTED_VERSIONS "3.10" "3.11")
find_package(pybind11 REQUIRED)

option(USE_HIXL "Build HIXL transfer channel instead of HCCL (for CANN >= 8.5)" OFF)
option(USE_HCOMM_ONESIDED "Build hcomm one-sided transfer channel (stream-aware)" OFF)

if(USE_HIXL)
  message(STATUS "USE_HIXL=ON: building hixl_npu_comms (skipping hccl)")
  add_subdirectory(hixl)
else()
  message(STATUS "USE_HIXL=OFF: building hccl_npu_comms (skipping hixl)")
  add_subdirectory(hccl)
endif()

if(USE_HCOMM_ONESIDED)
  message(STATUS "USE_HCOMM_ONESIDED=ON: building hcomm_onesided module")
  add_subdirectory(hcomm_onesided)
endif()

message("TORCH_NPU_PATH is ${TORCH_NPU_PATH}")

file(GLOB SRC_FILES
${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
${CMAKE_CURRENT_SOURCE_DIR}/common/*.cpp)

find_package(Torch REQUIRED)

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/common
  ${pybind11_INCLUDE_DIRS}
  ${PYTHON_INCLUDE_PATH}
  ${TORCH_INCLUDE_DIRS}
  ${TORCH_NPU_PATH}/include
  ${ASCEND_CANN_PACKAGE_PATH}/include
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/ascendc/include
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include/experiment/platform
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include/experiment/ascend_hal
  ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include/experiment/platform
  ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include/experiment/ascend_hal
)


set(
  INCLUDES
  ${TORCH_INCLUDE_DIRS}
  ${TORCH_NPU_PATH}/include
  ${ASCEND_CANN_PACKAGE_PATH}/include
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/ascendc/include
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include/experiment/platform
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include/experiment/ascend_hal
)

set(PYMODULE_FILES 
    ${SRC_FILES}
    graph/sparse_prefetch_gate.cpp
    graph/host_dma.cpp
)

set_property(SOURCE graph/sparse_prefetch_gate.cpp graph/host_dma.cpp PROPERTY
  INCLUDE_DIRECTORIES "${ASCEND_CANN_PACKAGE_PATH}/include")
pybind11_add_module(c_ops ${PYMODULE_FILES})
