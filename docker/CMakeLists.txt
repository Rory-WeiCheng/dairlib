# Builds only what the ICRA 2024 adaptive C3 paper needs from dairlib, against a
# binary release of Drake.  Upstream builds with Bazel and compiles Drake itself.
#   cmake -S docker -B build -DDAIRLIB_DIR=<checkout of the admm_adaptive branch>
cmake_minimum_required(VERSION 3.16)
project(dairlib_adaptive_c3 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # as upstream's "build -c opt"
endif()

set(DAIRLIB_DIR "" CACHE PATH "dairlib source tree")
find_package(drake CONFIG REQUIRED)
find_package(gflags REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenMP REQUIRED)
get_filename_component(DRAKE_PREFIX "${drake_DIR}/../../.." ABSOLUTE)

# C++ code of the LCM messages
set(GEN ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN})
file(GLOB LCM_FILES ${DAIRLIB_DIR}/lcmtypes/*.lcm)
execute_process(
  COMMAND ${DRAKE_PREFIX}/bin/lcm-gen --cpp --cpp-std=c++11 --cpp-hpath ${GEN} ${LCM_FILES}
  RESULT_VARIABLE LCM_RESULT)
if(NOT LCM_RESULT EQUAL 0)
  message(FATAL_ERROR "lcm-gen failed")
endif()

# Some upstream files include Drake through a Bazel output path.
set(BAZEL_PATH ${GEN}/external/drake/tools/install/libdrake/_virtual_includes/drake_shared_library)
file(MAKE_DIRECTORY ${BAZEL_PATH})
file(CREATE_LINK ${DRAKE_PREFIX}/include/drake ${BAZEL_PATH}/drake SYMBOLIC)

set(FRANKA examples/franka_trajectory_following)
set(SOURCES
  common/eigen_utils.cc common/file_utils.cc common/find_resource.cc
  multibody/com_pose_system.cc multibody/multibody_utils.cc
  multibody/geom_geom_collider.cc multibody/view_frame.cc
  multibody/kinematic/distance_evaluator.cc
  multibody/kinematic/fixed_joint_evaluator.cc
  multibody/kinematic/kinematic_evaluator.cc
  multibody/kinematic/kinematic_evaluator_set.cc
  multibody/kinematic/world_point_evaluator.cc
  solvers/constraint_factory.cc solvers/c3.cc solvers/c3_miqp.cc
  solvers/lcs.cc solvers/lcs_factory.cc solvers/lcs_factory_franka.cc
  solvers/lcs_factory_franka_cvx.cc solvers/lcs_factory_franka_cvx_ref.cc
  solvers/learning_data.cc
  systems/robot_lcm_systems.cc systems/system_utils.cc
  systems/framework/output_vector.cc systems/framework/timestamped_vector.cc
  systems/primitives/subvector_pass_through.cc
  systems/controllers/c3_controller_franka.cc
  systems/controllers/data_generator.cc
  systems/controllers/impedance_controller.cc
  ${FRANKA}/systems/gravity_compensator.cc
  ${FRANKA}/systems/c3_trajectory_source.cc
  ${FRANKA}/systems/c3_state_estimator.cc
  ${FRANKA}/systems/robot_output_passthrough.cc)
list(TRANSFORM SOURCES PREPEND ${DAIRLIB_DIR}/)

add_library(dairlib_c3 STATIC ${SOURCES})
# GEN comes first: the tree has an outdated copy of lcmt_ball_position.hpp.
target_include_directories(dairlib_c3 PUBLIC
  ${GEN} ${DAIRLIB_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/shims)
target_link_libraries(dairlib_c3 PUBLIC
  drake::drake gflags yaml-cpp OpenMP::OpenMP_CXX stdc++fs)

# lcm_control_demo reads its state from C3_STATE_ESTIMATE instead of
# FRANKA_STATE_ESTIMATE.  The demo relays that channel at the rate wanted for C3.
file(READ ${DAIRLIB_DIR}/${FRANKA}/lcm_control_demo.cc CONTROL_DEMO)
string(REPLACE "\"FRANKA_STATE_ESTIMATE\"" "\"C3_STATE_ESTIMATE\""
       CONTROL_DEMO "${CONTROL_DEMO}")
file(WRITE ${GEN}/lcm_control_demo.cc "${CONTROL_DEMO}")
add_executable(lcm_control_demo ${GEN}/lcm_control_demo.cc)
target_link_libraries(lcm_control_demo dairlib_c3)
install(TARGETS lcm_control_demo DESTINATION bin)

add_executable(state_relay state_relay.cc)
target_link_libraries(state_relay lcm::lcm)
target_include_directories(state_relay PRIVATE ${GEN})
install(TARGETS state_relay DESTINATION bin)

foreach(program simulate_franka_lcm lcm_data_generator
                run_c3_impedance_experiment run_state_estimator)
  add_executable(${program} ${DAIRLIB_DIR}/${FRANKA}/${program}.cc)
  target_link_libraries(${program} dairlib_c3)
  install(TARGETS ${program} DESTINATION bin)
endforeach()

add_executable(cartpole_c3 cartpole_c3.cc)
target_link_libraries(cartpole_c3 dairlib_c3)
install(TARGETS cartpole_c3 DESTINATION bin)
