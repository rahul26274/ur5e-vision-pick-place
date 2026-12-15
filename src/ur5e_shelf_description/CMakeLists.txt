cmake_minimum_required(VERSION 3.8)
project(ur5e_shelf_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf config worlds DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/generate_world.py DESTINATION lib/${PROJECT_NAME})

ament_package()
