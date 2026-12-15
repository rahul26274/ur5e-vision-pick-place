cmake_minimum_required(VERSION 3.8)
project(ur5e_pick_place_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Order.msg"
  "msg/OrderStatus.msg"
  "msg/ItemPose.msg"
  "srv/DetectItems.srv"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_package()
