# A detected item. `pose` is the centre of the item expressed in pose.header.frame_id
# (the `world` frame); orientation is identity (items are assumed upright and axis aligned).
string name
float32 confidence
geometry_msgs/PoseStamped pose
