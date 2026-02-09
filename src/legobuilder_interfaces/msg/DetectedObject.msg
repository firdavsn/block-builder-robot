# Types of objects that can be detected on the table.
# Constants are all UPPERCASE and equal to a value.
int32 DISK=0
int32 STRIP=1


# Actual data (to be filled in when instantiated).
int32 obj_type
geometry_msgs/Pose pose