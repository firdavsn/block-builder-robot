# Array of pre-computed trajectory states from brain
std_msgs/Header header
legobuilder_interfaces/TrajectoryStateMsg[] states

# Status constants
int32 STATUS_COMMAND=0      # Brain -> Manipulator: execute these states
int32 STATUS_COMPLETED=1    # Manipulator -> Brain: trajectory finished normally
int32 STATUS_COLLISION=2    # Manipulator -> Brain: trajectory aborted due to collision

int32 status
