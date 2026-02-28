# Brain → Detector: trigger point cloud integration at given camera pose    
std_msgs/Header header
string request_id                    # unique ID for tracking
float64[16] camera_to_world          # 4x4 homogeneous transform, row-major
