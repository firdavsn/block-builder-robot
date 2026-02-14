"""Launch the USB camera node and camera detector.

This launch file is intended show how the pieces come together.
Please copy the relevant pieces.

"""

import os
import xacro

from ament_index_python.packages import get_package_share_directory as pkgdir


from launch                            import LaunchDescription
from launch.actions                    import Shutdown, IncludeLaunchDescription
from launch_ros.actions                import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource

CAMERA_TYPE = 'depth'  # depth, regular

FOCUS = 0
AUTO_FOCUS = False
EXPOSURE = 120
AUTO_EXPOSURE = False
GAIN = 23
WHITE_BALANCE = 2833
AUTOWHITEBALANCE = False # 0=OFF, 1=ON
BRIGHTNESS = 176
CONTRAST = 0
SATURATION = 255
SHARPNESS = 255

#
# Generate the Launch Description
#
def generate_launch_description():

    ######################################################################
    # PREPARE THE LAUNCH ELEMENTS

    # Regular
    node_cam_reg = Node(    
        name       = 'usb_cam', 
        package    = 'usb_cam',
        executable = 'usb_cam_node_exe',
        namespace  = 'usb_cam',
        output     = 'screen',
        parameters = [{'camera_name':  'logitech'},
                      {'video_device': '/dev/video0'},
                      {'pixel_format': 'yuyv2rgb'},
                      {'image_width':  640},
                      {'image_height': 480},
                      {'framerate':    15.0},
                      {'brightness':   BRIGHTNESS},
                      {'constrast':    CONTRAST},
                      {'saturation':   SATURATION},
                      {'sharpness':    SHARPNESS},
                      {'gain':         GAIN},
                      {'autoexposure': AUTO_EXPOSURE},
                      {'exposure':     EXPOSURE},
                      {'auto_white_balance': AUTOWHITEBALANCE},
                      {'white_balance':      WHITE_BALANCE},
                      {'autofocus':    AUTO_FOCUS},
                      {'focus':        FOCUS},
                      ]
    )
    
    # Depth
    rsfile = os.path.join(pkgdir('realsense2_camera'), 'launch/rs_launch.py')
    rsargs = {'camera_name':             'camera',  # camera unique name
              'depth_module.profile':    '640,480,30',   # depth W, H, FPS
              'rgb_camera.profile':      '640,480,30',   # color W, H, FPS
              'enable_color':            'true',    # enable color stream
              'enable_infra1':           'false',   # enable infra1 stream
              'enable_infra2':           'false',   # enable infra2 stream
              'enable_depth':            'true',    # enable depth stream
              'align_depth.enable':      'false',   # enabled aligned depth
              'pointcloud.enable':       'false',   # Turn on point cloud
              'allow_no_texture_points': 'true'}    # All points without texture
    node_cam_depth = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(rsfile),
        launch_arguments=rsargs.items())

    # Select the camera node and remappings based on the CAMERA_TYPE
    node_cam = None
    remappings = None
    if CAMERA_TYPE == 'depth':
        node_cam = node_cam_depth
        remappings = [
            ('/image_raw', '/camera/camera/color/image_raw'),
            ('/depth_image_raw', '/camera/camera/depth/image_raw')
        ]
    elif CAMERA_TYPE == 'regular':
        node_cam = node_cam_reg
        remappings = [('/image_raw', '/usb_cam/image_raw')]
    else:
        raise ValueError(f"Invalid CAMERA_TYPE: {CAMERA_TYPE}.")

    # Configure the camera detector node
    node_camera_detector = Node(
        name       = 'detector', 
        package    = 'legobuilder',
        executable = 'detector',
        output     = 'screen',
        remappings = remappings
    )

    ######################################################################
    # COMBINE THE ELEMENTS INTO ONE LIST

    return LaunchDescription([
        node_cam,
        node_camera_detector,
    ])
