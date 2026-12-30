# LiDAR Dynamic Object Classification

Capstone project: adapting the spatiotemporal-normal dynamic object detector of
Falque et al. (2023) to the UTS LiDAR rig (Ouster OS1-16 + Intel RealSense D435-family
camera), extending it with tracking and classification, and validating it against an
RGB-D reference.

## Repository layout

| Folder | Contents |
|---|---|
| `ros_package/src/` | `apply_tf.cpp` (fixed-transform input node), `cluster_tracker.cpp` (geometric classifier + tracker) |
| `ros_package/launch/` | `camera_prefilter.launch` (RealSense throttle, voxel grid, outlier removal) |
| `ros_package/cfg/` | Detector parameters (LiDAR and camera), identity and camera-to-LiDAR transforms |
| `classifier/` | `train_classifier_v2.py` (PointNet training, fold-based split), `cluster_tracker_ml.py` (ML tracker node) |
| `calibration/` | `calib_tools.py`: extract / icp / score / planes |
| `evaluation/` | `compare_detections.py` (benchmark) and `synthetic_test/` (known-outcome test recordings) |
| `figures/` | Report figures |

The detection core (`dynamic_detector`, `upsampling`) is from the original
UTS-RI `dynamic_object_detection` repository and is not modified here.

## Environment

ROS 1 Noetic in an Ubuntu 20.04 Docker container on an Ubuntu 24.04 host.
Python: numpy, scipy, open3d, rosbags, torch, scikit-learn, matplotlib.

Rig recordings (ROS 2 `.db3`) are converted to ROS 1 point cloud bags:

```
rosbags-convert <ros2_bag_folder> --dst out.bag --include-topic /ouster/points
```

## Running

Add to `normal_filter.launch` (inside the `point_cloud_align` node) so the transform file is loaded:

```xml
<arg name="transform_file" default="$(find dynamic_detector)/cfg/identity_transform.yaml" />
<arg name="params_file"    default="$(find dynamic_detector)/cfg/parameters.yaml" />
<rosparam command="load" file="$(arg params_file)" />
<node name="point_cloud_align" pkg="dynamic_detector" type="apply_tf" output="screen">
    <rosparam command="load" file="$(arg transform_file)" />
</node>
```

LiDAR:
```
rosparam set use_sim_time true && roslaunch dynamic_detector normal_filter.launch
rosbag play --clock lidar_MOVING.bag /ouster/points:=/pointcloud
```

RGB-D:
```
rosparam set use_sim_time true && roslaunch dynamic_detector normal_filter.launch \
  transform_file:=$(rospack find dynamic_detector)/cfg/realsense_transform.yaml \
  params_file:=$(rospack find dynamic_detector)/cfg/parameters_camera.yaml
roslaunch dynamic_detector camera_prefilter.launch
rosbag play --clock -r 0.5 camera_MOVING.bag
```

Calibration and evaluation:
```
python3 calibration/calib_tools.py icp camera.ply lidar.ply --init-xyz 0.05 0 -0.10 \
  --init-rpy-deg 0 0 180 --camera-frame optical --trials 10 --out-dir calib_final
python3 evaluation/compare_detections.py det_camera.bag det_lidar.bag \
  calib_final/T_lidar_camera.npy --camera-input camera_MOVING.bag --lidar-input lidar_MOVING.bag
```

## Data

Recordings, RGB footage and the Sydney Urban Objects dataset are not included.
The dataset is available from the Australian Centre for Field Robotics
(De Deuge et al., 2013).

## Acknowledgements

Detection algorithm: Falque, Le Gentil and Sukkar (2023). Classifier architecture
after PointNet (Qi et al., 2017).
