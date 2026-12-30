// apply_tf: first node of the pipeline. Transforms every incoming point cloud
// into the common "map" frame using a fixed 4x4 transform read from the
// private parameter "transform" (16 values, row-major). With no parameter, or
// an identity matrix, the cloud is passed through unchanged (stationary LiDAR).
// For RGB-D data, load the camera-to-LiDAR calibration (realsense_transform.yaml).

#include "ros/ros.h"
#include "pcl_ros/transforms.h"
#include <sensor_msgs/PointCloud2.h>
#include <Eigen/Dense>
#include <cmath>
#include <vector>

class ApplyTF
{
public:
    ApplyTF();

private:
    void callback(const sensor_msgs::PointCloud2ConstPtr &msg);

    ros::NodeHandle nh_;
    ros::Subscriber sub_;
    ros::Publisher pub_;
    Eigen::Matrix4f transform_;
    bool is_identity_;
};

ApplyTF::ApplyTF() : transform_(Eigen::Matrix4f::Identity()), is_identity_(true)
{
    ros::NodeHandle pnh("~");
    std::vector<double> values;
    if (pnh.getParam("transform", values))
    {
        if (values.size() == 16)
        {
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    transform_(r, c) = static_cast<float>(values[r * 4 + c]);

            if (std::abs(transform_(3, 0)) > 1e-6 || std::abs(transform_(3, 1)) > 1e-6 ||
                std::abs(transform_(3, 2)) > 1e-6 || std::abs(transform_(3, 3) - 1.0f) > 1e-6)
            {
                ROS_WARN("apply_tf: bottom row of transform is not [0 0 0 1] - check the matrix is row-major");
            }
            is_identity_ = transform_.isApprox(Eigen::Matrix4f::Identity());
        }
        else
        {
            ROS_WARN("apply_tf: 'transform' param has %zu values, expected 16. Using identity.", values.size());
        }
    }
    else
    {
        ROS_INFO("apply_tf: no 'transform' param set. Using identity.");
    }

    sub_ = nh_.subscribe("pointcloud", 10, &ApplyTF::callback, this);
    pub_ = nh_.advertise<sensor_msgs::PointCloud2>("registered_pointcloud", 10);
    ROS_INFO("apply_tf started (%s transform)", is_identity_ ? "identity" : "custom");
}

void ApplyTF::callback(const sensor_msgs::PointCloud2ConstPtr &msg)
{
    sensor_msgs::PointCloud2 out;
    if (is_identity_)
        out = *msg;
    else
        pcl_ros::transformPointCloud(transform_, *msg, out);

    out.header.stamp = msg->header.stamp;
    out.header.frame_id = "map";
    pub_.publish(out);
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "apply_tf");
    ApplyTF node;
    ros::spin();
    return 0;
}
