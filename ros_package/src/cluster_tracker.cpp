#include "ros/ros.h"

#include <sensor_msgs/PointCloud2.h>
#include <visualization_msgs/MarkerArray.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/PCLPointCloud2.h>
#include <pcl/conversions.h>
#include <pcl/filters/filter.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>

#include <vector>
#include <limits>
#include <cmath>

struct Track
{
    int id;
    float x, y, z;
    int missed_frames;
    float best_height = 0.0f;
    float width_at_best = 0.0f;
    std::string label = "unknown";
};

class ClusterTracker
{
public:
    ClusterTracker();

private:
    ros::NodeHandle nh_;
    message_filters::Subscriber<sensor_msgs::PointCloud2> dynamic_sub_;
    message_filters::Subscriber<sensor_msgs::PointCloud2> static_sub_;
    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2, sensor_msgs::PointCloud2> SyncPolicy;
    boost::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;

    ros::Publisher pub_markers_;

    double cluster_tolerance_ = 0.3;
    int min_cluster_size_ = 10;
    int max_cluster_size_ = 10000;

    double match_distance_threshold_ = 0.75;
    int max_missed_frames_ = 5;

    // narrow horizontal column radius (meters) - roughly a person's footprint, NOT a wide search sphere
    double static_context_radius_ = 0.4;

    double person_min_height_ = 1.2;
    double person_max_width_ = 0.9;
    double vehicle_min_width_ = 1.4;
    double vehicle_max_height_ = 2.2;

    std::vector<Track> tracks_;
    int next_id_ = 0;

    void processClouds(const sensor_msgs::PointCloud2ConstPtr &dynamic_msg,
                        const sensor_msgs::PointCloud2ConstPtr &static_msg);
    std::string classifyCluster(float height, float width);
};

ClusterTracker::ClusterTracker()
{
    nh_.getParam("cluster_tolerance", cluster_tolerance_);
    nh_.getParam("min_cluster_size", min_cluster_size_);
    nh_.getParam("max_cluster_size", max_cluster_size_);
    nh_.getParam("match_distance_threshold", match_distance_threshold_);
    nh_.getParam("max_missed_frames", max_missed_frames_);
    nh_.getParam("static_context_radius", static_context_radius_);
    nh_.getParam("person_min_height", person_min_height_);
    nh_.getParam("person_max_width", person_max_width_);
    nh_.getParam("vehicle_min_width", vehicle_min_width_);
    nh_.getParam("vehicle_max_height", vehicle_max_height_);

    dynamic_sub_.subscribe(nh_, "pointcloud_dynamic", 1);
    static_sub_.subscribe(nh_, "pointcloud_static", 1);
    sync_ = boost::make_shared<message_filters::Synchronizer<SyncPolicy>>(SyncPolicy(20), dynamic_sub_, static_sub_);
    sync_->registerCallback(boost::bind(&ClusterTracker::processClouds, this, _1, _2));

    pub_markers_ = nh_.advertise<visualization_msgs::MarkerArray>("tracked_objects", 10);

    ROS_INFO("cluster_tracker started: tolerance=%.2f min_size=%d match_dist=%.2f static_radius=%.2f",
              cluster_tolerance_, min_cluster_size_, match_distance_threshold_, static_context_radius_);
}

std::string ClusterTracker::classifyCluster(float height, float width)
{
    if (height >= person_min_height_ && width <= person_max_width_)
    {
        return "person";
    }
    else if (width >= vehicle_min_width_ && height <= vehicle_max_height_)
    {
        return "vehicle";
    }
    return "unknown";
}

void ClusterTracker::processClouds(const sensor_msgs::PointCloud2ConstPtr &dynamic_msg,
                                    const sensor_msgs::PointCloud2ConstPtr &static_msg)
{
    pcl::PCLPointCloud2 dyn_pc2;
    pcl_conversions::toPCL(*dynamic_msg, dyn_pc2);
    pcl::PointCloud<pcl::PointXYZ>::Ptr dyn_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromPCLPointCloud2(dyn_pc2, *dyn_cloud);
    std::vector<int> dyn_valid;
    pcl::removeNaNFromPointCloud(*dyn_cloud, *dyn_cloud, dyn_valid);

    if (dyn_cloud->empty())
    {
        return;
    }

    pcl::PCLPointCloud2 stat_pc2;
    pcl_conversions::toPCL(*static_msg, stat_pc2);
    pcl::PointCloud<pcl::PointXYZ>::Ptr static_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromPCLPointCloud2(stat_pc2, *static_cloud);
    std::vector<int> stat_valid;
    pcl::removeNaNFromPointCloud(*static_cloud, *static_cloud, stat_valid);

    bool have_static_context = !static_cloud->empty();

    pcl::search::KdTree<pcl::PointXYZ>::Ptr dyn_tree(new pcl::search::KdTree<pcl::PointXYZ>);
    dyn_tree->setInputCloud(dyn_cloud);

    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(cluster_tolerance_);
    ec.setMinClusterSize(min_cluster_size_);
    ec.setMaxClusterSize(max_cluster_size_);
    ec.setSearchMethod(dyn_tree);
    ec.setInputCloud(dyn_cloud);
    ec.extract(cluster_indices);

    struct ClusterInfo
    {
        float cx, cy, cz;
        float merged_height;
        float merged_width;
    };
    std::vector<ClusterInfo> clusters_info;

    for (const auto &indices : cluster_indices)
    {
        float sx = 0, sy = 0, sz = 0;
        float min_x = std::numeric_limits<float>::max(), max_x = -std::numeric_limits<float>::max();
        float min_y = std::numeric_limits<float>::max(), max_y = -std::numeric_limits<float>::max();
        float min_z = std::numeric_limits<float>::max(), max_z = -std::numeric_limits<float>::max();

        for (int idx : indices.indices)
        {
            const auto &p = dyn_cloud->points[idx];
            sx += p.x; sy += p.y; sz += p.z;
            min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
            min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
            min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
        }
        int n = indices.indices.size();
        float cx = sx / n, cy = sy / n, cz = sz / n;

        // pull in nearby static points using a narrow horizontal COLUMN (cylinder), not a wide sphere
        // this recovers missing height (e.g. legs/torso while only an arm moves) without
        // also pulling in unrelated wide objects sideways (furniture, walls)
        if (have_static_context)
        {
            for (const auto &p : static_cloud->points)
            {
                float horiz_dist = std::sqrt((p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy));
                if (horiz_dist <= static_context_radius_)
                {
                    min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                    min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
                    min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
                }
            }
        }

        ClusterInfo info;
        info.cx = cx; info.cy = cy; info.cz = cz;
        info.merged_height = max_z - min_z;
        info.merged_width = std::max(max_x - min_x, max_y - min_y);
        clusters_info.push_back(info);
    }

    std::vector<bool> track_matched(tracks_.size(), false);
    std::vector<int> cluster_track_id(clusters_info.size(), -1);

    for (size_t c = 0; c < clusters_info.size(); ++c)
    {
        float best_dist = match_distance_threshold_;
        int best_track = -1;

        for (size_t t = 0; t < tracks_.size(); ++t)
        {
            if (track_matched[t]) continue;

            float dx = clusters_info[c].cx - tracks_[t].x;
            float dy = clusters_info[c].cy - tracks_[t].y;
            float dz = clusters_info[c].cz - tracks_[t].z;
            float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (dist < best_dist)
            {
                best_dist = dist;
                best_track = t;
            }
        }

        int track_idx;
        if (best_track >= 0)
        {
            track_idx = best_track;
            tracks_[track_idx].x = clusters_info[c].cx;
            tracks_[track_idx].y = clusters_info[c].cy;
            tracks_[track_idx].z = clusters_info[c].cz;
            tracks_[track_idx].missed_frames = 0;
            track_matched[track_idx] = true;
        }
        else
        {
            Track new_track;
            new_track.id = next_id_++;
            new_track.x = clusters_info[c].cx;
            new_track.y = clusters_info[c].cy;
            new_track.z = clusters_info[c].cz;
            new_track.missed_frames = 0;
            tracks_.push_back(new_track);
            track_matched.push_back(true);
            track_idx = tracks_.size() - 1;
        }
        cluster_track_id[c] = tracks_[track_idx].id;

        if (clusters_info[c].merged_height > tracks_[track_idx].best_height)
        {
            tracks_[track_idx].best_height = clusters_info[c].merged_height;
            tracks_[track_idx].width_at_best = clusters_info[c].merged_width;
            tracks_[track_idx].label = classifyCluster(tracks_[track_idx].best_height, tracks_[track_idx].width_at_best);
        }
    }

    for (size_t t = 0; t < tracks_.size(); ++t)
    {
        if (!track_matched[t])
        {
            tracks_[t].missed_frames++;
        }
    }
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
                        [this](const Track &tr) { return tr.missed_frames > max_missed_frames_; }),
        tracks_.end());

    visualization_msgs::MarkerArray marker_array;
    ros::Time stamp = dynamic_msg->header.stamp;
    std::string frame_id = dynamic_msg->header.frame_id;

    for (size_t c = 0; c < clusters_info.size(); ++c)
    {
        int id = cluster_track_id[c];
        const Track *track = nullptr;
        for (const auto &tr : tracks_) { if (tr.id == id) { track = &tr; break; } }
        if (!track) continue;

        visualization_msgs::Marker sphere;
        sphere.header.frame_id = frame_id;
        sphere.header.stamp = stamp;
        sphere.ns = "tracked_objects";
        sphere.id = id * 2;
        sphere.type = visualization_msgs::Marker::SPHERE;
        sphere.action = visualization_msgs::Marker::ADD;
        sphere.pose.position.x = clusters_info[c].cx;
        sphere.pose.position.y = clusters_info[c].cy;
        sphere.pose.position.z = clusters_info[c].cz;
        sphere.pose.orientation.w = 1.0;
        sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.4;

        if (track->label == "person")       { sphere.color.r = 0.95f; sphere.color.g = 0.35f; sphere.color.b = 0.25f; }
        else if (track->label == "vehicle") { sphere.color.r = 0.25f; sphere.color.g = 0.55f; sphere.color.b = 0.95f; }
        else                                 { sphere.color.r = 0.6f;  sphere.color.g = 0.6f;  sphere.color.b = 0.6f;  }
        sphere.color.a = 0.85f;
        sphere.lifetime = ros::Duration(0.5);
        marker_array.markers.push_back(sphere);

        visualization_msgs::Marker label_marker;
        label_marker.header.frame_id = frame_id;
        label_marker.header.stamp = stamp;
        label_marker.ns = "tracked_objects";
        label_marker.id = id * 2 + 1;
        label_marker.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        label_marker.action = visualization_msgs::Marker::ADD;
        label_marker.pose.position.x = clusters_info[c].cx;
        label_marker.pose.position.y = clusters_info[c].cy;
        label_marker.pose.position.z = clusters_info[c].cz + 0.5;
        label_marker.pose.orientation.w = 1.0;
        label_marker.scale.z = 0.35;
        label_marker.color.r = label_marker.color.g = label_marker.color.b = 1.0f;
        label_marker.color.a = 1.0f;
        label_marker.text = "ID " + std::to_string(id) + ": " + track->label;
        label_marker.lifetime = ros::Duration(0.5);
        marker_array.markers.push_back(label_marker);
    }

    pub_markers_.publish(marker_array);
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "cluster_tracker");
    ClusterTracker tracker;
    ros::spin();
    return 0;
}
