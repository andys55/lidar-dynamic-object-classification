#!/usr/bin/env python3
"""
cluster_tracker_ml: clusters dynamic points, tracks them across frames,
merges in nearby static context (narrow vertical column) to recover full-body
shape, and classifies each tracked object as person/vehicle/unknown using a
trained PointNet-style model.
"""

import rospy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import message_filters
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
from visualization_msgs.msg import Marker, MarkerArray

from sklearn.cluster import DBSCAN


class SimplePointNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        return x


LABELS = {0: "person", 1: "vehicle"}


class Track:
    def __init__(self, track_id, x, y, z):
        self.id = track_id
        self.x, self.y, self.z = x, y, z
        self.missed_frames = 0
        self.best_point_count = 0
        self.label = "unknown"
        self.confidence = 0.0


class ClusterTrackerML:
    def __init__(self):
        self.cluster_tolerance = rospy.get_param("~cluster_tolerance", 0.3)
        self.min_cluster_size = rospy.get_param("~min_cluster_size", 10)
        self.match_distance_threshold = rospy.get_param("~match_distance_threshold", 0.75)
        self.max_missed_frames = rospy.get_param("~max_missed_frames", 5)
        self.static_context_radius = rospy.get_param("~static_context_radius", 0.4)
        self.num_points = rospy.get_param("~num_points", 128)
        self.confidence_threshold = rospy.get_param("~confidence_threshold", 0.6)
        model_path = rospy.get_param("~model_path", "/root/sydney_dataset/person_vehicle_classifier.pt")

        self.device = torch.device("cpu")
        self.model = SimplePointNet(num_classes=2).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        rospy.loginfo(f"Loaded classifier from {model_path}")

        self.tracks = []
        self.next_id = 0

        dyn_sub = message_filters.Subscriber("pointcloud_dynamic", PointCloud2)
        static_sub = message_filters.Subscriber("pointcloud_static", PointCloud2)
        self.sync = message_filters.ApproximateTimeSynchronizer([dyn_sub, static_sub], queue_size=20, slop=0.1)
        self.sync.registerCallback(self.process_clouds)

        self.marker_pub = rospy.Publisher("tracked_objects", MarkerArray, queue_size=10)

        rospy.loginfo("cluster_tracker_ml started: tolerance=%.2f min_size=%d static_radius=%.2f" %
                      (self.cluster_tolerance, self.min_cluster_size, self.static_context_radius))

    def classify_points(self, points):
        if points.shape[0] < 3:
            return "unknown", 0.0

        centroid = points.mean(axis=0)
        centered = points - centroid
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale > 0:
            centered = centered / scale

        n = centered.shape[0]
        if n >= self.num_points:
            choice = np.random.choice(n, self.num_points, replace=False)
        else:
            choice = np.random.choice(n, self.num_points, replace=True)
        sampled = centered[choice, :]

        tensor = torch.from_numpy(sampled).float().unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)

        label = LABELS[pred.item()]
        confidence = conf.item()
        if confidence < self.confidence_threshold:
            return "unknown", confidence
        return label, confidence

    def process_clouds(self, dynamic_msg, static_msg):
        dyn_points = np.array(list(pc2.read_points(dynamic_msg, field_names=("x", "y", "z"), skip_nans=True)))
        if dyn_points.shape[0] == 0:
            return

        static_points = np.array(list(pc2.read_points(static_msg, field_names=("x", "y", "z"), skip_nans=True)))
        have_static = static_points.shape[0] > 0

        clustering = DBSCAN(eps=self.cluster_tolerance, min_samples=self.min_cluster_size).fit(dyn_points)
        labels = clustering.labels_

        clusters_info = []
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            cluster_mask = labels == cluster_id
            cluster_pts = dyn_points[cluster_mask]
            centroid = cluster_pts.mean(axis=0)

            merged_pts = cluster_pts
            if have_static:
                horiz_dist = np.sqrt((static_points[:, 0] - centroid[0]) ** 2 +
                                      (static_points[:, 1] - centroid[1]) ** 2)
                nearby_mask = horiz_dist <= self.static_context_radius
                if nearby_mask.any():
                    merged_pts = np.vstack([cluster_pts, static_points[nearby_mask]])

            clusters_info.append({
                "cx": centroid[0], "cy": centroid[1], "cz": centroid[2],
                "merged_points": merged_pts,
            })

        track_matched = [False] * len(self.tracks)
        cluster_track_id = [-1] * len(clusters_info)

        for c, info in enumerate(clusters_info):
            best_dist = self.match_distance_threshold
            best_track = -1
            for t, track in enumerate(self.tracks):
                if track_matched[t]:
                    continue
                dist = np.sqrt((info["cx"] - track.x) ** 2 + (info["cy"] - track.y) ** 2 + (info["cz"] - track.z) ** 2)
                if dist < best_dist:
                    best_dist = dist
                    best_track = t

            if best_track >= 0:
                track = self.tracks[best_track]
                track.x, track.y, track.z = info["cx"], info["cy"], info["cz"]
                track.missed_frames = 0
                track_matched[best_track] = True
                track_idx = best_track
            else:
                track = Track(self.next_id, info["cx"], info["cy"], info["cz"])
                self.next_id += 1
                self.tracks.append(track)
                track_matched.append(True)
                track_idx = len(self.tracks) - 1

            cluster_track_id[c] = self.tracks[track_idx].id

            n_points = info["merged_points"].shape[0]
            if n_points > self.tracks[track_idx].best_point_count:
                label, conf = self.classify_points(info["merged_points"])
                self.tracks[track_idx].best_point_count = n_points
                self.tracks[track_idx].label = label
                self.tracks[track_idx].confidence = conf

        for t, track in enumerate(self.tracks):
            if not track_matched[t]:
                track.missed_frames += 1
        self.tracks = [t for t in self.tracks if t.missed_frames <= self.max_missed_frames]

        self.publish_markers(clusters_info, cluster_track_id, dynamic_msg.header)

    def publish_markers(self, clusters_info, cluster_track_id, header):
        marker_array = MarkerArray()
        track_by_id = {t.id: t for t in self.tracks}

        for c, info in enumerate(clusters_info):
            track_id = cluster_track_id[c]
            track = track_by_id.get(track_id)
            if track is None:
                continue

            sphere = Marker()
            sphere.header = header
            sphere.ns = "tracked_objects"
            sphere.id = track_id * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = info["cx"]
            sphere.pose.position.y = info["cy"]
            sphere.pose.position.z = info["cz"]
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.4

            if track.label == "person":
                sphere.color.r, sphere.color.g, sphere.color.b = 0.95, 0.35, 0.25
            elif track.label == "vehicle":
                sphere.color.r, sphere.color.g, sphere.color.b = 0.25, 0.55, 0.95
            else:
                sphere.color.r, sphere.color.g, sphere.color.b = 0.6, 0.6, 0.6
            sphere.color.a = 0.85
            sphere.lifetime = rospy.Duration(0.5)
            marker_array.markers.append(sphere)

            label_marker = Marker()
            label_marker.header = header
            label_marker.ns = "tracked_objects"
            label_marker.id = track_id * 2 + 1
            label_marker.type = Marker.TEXT_VIEW_FACING
            label_marker.action = Marker.ADD
            label_marker.pose.position.x = info["cx"]
            label_marker.pose.position.y = info["cy"]
            label_marker.pose.position.z = info["cz"] + 0.5
            label_marker.pose.orientation.w = 1.0
            label_marker.scale.z = 0.35
            label_marker.color.r = label_marker.color.g = label_marker.color.b = 1.0
            label_marker.color.a = 1.0
            label_marker.text = f"ID {track_id}: {track.label} ({track.confidence:.2f})"
            label_marker.lifetime = rospy.Duration(0.5)
            marker_array.markers.append(label_marker)

        self.marker_pub.publish(marker_array)


if __name__ == "__main__":
    rospy.init_node("cluster_tracker_ml")
    tracker = ClusterTrackerML()
    rospy.spin()
