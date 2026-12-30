#!/usr/bin/env python3
"""
calib_tools.py - camera-to-LiDAR extrinsic calibration straight from raw ROS 2 (.db3) bags.

  extract : read PointCloud2 frames from a ROS 2 bag folder (no ROS needed), merge a set of
            evenly spaced frames from the static recording into one cloud, save as .ply
  icp     : align the camera cloud to the LiDAR cloud with multi-scale point-to-plane ICP,
            check how well constrained the answer is, and write the transform out

The result T maps CAMERA points into the LIDAR frame (T_lidar_camera), which is exactly what
the parameterised apply_tf node expects in its 'transform' parameter (row-major 4x4).
"""

import argparse
import copy
import glob
import os
import sqlite3
import sys

import numpy as np
import open3d as o3d

# ---------------------------------------------------------------------------
# CDR deserialisation: works with rosbags 0.9.x (Python 3.8) and rosbags >= 0.10
# ---------------------------------------------------------------------------
try:
    from rosbags.typesys import Stores, get_typestore

    _TS = get_typestore(Stores.ROS2_HUMBLE)

    def _deserialize(raw, msgtype):
        return _TS.deserialize_cdr(raw, msgtype)

except ImportError:
    from rosbags.serde import deserialize_cdr

    def _deserialize(raw, msgtype):
        return deserialize_cdr(raw, msgtype)


# sensor_msgs/PointField datatype -> numpy dtype
_PF_DTYPE = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


# ---------------------------------------------------------------------------
# Reading bags
# ---------------------------------------------------------------------------
def find_db3(bag):
    if os.path.isfile(bag):
        return [bag]
    files = sorted(glob.glob(os.path.join(bag, "*.db3")))
    if not files:
        sys.exit(f"No .db3 files found in '{bag}' (pass the bag folder or a .db3 file)")
    return files


def list_messages(db_paths, topic):
    """Return ([(db_path, message_id, timestamp), ...] sorted by time, msgtype) for one topic."""
    refs = []
    msgtype = None
    available = {}
    for p in db_paths:
        con = sqlite3.connect(p)
        for name, mtype in con.execute("SELECT name, type FROM topics"):
            available[name] = mtype
        row = con.execute("SELECT id, type FROM topics WHERE name=?", (topic,)).fetchone()
        if row:
            topic_id, msgtype = row
            for mid, ts in con.execute(
                "SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp", (topic_id,)
            ):
                refs.append((p, mid, ts))
        con.close()
    if not refs:
        print(f"Topic '{topic}' not found. Topics in this bag:")
        for name, mtype in sorted(available.items()):
            print(f"  {name}   [{mtype}]")
        sys.exit(1)
    refs.sort(key=lambda r: r[2])
    return refs, msgtype


def cloud_to_xyz(msg):
    """sensor_msgs/PointCloud2 -> (N,3) float64 array, NaN/inf rows removed."""
    wanted = {f.name: f for f in msg.fields if f.name in ("x", "y", "z")}
    if len(wanted) < 3:
        raise ValueError("PointCloud2 has no x/y/z fields")
    dt = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [_PF_DTYPE[wanted[n].datatype] for n in "xyz"],
            "offsets": [int(wanted[n].offset) for n in "xyz"],
            "itemsize": int(msg.point_step),
        }
    )
    n = int(msg.width) * int(msg.height)
    raw = np.asarray(msg.data, dtype=np.uint8).tobytes()
    arr = np.frombuffer(raw, dtype=dt, count=n)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------
def cmd_extract(a):
    dbs = find_db3(a.bag)
    refs, msgtype = list_messages(dbs, a.topic)
    if msgtype != "sensor_msgs/msg/PointCloud2":
        sys.exit(f"Topic '{a.topic}' is {msgtype}, expected sensor_msgs/msg/PointCloud2")

    t_first, t_last = refs[0][2], refs[-1][2]
    lo = t_first + int(a.skip_start * 1e9)
    hi = t_last - int(a.skip_end * 1e9)
    refs = [r for r in refs if lo <= r[2] <= hi]
    if not refs:
        sys.exit(f"--skip-start/--skip-end removed every frame (bag is {(t_last - t_first) / 1e9:.1f} s long)")
    print(f"bag length {(t_last - t_first) / 1e9:.1f} s, using {(lo - t_first) / 1e9:.1f} s to "
          f"{(min(hi, t_last) - t_first) / 1e9:.1f} s from the start")

    n_pick = min(a.frames, len(refs))
    pick = np.unique(np.linspace(0, len(refs) - 1, n_pick).round().astype(int))
    print(f"{a.topic}: {len(refs)} messages, using {len(pick)} evenly spaced frames")

    cons = {}
    clouds = []
    frame_id = None
    for i in pick:
        path, mid, _ = refs[i]
        if path not in cons:
            cons[path] = sqlite3.connect(path)
        raw = cons[path].execute("SELECT data FROM messages WHERE id=?", (mid,)).fetchone()[0]
        msg = _deserialize(bytes(raw), msgtype)
        frame_id = msg.header.frame_id
        xyz = cloud_to_xyz(msg)
        r = np.linalg.norm(xyz, axis=1)
        clouds.append(xyz[(r >= a.min_range) & (r <= a.max_range)])
    for c in cons.values():
        c.close()

    per_frame = int(np.mean([len(c) for c in clouds]))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(clouds))
    pcd = pcd.voxel_down_sample(a.voxel)
    if not a.no_denoise:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if not o3d.io.write_point_cloud(a.out, pcd):
        sys.exit(f"Could not write {a.out}")

    ext = pcd.get_axis_aligned_bounding_box().get_extent()
    print(f"frame_id            : {frame_id}")
    print(f"points per frame    : ~{per_frame} (after range crop {a.min_range}-{a.max_range} m)")
    print(f"merged + downsampled: {len(pcd.points)} points")
    print(f"extent (x,y,z) m    : {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f}")
    print(f"saved               : {a.out}")
    if "optical" in (frame_id or ""):
        print("note: optical frame (x right, y down, z forward) - the icp step's default init assumes this")


# ---------------------------------------------------------------------------
# icp
# ---------------------------------------------------------------------------
def rot_from_rpy_deg(roll, pitch, yaw):
    r, p, y = np.deg2rad([roll, pitch, yaw])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_matrix(axis, angle):
    """Rodrigues formula."""
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def make_init(a):
    if getattr(a, "init_npy", None):
        return np.load(a.init_npy)
    # optical frame (x right, y down, z forward) -> body frame (x forward, y left, z up)
    R_axes = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    if a.camera_frame == "body":
        R_axes = np.eye(3)
    T = np.eye(4)
    T[:3, :3] = rot_from_rpy_deg(*a.init_rpy_deg) @ R_axes
    T[:3, 3] = a.init_xyz
    return T


STAGES = [0.5, 0.2, 0.1, 0.05]  # max correspondence distance, coarse to fine (metres)


def align(src, tgt, T0, stages=None):
    reg = o3d.pipelines.registration
    T = T0
    res = None
    for d in (stages or STAGES):
        res = reg.registration_icp(
            src,
            tgt,
            d,
            T,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(relative_fitness=1e-7, relative_rmse=1e-7, max_iteration=100),
        )
        T = res.transformation
    return T, res


def overlay(src, tgt, T, path):
    s = copy.deepcopy(src)
    s.transform(T)
    s.paint_uniform_color([1.0, 0.2, 0.2])  # camera = red
    t = copy.deepcopy(tgt)
    t.paint_uniform_color([0.2, 0.4, 1.0])  # LiDAR  = blue
    o3d.io.write_point_cloud(path, s + t)
    return s, t


def cmd_icp(a):
    src_full = o3d.io.read_point_cloud(a.camera_ply)
    tgt_full = o3d.io.read_point_cloud(a.lidar_ply)
    if len(src_full.points) == 0 or len(tgt_full.points) == 0:
        sys.exit("One of the input clouds is empty")

    T0 = make_init(a)
    print("initial guess T_lidar_camera:\n", np.round(T0, 3))

    # keep only the part of the LiDAR cloud the camera could plausibly see
    probe = copy.deepcopy(src_full)
    probe.transform(T0)
    bb = probe.get_axis_aligned_bounding_box()
    bb.min_bound = bb.min_bound - a.margin
    bb.max_bound = bb.max_bound + a.margin
    tgt_crop = tgt_full.crop(bb)
    print(f"LiDAR points kept after cropping to camera view: {len(tgt_crop.points)} of {len(tgt_full.points)}")
    if len(tgt_crop.points) < 1000:
        sys.exit("Almost no LiDAR points overlap the camera view at the initial guess - fix --init-xyz / --init-rpy-deg")

    src = src_full.voxel_down_sample(a.voxel)
    tgt = tgt_crop.voxel_down_sample(a.voxel)
    normal_radius = a.normal_radius if a.normal_radius else a.voxel * 3
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=50))
    print(f"ICP clouds: camera {len(src.points)} pts, LiDAR {len(tgt.points)} pts (voxel {a.voxel} m)")

    os.makedirs(a.out_dir, exist_ok=True)
    overlay(src_full, tgt_crop, T0, os.path.join(a.out_dir, "overlay_init.ply"))

    T, res = align(src, tgt, T0, a.stages)
    print("\n=== result ===")
    print("T_lidar_camera:\n", np.round(T, 5))
    shift = np.linalg.norm(T[:3, 3] - T0[:3, 3])
    dR0 = T0[:3, :3].T @ T[:3, :3]
    turn = np.degrees(np.arccos(np.clip((np.trace(dR0) - 1) / 2, -1, 1)))
    cam_pos = T[:3, 3]
    print(f"camera position in the LiDAR frame: x {cam_pos[0]:+.2f} (forward), y {cam_pos[1]:+.2f} (left), z {cam_pos[2]:+.2f} (up) m")
    print(f"ICP moved the camera {shift * 100:.0f} cm and {turn:.1f} deg away from your initial guess")
    if shift > 0.3 or turn > 10:
        print("WARNING: that is a large move. If your starting offset was measured, ICP probably settled on a wrong")
        print("         solution - check overlay_init.ply, measure the real offset with a tape, and re-run.")
        print("         If the starting offset was only a placeholder, compare 'camera position' above with the real rig.")
    print(f"ICP fitness: {res.fitness:.3f}   inlier RMSE: {res.inlier_rmse * 100:.2f} cm")
    print("  (fitness counts dense camera points that fall BETWEEN LiDAR scan lines, so it reads low for")
    print("   low-channel LiDARs even when the alignment is good - use the check below instead)")

    # alignment quality: distance from each LiDAR point to the camera cloud, but only for LiDAR points
    # inside the camera's own field of view (window taken from the camera cloud itself)
    cam_pts = np.asarray(src_full.points)
    lo_h, hi_h = np.percentile(np.arctan2(cam_pts[:, 0], cam_pts[:, 2]), [1, 99])
    lo_v, hi_v = np.percentile(np.arctan2(cam_pts[:, 1], cam_pts[:, 2]), [1, 99])
    r_lo, r_hi = np.percentile(np.linalg.norm(cam_pts, axis=1), [1, 99])  # extract crops by distance, so window by distance
    shrink = np.deg2rad(2.0)  # stay away from the edges of the view
    Ti = np.linalg.inv(T)
    pc = np.asarray(tgt_full.points) @ Ti[:3, :3].T + Ti[:3, 3]
    h = np.arctan2(pc[:, 0], pc[:, 2])
    v = np.arctan2(pc[:, 1], pc[:, 2])
    r = np.linalg.norm(pc, axis=1)
    in_view = ((pc[:, 2] > 0) & (r > r_lo) & (r < 0.95 * r_hi) & (h > lo_h + shrink) & (h < hi_h - shrink)
               & (v > lo_v + shrink) & (v < hi_v - shrink))
    cam_in_lidar = copy.deepcopy(src_full)
    cam_in_lidar.transform(T)
    if in_view.sum() > 100:
        d = np.asarray(tgt_full.select_by_index(np.where(in_view)[0]).compute_point_cloud_distance(cam_in_lidar))
        print(f"LiDAR points inside the camera view: {int(in_view.sum())}")
        print(f"distance LiDAR -> camera cloud there: median {np.median(d) * 100:.2f} cm, "
              f"90th percentile {np.percentile(d, 90) * 100:.2f} cm, within 5 cm: {np.mean(d < 0.05) * 100:.1f}%")
        print("  (camera depth error grows with range, so a few cm is normal at 3-5 m)")
    else:
        print("Too few LiDAR points inside the camera view to score the alignment - check the overlay by eye")
    overlay(src_full, tgt_crop, T, os.path.join(a.out_dir, "overlay_aligned.ply"))

    # robustness: restart from perturbed initial guesses, see if ICP lands on the same answer
    if a.trials > 0:
        rng = np.random.default_rng(0)
        print(f"\n=== robustness: {a.trials} restarts, +/-{a.perturb_deg} deg and +/-{a.perturb_m * 100:.0f} cm around the initial guess ===")
        rot_errs, trans_errs = [], []
        for k in range(a.trials):
            P = np.eye(4)
            P[:3, :3] = axis_angle_matrix(rng.normal(size=3), np.deg2rad(rng.uniform(0, a.perturb_deg)))
            P[:3, 3] = rng.uniform(-1, 1, 3) * a.perturb_m
            T_k, r_k = align(src, tgt, P @ T0, a.stages)
            dT = np.linalg.inv(T) @ T_k
            rot = np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
            tr = np.linalg.norm(dT[:3, 3])
            rot_errs.append(rot)
            trans_errs.append(tr)
            print(f"  restart {k + 1:2d}: differs from main result by {rot:5.2f} deg, {tr * 100:5.2f} cm  (fitness {r_k.fitness:.3f})")
        print(f"worst case: {max(rot_errs):.2f} deg, {max(trans_errs) * 100:.2f} cm")
        if max(rot_errs) < 0.5 and max(trans_errs) < 0.01:
            print("-> well constrained: every restart converged to the same transform")
        else:
            print("-> NOT well constrained: restarts disagree. Use a scene with more planes at different orientations,")
            print("   a better initial guess, or more overlap before trusting this transform.")

    np.save(os.path.join(a.out_dir, "T_lidar_camera.npy"), T)
    yaml_path = os.path.join(a.out_dir, "realsense_transform.yaml")
    with open(yaml_path, "w") as f:
        f.write("transform: [" + ", ".join(f"{v:.8f}" for v in T.flatten()) + "]\n")
    print(f"\nsaved: {a.out_dir}/T_lidar_camera.npy, {yaml_path}, overlay_init.ply, overlay_aligned.ply")

    if a.show:
        s, t = overlay(src_full, tgt_crop, T, os.path.join(a.out_dir, "overlay_aligned.ply"))
        o3d.visualization.draw_geometries([s, t])


# ---------------------------------------------------------------------------
# score: how well does a GIVEN transform line the two clouds up? (no ICP, nothing moves)
# ---------------------------------------------------------------------------
def cmd_score(a):
    src_full = o3d.io.read_point_cloud(a.camera)
    tgt_full = o3d.io.read_point_cloud(a.lidar)
    if len(src_full.points) == 0 or len(tgt_full.points) == 0:
        sys.exit("One of the input clouds is empty")
    for tpath in a.transforms:
        T = np.load(tpath)
        cam_pts = np.asarray(src_full.points)
        lo_h, hi_h = np.percentile(np.arctan2(cam_pts[:, 0], cam_pts[:, 2]), [1, 99])
        lo_v, hi_v = np.percentile(np.arctan2(cam_pts[:, 1], cam_pts[:, 2]), [1, 99])
        r_lo, r_hi = np.percentile(np.linalg.norm(cam_pts, axis=1), [1, 99])
        shrink = np.deg2rad(2.0)
        Ti = np.linalg.inv(T)
        pc = np.asarray(tgt_full.points) @ Ti[:3, :3].T + Ti[:3, 3]
        h = np.arctan2(pc[:, 0], pc[:, 2])
        v = np.arctan2(pc[:, 1], pc[:, 2])
        r = np.linalg.norm(pc, axis=1)
        in_view = ((pc[:, 2] > 0) & (r > r_lo) & (r < 0.95 * r_hi) & (h > lo_h + shrink) & (h < hi_h - shrink)
                   & (v > lo_v + shrink) & (v < hi_v - shrink))
        cam_in_lidar = copy.deepcopy(src_full)
        cam_in_lidar.transform(T)
        p = T[:3, 3]
        print(f"\n{tpath}: camera at x {p[0]:+.2f}, y {p[1]:+.2f}, z {p[2]:+.2f} m")
        if in_view.sum() > 100:
            d = np.asarray(tgt_full.select_by_index(np.where(in_view)[0]).compute_point_cloud_distance(cam_in_lidar))
            print(f"  LiDAR points inside the camera view: {int(in_view.sum())}")
            print(f"  distance LiDAR -> camera cloud: median {np.median(d) * 100:.2f} cm, "
                  f"90th percentile {np.percentile(d, 90) * 100:.2f} cm, within 5 cm: {np.mean(d < 0.05) * 100:.1f}%")
            rv = r[in_view]
            print("  by distance from the camera (camera depth error grows with range; a good calibration")
            print("  keeps the CLOSE bins small - a wrong one is off at every distance):")
            for b0, b1 in [(0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5), (5, 99)]:
                m = (rv >= b0) & (rv < b1)
                if m.sum() >= 30:
                    label = f"{b0:.1f}-{b1:.1f} m" if b1 < 99 else f"{b0:.1f} m +   "
                    print(f"    {label:>11}: {int(m.sum()):6d} pts, median {np.median(d[m]) * 100:6.2f} cm, "
                          f"within 5 cm {np.mean(d[m] < 0.05) * 100:5.1f}%")
        else:
            print(f"  only {int(in_view.sum())} LiDAR points inside the camera view - too few to score")


# ---------------------------------------------------------------------------
# planes: how thick does a flat surface look to this sensor?
# ---------------------------------------------------------------------------
def cmd_planes(a):
    pcd = o3d.io.read_point_cloud(a.ply)
    rest = pcd
    print(f"{a.ply}: {len(pcd.points)} points")
    print("  plane  points   mean range   normal (x, y, z)        thickness (robust sigma)   RMS")
    found = 0
    for k in range(a.max_planes):
        if len(rest.points) < a.min_points:
            break
        _, inl = rest.segment_plane(distance_threshold=a.threshold, ransac_n=3, num_iterations=2000)
        if len(inl) < a.min_points:
            break
        pts = np.asarray(rest.points)[inl]
        c = pts.mean(axis=0)
        n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]   # least-squares refit of the plane
        d = (pts - c) @ n
        sigma = 1.4826 * np.median(np.abs(d - np.median(d)))
        rms = np.sqrt(np.mean(d ** 2))
        rng_mean = np.linalg.norm(pts, axis=1).mean()
        print(f"  {k + 1:5d}  {len(pts):6d}   {rng_mean:6.2f} m     ({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f})        "
              f"{sigma * 100:6.2f} cm                 {rms * 100:5.2f} cm")
        rest = rest.select_by_index(inl, invert=True)
        found += 1
    if found == 0:
        print("  no large planes found - try a larger --threshold or smaller --min-points")
    else:
        print("  (thickness = how far points scatter off a flat surface; compare the camera's value with the LiDAR's)")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="merge frames from a ROS 2 bag topic into one .ply")
    e.add_argument("bag", help="bag folder (containing metadata.yaml and *.db3) or a .db3 file")
    e.add_argument("topic", help="PointCloud2 topic, e.g. /ouster/points")
    e.add_argument("out", help="output .ply path")
    e.add_argument("--frames", type=int, default=30, help="how many evenly spaced frames to merge")
    e.add_argument("--min-range", type=float, default=0.3)
    e.add_argument("--max-range", type=float, default=8.0)
    e.add_argument("--voxel", type=float, default=0.02, help="downsample voxel size in metres")
    e.add_argument("--skip-start", type=float, default=0.0, help="ignore this many seconds at the start of the bag")
    e.add_argument("--skip-end", type=float, default=0.0, help="ignore this many seconds at the end of the bag")
    e.add_argument("--no-denoise", action="store_true", help="skip statistical outlier removal")
    e.set_defaults(func=cmd_extract)

    i = sub.add_parser("icp", help="align camera cloud to LiDAR cloud")
    i.add_argument("camera_ply")
    i.add_argument("lidar_ply")
    i.add_argument("--init-npy", default=None,
                   help="start from a saved T_lidar_camera.npy (overrides --init-xyz/--init-rpy-deg)")
    i.add_argument("--stages", type=float, nargs="+", default=None,
                   help="ICP max correspondence distances in metres, coarse to fine (default 0.5 0.2 0.1 0.05). "
                        "Small values, e.g. 0.1 0.05 0.03, only allow small corrections to the start pose")
    i.add_argument("--init-xyz", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   help="camera origin expressed in the LiDAR frame, metres (x forward, y left, z up)")
    i.add_argument("--init-rpy-deg", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   help="extra roll pitch yaw (degrees) of the camera relative to the LiDAR, applied on top of the axis swap")
    i.add_argument("--camera-frame", choices=["optical", "body"], default="optical",
                   help="'optical' = x right, y down, z forward (RealSense default); 'body' = x forward, y left, z up")
    i.add_argument("--voxel", type=float, default=0.04)
    i.add_argument("--normal-radius", type=float, default=None,
                   help="radius (m) used to estimate LiDAR surface normals; default is 3 x voxel. "
                        "Raise it (e.g. 0.3) for low-channel LiDARs whose scan lines are far apart")
    i.add_argument("--margin", type=float, default=0.5, help="extra metres around the camera view when cropping the LiDAR cloud")
    i.add_argument("--trials", type=int, default=10, help="robustness restarts (0 to skip)")
    i.add_argument("--perturb-deg", type=float, default=5.0)
    i.add_argument("--perturb-m", type=float, default=0.10)
    i.add_argument("--out-dir", default=".")
    i.add_argument("--show", action="store_true", help="open an Open3D viewer window at the end")
    i.set_defaults(func=cmd_icp)

    sc = sub.add_parser("score", help="rate one or more saved transforms on a camera/LiDAR pair, without running ICP")
    sc.add_argument("camera", help="camera .ply from extract")
    sc.add_argument("lidar", help="LiDAR .ply from extract")
    sc.add_argument("transforms", nargs="+", help="one or more T_lidar_camera.npy files to compare")
    sc.set_defaults(func=cmd_score)

    pl = sub.add_parser("planes", help="measure how thick flat surfaces look in a cloud (sensor noise check)")
    pl.add_argument("ply")
    pl.add_argument("--threshold", type=float, default=0.10, help="RANSAC inlier distance in metres")
    pl.add_argument("--max-planes", type=int, default=4)
    pl.add_argument("--min-points", type=int, default=3000)
    pl.set_defaults(func=cmd_planes)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
