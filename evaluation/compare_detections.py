#!/usr/bin/env python3
"""
compare_detections.py - score the LiDAR dynamic-object pipeline against the RealSense run.

Both input bags are what `rosbag record /pointcloud_dynamic /tracked_objects` wrote while each
sensor's recording was played through the pipeline with `rosparam set use_sim_time true` and
`rosbag play --clock`. Both outputs are in the LiDAR frame ("map"), because the camera run used
the calibrated transform.

Ground truth = moving objects in the CAMERA run, inside the camera's field of view only.
For every camera frame, the LiDAR frame nearest in time is compared with it:

  1. cluster the dynamic points of each frame (Euclidean, like the tracker)
  2. drop camera clusters that don't persist for a few frames (depth-noise blips)
  3. keep only clusters whose centre lies inside the camera's view (both sensors)
  4. match camera <-> LiDAR clusters one-to-one by ground-plane distance (Hungarian)
     -> hits (TP), misses (FN), false alarms (FP), position error
  5. link camera clusters over time into ground-truth tracks, and count how often the
     LiDAR tracker's ID for the same object changes (ID switches)

Times: bag RECORD times are used, not message header stamps. With --clock both runs were
recorded on the original recording clock; the Ouster's header stamps are its own uptime clock.

Usage (inside the container, ROS sourced):
  python3 compare_detections.py bags/det_camera.bag bags/det_lidar.bag calib_final/T_lidar_camera.npy
  ... --out-dir benchmark --gate 0.5 --hfov 87 --vfov 58 --max-range 5.0
"""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

DYN_TOPIC = "/pointcloud_dynamic"
TRK_TOPIC = "/tracked_objects"
_PF_DTYPE = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


# ---------------------------------------------------------------------------
# reading ROS 1 bags: native rosbag (ROS sourced) or the rosbags library as a fallback
# ---------------------------------------------------------------------------
def read_bag(path, topics):
    """Yield (topic, record_time_seconds, msg)."""
    try:
        import rosbag  # ROS 1 Noetic

        with rosbag.Bag(path) as bag:
            for topic, msg, t in bag.read_messages(topics=topics):
                yield topic, t.to_sec(), msg
        return
    except ImportError:
        pass
    from pathlib import Path

    from rosbags.highlevel import AnyReader

    with AnyReader([Path(path)]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for conn, t, raw in reader.messages(connections=conns):
            yield conn.topic, t * 1e-9, reader.deserialize(raw, conn.msgtype)


def cloud_xyz(msg):
    fields = {f.name: f for f in msg.fields}
    if not all(k in fields for k in "xyz"):
        return np.zeros((0, 3))
    dt = np.dtype({"names": list("xyz"),
                   "formats": [_PF_DTYPE[fields[k].datatype] for k in "xyz"],
                   "offsets": [int(fields[k].offset) for k in "xyz"],
                   "itemsize": int(msg.point_step)})
    n = int(msg.width) * int(msg.height)
    if n == 0:
        return np.zeros((0, 3))
    arr = np.frombuffer(bytes(msg.data), dtype=dt, count=n)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)
    return xyz[np.isfinite(xyz).all(axis=1)]


def stamp_sec(header):
    st = header.stamp
    if hasattr(st, "secs"):  # native rospy Time
        return st.secs + st.nsecs * 1e-9
    return st.sec + st.nanosec * 1e-9  # rosbags


def clock_offset(input_bag, topic, n=150):
    """record time - header stamp, from the ORIGINAL sensor bag: converts the sensor's own clock
    (e.g. Ouster uptime) to the recording clock. Recording adds only a few ms of transport delay."""
    d = []
    for _, t, msg in read_bag(input_bag, [topic]):
        d.append(t - stamp_sec(msg.header))
        if len(d) >= n:
            break
    if not d:
        sys.exit(f"no '{topic}' messages in {input_bag}")
    return float(np.median(d)), float(np.ptp(d))


def load_run(path, offset=None):
    """offset=None: use bag record times. Otherwise: frame time = header stamp + offset, i.e. the
    moment the sensor captured it, which removes the pipeline's output lag."""
    frames, markers, lags = [], [], []
    for topic, t, msg in read_bag(path, [DYN_TOPIC, TRK_TOPIC]):
        if offset is not None:
            if topic == DYN_TOPIC:
                t_cap = stamp_sec(msg.header) + offset
                lags.append(t - t_cap)
                t = t_cap
            elif msg.markers:
                t = stamp_sec(msg.markers[0].header) + offset
        if topic == DYN_TOPIC:
            frames.append((t, cloud_xyz(msg)))
        else:
            spheres, texts = [], []
            for m in msg.markers:
                p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
                if m.type == 9:      # TEXT_VIEW_FACING: the label
                    texts.append((p, m.text))
                elif m.action == 0:  # the object marker itself; its id identifies the track
                    spheres.append((p, int(m.id)))
            markers.append((t, spheres, texts))
    frames.sort(key=lambda f: f[0])
    markers.sort(key=lambda f: f[0])
    if lags:
        print(f"  {os.path.basename(path)}: pipeline output lag median {np.median(lags):.2f} s "
              f"(range {np.min(lags):.2f} to {np.max(lags):.2f} s) - removed by using capture times")
    return frames, markers


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def cluster(xyz, tol, min_pts):
    """Euclidean clustering -> list of dicts with centre, size, height, n."""
    if len(xyz) < min_pts:
        return []
    pairs = cKDTree(xyz).query_pairs(tol, output_type="ndarray")
    n = len(xyz)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    k, lab = connected_components(g, directed=False)
    out = []
    for c in range(k):
        p = xyz[lab == c]
        if len(p) < min_pts:
            continue
        lo, hi = p.min(axis=0), p.max(axis=0)
        out.append({"c": p.mean(axis=0), "n": len(p), "w": float(max(hi[:2] - lo[:2])), "h": float(hi[2] - lo[2])})
    return out


class CameraView:
    """Is a point (LiDAR frame) inside the camera's field of view and trusted depth range?"""

    def __init__(self, T_lidar_camera, hfov, vfov, min_range, max_range, margin_deg):
        self.Ti = np.linalg.inv(T_lidar_camera)
        self.h = np.deg2rad(hfov / 2 - margin_deg)
        self.v = np.deg2rad(vfov / 2 - margin_deg)
        self.rmin, self.rmax = min_range, max_range

    def cam(self, p):
        return self.Ti[:3, :3] @ p + self.Ti[:3, 3]

    def depth(self, p):
        return float(self.cam(p)[2])

    def inside(self, p):
        x, y, z = self.cam(p)
        return (self.rmin < z < self.rmax and abs(np.arctan2(x, z)) < self.h and abs(np.arctan2(y, z)) < self.v)


def persistent(frames_clusters, times, window, gate, need):
    """Keep a camera cluster only if other camera frames within +/-window s have a cluster
    within `gate` m of it in at least `need` frames (removes one-frame depth-noise blips)."""
    kept = []
    for i, (t, cl) in enumerate(zip(times, frames_clusters)):
        keep = []
        for c in cl:
            hits = 0
            for j in range(len(times)):
                if j == i or abs(times[j] - t) > window:
                    continue
                if any(np.linalg.norm(c["c"][:2] - d["c"][:2]) < gate for d in frames_clusters[j]):
                    hits += 1
            if hits >= need:
                keep.append(c)
        kept.append(keep)
    return kept


def nearest_index(times, t):
    i = int(np.searchsorted(times, t))
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(times) and (best is None or abs(times[j] - t) < abs(times[best] - t)):
            best = j
    return best


def link_tracks(times, clusters, gate, max_gap):
    """Greedy nearest-neighbour linking of camera clusters into ground-truth tracks."""
    next_id, active = 0, {}  # id -> (last_time, last_xy)
    ids = []
    for t, cl in zip(times, clusters):
        cand = [(np.linalg.norm(c["c"][:2] - xy), k, tid) for k, c in enumerate(cl)
                for tid, (lt, xy) in active.items() if t - lt <= max_gap]
        cand.sort()
        frame_ids, used_c, used_t = [None] * len(cl), set(), set()
        for d, k, tid in cand:
            if d > gate or k in used_c or tid in used_t:
                continue
            frame_ids[k] = tid
            used_c.add(k)
            used_t.add(tid)
        for k, c in enumerate(cl):
            if frame_ids[k] is None:
                frame_ids[k] = next_id
                next_id += 1
            active[frame_ids[k]] = (t, c["c"][:2])
        ids.append(frame_ids)
    return ids


def lidar_track_at(markers, mtimes, t, xy, gate, dt_max):
    """ID and label the LiDAR tracker gave to the object at xy around time t (None if none)."""
    j = nearest_index(mtimes, t)
    if j is None or abs(mtimes[j] - t) > dt_max:
        return None, None
    _, spheres, texts = markers[j]
    best = None
    for p, mid in spheres:
        d = np.linalg.norm(p[:2] - xy)
        if d < gate and (best is None or d < best[0]):
            best = (d, mid)
    label = None
    for p, txt in texts:
        if np.linalg.norm(p[:2] - xy) < gate and txt:
            label = txt
            break
    return (best[1] if best else None), label


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera_bag")
    ap.add_argument("lidar_bag")
    ap.add_argument("T_lidar_camera", help="calib_final/T_lidar_camera.npy - used for the camera's field of view")
    ap.add_argument("--out-dir", default="benchmark")
    ap.add_argument("--camera-input", default=None,
                    help="the camera bag that was PLAYED into the pipeline (e.g. bags/camera_MOVING.bag). "
                         "With --lidar-input, frames are aligned by capture time instead of record time")
    ap.add_argument("--lidar-input", default=None, help="the LiDAR bag that was played, e.g. bags/lidar_MOVING.bag")
    ap.add_argument("--camera-topic", default="/camera/camera/depth/color/points")
    ap.add_argument("--lidar-topic", default="/ouster/points")
    ap.add_argument("--camera-shift", type=float, default=0.0,
                    help="seconds added to every camera frame time; sweep it to look for leftover timing offset")
    ap.add_argument("--camera-raw", action="store_true",
                    help="the camera run was recorded WITHOUT transform_file (points still in camera axes): "
                         "apply T_lidar_camera to them here instead")
    ap.add_argument("--gate", type=float, default=0.5, help="max ground-plane distance (m) for a camera/LiDAR match")
    ap.add_argument("--max-dt", type=float, default=0.06, help="max time offset (s) between compared frames")
    ap.add_argument("--hfov", type=float, default=87.0, help="camera depth horizontal FOV (deg); D435 = 87")
    ap.add_argument("--vfov", type=float, default=58.0, help="camera depth vertical FOV (deg); D435 = 58")
    ap.add_argument("--fov-margin", type=float, default=3.0, help="degrees trimmed off each edge of the view")
    ap.add_argument("--min-range", type=float, default=0.3)
    ap.add_argument("--max-range", type=float, default=5.0, help="match the camera pre-filter's filter_limit_max")
    ap.add_argument("--cam-tol", type=float, default=0.25, help="clustering distance for camera points (m)")
    ap.add_argument("--lidar-tol", type=float, default=0.40, help="clustering distance for LiDAR points (m)")
    ap.add_argument("--cam-min-pts", type=int, default=25)
    ap.add_argument("--lidar-min-pts", type=int, default=8)
    ap.add_argument("--min-height", type=float, default=0.15, help="ignore flat smears lower than this (m)")
    ap.add_argument("--persist-window", type=float, default=0.5, help="s either side used for the blip filter")
    ap.add_argument("--persist-frames", type=int, default=2, help="other camera frames that must agree")
    a = ap.parse_args()

    T = np.load(a.T_lidar_camera)
    view = CameraView(T, a.hfov, a.vfov, a.min_range, a.max_range, a.fov_margin)

    cam_off = lid_off = None
    if a.camera_input and a.lidar_input:
        cam_off, cam_spread = clock_offset(a.camera_input, a.camera_topic)
        lid_off, lid_spread = clock_offset(a.lidar_input, a.lidar_topic)
        print(f"clock offsets (record - sensor stamp): camera {cam_off:+.3f} s, LiDAR {lid_off:+.3f} s")
        if max(cam_spread, lid_spread) > 0.5:
            print("  note: offsets vary by more than 0.5 s within a bag - timing alignment may be rough")
    elif a.camera_input or a.lidar_input:
        sys.exit("give both --camera-input and --lidar-input (or neither)")
    else:
        print("aligning frames by RECORD time. Add --camera-input/--lidar-input to align by capture time;")
        print("the detector's output lag differs between sensors, which shifts moving objects apart")
    print("reading bags ...")
    cam_frames, _ = load_run(a.camera_bag, cam_off)
    lid_frames, lid_markers = load_run(a.lidar_bag, lid_off)
    if not cam_frames or not lid_frames:
        sys.exit(f"no {DYN_TOPIC} messages in one of the bags")
    if a.camera_raw:
        R, t3 = T[:3, :3], T[:3, 3]
        cam_frames = [(t, x @ R.T + t3) for t, x in cam_frames]
        print("camera points: applying T_lidar_camera here (--camera-raw)")
    if a.camera_shift:
        cam_frames = [(t + a.camera_shift, x) for t, x in cam_frames]
    ct = np.array([f[0] for f in cam_frames])
    lt = np.array([f[0] for f in lid_frames])
    mt = np.array([m[0] for m in lid_markers])
    t0, t1 = max(ct[0], lt[0]), min(ct[-1], lt[-1])
    print(f"camera: {len(ct)} frames ({len(ct) / (ct[-1] - ct[0]):.1f} Hz)   "
          f"LiDAR: {len(lt)} frames ({len(lt) / (lt[-1] - lt[0]):.1f} Hz)   overlap: {t1 - t0:.1f} s")
    if t1 <= t0:
        sys.exit("the two runs don't overlap in time - were both played with --clock and use_sim_time?")

    def tall(c):
        return c["h"] >= a.min_height

    cam_cl = [[c for c in cluster(x, a.cam_tol, a.cam_min_pts) if tall(c)] for _, x in cam_frames]
    raw_gt = sum(len(c) for c in cam_cl)
    cam_cl = persistent(cam_cl, ct, a.persist_window, a.gate, a.persist_frames)
    before_crop = sum(len(c) for c in cam_cl)
    cam_cl = [[c for c in cl if view.inside(c["c"])] for cl in cam_cl]
    if before_crop and not any(cam_cl) and not a.camera_raw:
        print("WARNING: no camera detection lies inside the camera's view in the LiDAR frame. If the camera run")
        print("         was recorded without transform_file:=..., rerun this with --camera-raw")
    print(f"camera clusters: {raw_gt} before, {sum(len(c) for c in cam_cl)} after the blip filter + view crop")

    lid_cache = {}
    rows, errors, per_range = [], [], defaultdict(lambda: [0, 0, 0])  # range bin -> [tp, fn, fp]
    gt_ids = link_tracks(ct, cam_cl, a.gate, max_gap=0.5)
    gt_hist = defaultdict(list)  # gt track -> [(t, hit, lidar_track_id or None, label)]
    tp = fn = fp = 0
    used = 0
    bins = [(0, 2), (2, 3), (3, 4), (4, 99)]

    def rbin(d):
        for lo, hi in bins:
            if lo <= d < hi:
                return f"{lo}-{hi} m" if hi < 99 else f"{lo}+ m"

    for i, (t, gt) in enumerate(zip(ct, cam_cl)):
        if not (t0 <= t <= t1):
            continue
        j = nearest_index(lt, t)
        if abs(lt[j] - t) > a.max_dt:
            continue
        used += 1
        if j not in lid_cache:
            lid_cache[j] = [c for c in cluster(lid_frames[j][1], a.lidar_tol, a.lidar_min_pts)
                            if tall(c) and view.inside(c["c"])]
        det = lid_cache[j]
        matched_gt, matched_det = set(), set()
        if gt and det:
            D = np.array([[np.linalg.norm(g["c"][:2] - d["c"][:2]) for d in det] for g in gt])
            for r, c in zip(*linear_sum_assignment(D)):
                if D[r, c] <= a.gate:
                    matched_gt.add(r)
                    matched_det.add(c)
                    errors.append(D[r, c])
                    per_range[rbin(view.depth(gt[r]["c"]))][0] += 1
                    lid_id, label = lidar_track_at(lid_markers, mt, t, det[c]["c"][:2], a.gate, 0.1)
                    gt_hist[gt_ids[i][r]].append((t, True, lid_id, label))
        for r, g in enumerate(gt):
            if r not in matched_gt:
                per_range[rbin(view.depth(g["c"]))][1] += 1
                gt_hist[gt_ids[i][r]].append((t, False, None, None))
        for c, d in enumerate(det):
            if c not in matched_det:
                per_range[rbin(view.depth(d["c"]))][2] += 1
        tp += len(matched_gt)
        fn += len(gt) - len(matched_gt)
        fp += len(det) - len(matched_det)
        rows.append([f"{t - t0:.2f}", len(gt), len(det), len(matched_gt), len(gt) - len(matched_gt), len(det) - len(matched_det)])

    if used == 0:
        sys.exit("no camera frame had a LiDAR frame within --max-dt; raise --max-dt")

    # --- report -------------------------------------------------------------
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    print(f"\n=== detection (inside the camera's view, {used} compared frames) ===")
    print(f"ground-truth objects (camera): {tp + fn}   LiDAR detections: {tp + fp}")
    print(f"hits {tp}   misses {fn}   false alarms {fp}")
    print(f"recall (share of moving objects the LiDAR found): {rec * 100:.1f}%")
    print(f"precision (share of LiDAR detections that were real): {prec * 100:.1f}%")
    print(f"F1: {f1:.3f}")
    if errors:
        e = np.array(errors) * 100
        print(f"position error of hits: median {np.median(e):.1f} cm, mean {e.mean():.1f} cm, 90th pct {np.percentile(e, 90):.1f} cm")
    print("\nby distance from the camera:      hits  misses  false   recall  precision")
    for lo, hi in bins:
        k = f"{lo}-{hi} m" if hi < 99 else f"{lo}+ m"
        h, m, f = per_range[k]
        if h + m + f:
            r_ = f"{h / (h + m) * 100:5.1f}%" if h + m else "   - "
            p_ = f"{h / (h + f) * 100:5.1f}%" if h + f else "   - "
            print(f"  {k:>8}                     {h:6d} {m:7d} {f:6d}   {r_}   {p_}")

    print("\n=== tracks (ground-truth objects followed over time) ===")
    switches_total, track_rows = 0, []
    for gid, hist in sorted(gt_hist.items()):
        if len(hist) < 3:
            continue  # too short to say anything
        ids = [h[2] for h in hist if h[2] is not None]
        sw = sum(1 for p, q in zip(ids, ids[1:]) if p != q)
        switches_total += sw
        cov = sum(1 for h in hist if h[1]) / len(hist)
        labels = Counter(h[3] for h in hist if h[3])
        top = labels.most_common(1)[0][0] if labels else "-"
        track_rows.append([gid, f"{hist[0][0] - t0:.1f}", f"{hist[-1][0] - t0:.1f}", len(hist),
                           f"{cov * 100:.0f}", len(set(ids)), sw, top])
    print(" gt id   from(s)  to(s)  frames  tracked%  LiDAR ids  switches  most common LiDAR label")
    for r in track_rows:
        print(f" {r[0]:5d}  {r[1]:>7}  {r[2]:>5}  {r[3]:6d}  {r[4]:>7}%  {r[5]:9d}  {r[6]:8d}  {r[7]}")
    print(f"total ID switches: {switches_total}   (lower is better; each one = the tracker gave the same object a new ID)")
    print("Check the labels against the RGB video: the camera can't provide labels itself.")

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "per_frame.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "camera_objects", "lidar_detections", "hits", "misses", "false_alarms"])
        w.writerows(rows)
    with open(os.path.join(a.out_dir, "tracks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt_id", "from_s", "to_s", "frames", "tracked_pct", "lidar_ids", "id_switches", "lidar_label"])
        w.writerows(track_rows)
    print(f"\nsaved: {a.out_dir}/per_frame.csv, {a.out_dir}/tracks.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        R = np.array([[float(x) for x in r] for r in rows])
        tt, gt_n, hit_n, fa_n = R[:, 0], R[:, 1], R[:, 3], R[:, 5]
        win = 2.0  # seconds, rolling window
        rr, pp = [], []
        for t in tt:
            m = np.abs(tt - t) <= win / 2
            g, h, f = gt_n[m].sum(), hit_n[m].sum(), fa_n[m].sum()
            rr.append(100 * h / g if g else np.nan)
            pp.append(100 * h / (h + f) if h + f else np.nan)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        ax1.plot(tt, rr, lw=1.8, color="#2a6fdb", label="recall: moving objects found by the LiDAR")
        ax1.plot(tt, pp, lw=1.8, color="#d9822b", label="precision: LiDAR detections that were real")
        ax1.set_ylim(0, 105)
        ax1.set_ylabel(f"% ({win:.0f} s rolling)")
        ax1.legend(loc="lower left", frameon=False)
        ax2.step(tt, gt_n, where="mid", lw=1.2, color="#555555", label="moving objects in camera view")
        ax2.set_ylabel("objects")
        ax2.set_xlabel("time (s)")
        ax2.legend(loc="upper right", frameon=False)
        for ax in (ax1, ax2):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "timeline.png"), dpi=130)
        print(f"saved: {a.out_dir}/timeline.png")
    except Exception as e:  # plotting is optional; the numbers above are the result
        print(f"(timeline plot skipped: {e})")


if __name__ == "__main__":
    main()
