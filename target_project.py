import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

# 复用参考代码 (get_depth.py / 4_verify_matches_npy.py) 的 WGS84(4326)->ECEF 相机模型
_PREPROCESS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "PiLoT", "PiLoT", "preprocess",
)
sys.path.insert(0, _PREPROCESS_DIR)
from transform import WGS84_to_ECEF, get_rotation_enu_in_ecef  # noqa: E402


# ===================== 配置（按需修改） =====================
# 每个 pose 文件输出一个像素结果文件：(tag, pose_file)
POSE_FILES = [
    ("crop", "/media/amax/PS2000/ral/outputs_5090/crop/DJI_20250612194622_0018_V.txt"),
    ("ya", "/media/amax/PS2000/ral/outputs_ya/DJI_20250612194622_0018_V.txt"),
    ("gt", "/media/amax/AE0E2AFD0E2ABE69/datasets/poses/DJI_20250612194622_0018_V.txt"),
]

# 每帧目标点经纬高: name lon lat alt
TARGET_3D_FILE = "/home/amax/Downloads/out-lxy_pose/gt/DJI_20250612194622_0018_V.txt"

# 真值 2D 像素: name u v
GT_2D_FILE = "/media/amax/AE0E2AFD0E2ABE69/datasets/target_pos/DJI_20250612194622_0018_V_xy.txt"

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 相机内参 K (3x3)，由 [width, height, fx, fy, cx, cy] 构造
_CAM = [3840, 2160, 2700.0, 2700.0, 1915.7, 1075.1]
K = np.array([
    [_CAM[2], 0.0, _CAM[4]],
    [0.0, _CAM[3], _CAM[5]],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
# ==========================================================


def load_poses(pose_file):
    """每行: name lon lat alt roll pitch yaw"""
    poses = {}
    with open(pose_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 7:
                poses[parts[0]] = [float(v) for v in parts[1:7]]
    return poses


def load_targets_3d(target_file):
    """每行: name lon lat alt"""
    targets = {}
    with open(target_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                targets[parts[0]] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return targets


def load_gt_2d(gt_file):
    """每行: name u v"""
    gt = {}
    with open(gt_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                gt[parts[0]] = (float(parts[1]), float(parts[2]))
    return gt


def build_camera_T(pose):
    """按参考代码 (transform.get_matrix / 4_verify_matches_npy.py) 构造相机->世界(ECEF)位姿。
    pose: [lon, lat, alt, roll, pitch, yaw]
    """
    lon, lat, alt, roll, pitch, yaw = pose
    euler_angles = [pitch, roll, yaw]
    translation = [lon, lat, alt]

    rot_pose_in_ned = R.from_euler("xyz", euler_angles, degrees=True).as_matrix()
    rot_ned_in_ecef = get_rotation_enu_in_ecef(lon, lat)
    R_c2w = np.matmul(rot_ned_in_ecef, rot_pose_in_ned)
    t_c2w = np.array(WGS84_to_ECEF(translation), dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_c2w
    T[:3, 3] = t_c2w
    T[:3, 1] = -T[:3, 1]  # Y 轴取反，投影后二维原点在左上角
    T[:3, 2] = -T[:3, 2]  # Z 轴取反
    return T


def project(pose, target_lla):
    """把目标 3D 点(WGS84 经纬高)投影到该帧像素坐标 (u, v)。
    与 get_points2D_ECEF_projection 等价: uv = K @ R^-1 @ (P_ecef - t_ecef)
    """
    T = build_camera_T(pose)
    R_world = T[:3, :3]
    cam_center = T[:3, 3]

    p_world = np.array(WGS84_to_ECEF(list(target_lla)), dtype=np.float64)

    p_cam = np.linalg.inv(R_world) @ (p_world - cam_center)
    uv_homo = K @ p_cam
    u = uv_homo[0] / uv_homo[2]
    v = uv_homo[1] / uv_homo[2]
    in_front = uv_homo[2] > 0
    return u, v, in_front


def write_compare_table(per_source, tags, gt_2d):
    """汇总三源像素结果与真值对比表。"""
    all_names = sorted(
        {name for res in per_source.values() for name in res},
        key=lambda n: int(n.split("_")[0]) if n.split("_")[0].isdigit() else n,
    )
    out_path = os.path.join(OUTPUT_DIR, "target_pixel_compare.txt")

    cols = [f"{t}_u {t}_v" for t in tags]
    pairs = [(tags[i], tags[j]) for i in range(len(tags)) for j in range(i + 1, len(tags))]
    pair_cols = [f"d_{a}_{b}" for a, b in pairs]
    gt_cols = ["gt_u gt_v"] + [f"d_{t}_gt" for t in tags]
    header = "name " + " ".join(cols) + " " + " ".join(gt_cols) + " " + " ".join(pair_cols)

    gt_errors = {t: [] for t in tags}
    with open(out_path, "w") as f:
        f.write(header + "\n")
        for name in all_names:
            row = [name]
            uv = {}
            for t in tags:
                if name in per_source[t]:
                    u, v = per_source[t][name]
                    uv[t] = (u, v)
                    row.append(f"{u:.2f} {v:.2f}")
                else:
                    row.append("nan nan")
            if name in gt_2d:
                gu, gv = gt_2d[name]
                row.append(f"{gu:.2f} {gv:.2f}")
                for t in tags:
                    if t in uv:
                        d = np.hypot(uv[t][0] - gu, uv[t][1] - gv)
                        gt_errors[t].append(d)
                        row.append(f"{d:.2f}")
                    else:
                        row.append("nan")
            else:
                row.append("nan nan")
                row.extend(["nan"] * len(tags))
            for a, b in pairs:
                if a in uv and b in uv:
                    d = np.hypot(uv[a][0] - uv[b][0], uv[a][1] - uv[b][1])
                    row.append(f"{d:.2f}")
                else:
                    row.append("nan")
            f.write(" ".join(row) + "\n")
    return out_path, header, all_names, gt_errors


def main():
    targets = load_targets_3d(TARGET_3D_FILE)
    gt_2d = load_gt_2d(GT_2D_FILE)

    per_source = {}
    tags = []
    for tag, pose_file in POSE_FILES:
        tags.append(tag)
        poses = load_poses(pose_file)
        out_path = os.path.join(OUTPUT_DIR, f"target_pixel_{tag}.txt")
        results = []
        per_source[tag] = {}
        for image_name, target_lla in targets.items():
            if image_name not in poses:
                continue
            u, v, in_front = project(poses[image_name], target_lla)
            results.append((image_name, u, v))
            per_source[tag][image_name] = (u, v)

        with open(out_path, "w") as f:
            for image_name, u, v in results:
                f.write(f"{image_name} {u:.2f} {v:.2f}\n")
        print(f"[{tag}] 完成 {len(results)} 帧 -> {out_path}")

    cmp_path, header, all_names, gt_errors = write_compare_table(per_source, tags, gt_2d)
    print(f"\n三源对比表 -> {cmp_path}\n")
    print(header)
    with open(cmp_path) as f:
        lines = f.read().splitlines()[1:]
    for line in lines[:10]:
        print(line)
    print("...")
    for line in lines[-5:]:
        print(line)

    print("\n相对真值像素误差 (px):")
    for t in tags:
        errs = np.array(gt_errors[t])
        print(
            f"  [{t}] mean={errs.mean():.2f}  median={np.median(errs):.2f}  "
            f"max={errs.max():.2f}  min={errs.min():.2f}"
        )


if __name__ == "__main__":
    main()
