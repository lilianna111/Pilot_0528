import os
import sys

import numpy as np
import pyproj
from osgeo import gdal

# 复用 ray_casting.py 中已验证的射线投射 + DSM 求交逻辑
_RAY_CASTING_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "PiLoT", "PiLoT", "pixloc", "crop",
)
sys.path.insert(0, _RAY_CASTING_DIR)
from ray_casting import TargetLocation  # noqa: E402


# ===================== 配置（按需修改） =====================
POSE_DIR = "/media/amax/PS2000/ral/outputs_ya"
OUTPUT_DIR = "/media/amax/AE0E2AFD0E2ABE69/datasets/ral/target/ya"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

TARGET_2D_DIR = "/media/amax/AE0E2AFD0E2ABE69/datasets/target_pos"
DSM_TIF = "/media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/DSM0.3_DSM_merge.tif"

SEQUENCES = [
    "DJI_20250612182732_0001_V",
    "DJI_20250612182017_0001_V",
    "DJI_20250612183852_0005_V",
    "DJI_20250612194903_0021_V" , 
    "DJI_20250612193930_0012_V",
    "DJI_20250612194150_0014_V",
    "DJI_20250612194622_0018_V",
]

# 相机内参 K (3x3)，由 [width, height, fx, fy, cx, cy] 构造
_CAM = [3840, 2160, 2700.0, 2700.0, 1915.7, 1075.1]
K = [
    [_CAM[2], 0.0, _CAM[4]],
    [0.0, _CAM[3], _CAM[5]],
    [0.0, 0.0, 1.0],
]

# 射线采样点数（沿射线在 DSM 上找交点时的采样数）
NUM_SAMPLE = 40000

# 坐标系：WGS84 经纬度 <-> 投影平面（与 ray_casting.py 一致）
PROJ_CRS = "EPSG:4547"
# ==========================================================


def load_poses(pose_file):
    """每行: image_name lon lat alt roll pitch yaw"""
    poses = {}
    with open(pose_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 7:
                poses[parts[0]] = [float(v) for v in parts[1:7]]
    return poses


def load_targets(target_file):
    """每行: image_name u v"""
    targets = {}
    with open(target_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                targets[parts[0]] = [float(parts[1]), float(parts[2])]
    return targets


def load_dsm(dsm_tif):
    """读取 DSM，返回 (area, geotransform, area_minZ)，并缓存为 npy。"""
    npy_path = dsm_tif.replace(".tif", ".npy")
    geo_path = dsm_tif.replace(".tif", ".txt.npy")
    if os.path.isfile(npy_path) and os.path.isfile(geo_path):
        area = np.load(npy_path)
        geotransform = np.load(geo_path)
        area_minZ = np.ma.masked_values(area, -9999).min()
        return area, geotransform, area_minZ
    return TargetLocation.dsm2npy(dsm_tif, npy_path, geo_path)


def process_sequence(seq, area, geotransform, area_minZ, locator, proj_to_wgs84):
    pose_file = os.path.join(POSE_DIR, f"{seq}.txt")
    target_2d_file = os.path.join(TARGET_2D_DIR, f"{seq}_xy.txt")
    output_file = os.path.join(OUTPUT_DIR, f"{seq}.txt")

    if not os.path.isfile(pose_file):
        print(f"[跳过] pose 文件不存在: {pose_file}")
        return
    if not os.path.isfile(target_2d_file):
        print(f"[跳过] target 文件不存在: {target_2d_file}")
        return

    poses = load_poses(pose_file)
    targets = load_targets(target_2d_file)

    results = []
    for image_name, uv in targets.items():
        if image_name not in poses:
            print(f"[跳过] 无 pose: {image_name}")
            continue

        pose = poses[image_name]  # [lon, lat, alt, roll, pitch, yaw]
        points, _, _ = locator.caculate_predictXYZ_batch(
            K, pose, [uv], area, geotransform, area_minZ, num_sample=NUM_SAMPLE
        )
        x_proj, y_proj, z = points[0]

        lon_target, lat_target = proj_to_wgs84.transform(x_proj, y_proj)
        alt_target = float(z)

        results.append((image_name, lon_target, lat_target, alt_target))
        print(f"{image_name} {lon_target:.8f} {lat_target:.8f} {alt_target:.4f}")

    with open(output_file, "w") as f:
        for image_name, lon, lat, alt in results:
            f.write(f"{image_name} {lon:.8f} {lat:.8f} {alt:.4f}\n")

    print(f"完成 {seq}，共 {len(results)} 帧，结果已写入: {output_file}\n")


def main():
    area, geotransform, area_minZ = load_dsm(DSM_TIF)
    locator = TargetLocation({}, use_dsm=False)
    proj_to_wgs84 = pyproj.Transformer.from_crs(PROJ_CRS, "EPSG:4326", always_xy=True)

    for seq in SEQUENCES:
        print(f"==== 正在处理 {seq} ====")
        process_sequence(seq, area, geotransform, area_minZ, locator, proj_to_wgs84)


if __name__ == "__main__":
    main()
