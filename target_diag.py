import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import target_project as tp  # 复用 build_camera_T / load_* / K
from transform import WGS84_to_ECEF


# ===================== 配置 =====================
# 只需填序列名，根目录固定
SEQUENCES = [
    "DJI_20250612182732_0001_V",
    "DJI_20250612182017_0001_V",
    "DJI_20250612183852_0005_V",
    "DJI_20250612194903_0021_V" , 
    "DJI_20250612193930_0012_V",
    "DJI_20250612194150_0014_V",
    "DJI_20250612194622_0018_V",
]

# 各类文件根目录（{seq} 会被替换）
RTK_TEMPLATE = "/home/amax/Downloads/out-lxy_pose/gt/{seq}.txt"   # 目标真值 lon lat alt
CLICK_TEMPLATE = "/media/amax/AE0E2AFD0E2ABE69/datasets/target_pos/{seq}_xy.txt"        # 操作员点击像素 u v
POSE_SOURCES = {
    "datasets": "/media/amax/AE0E2AFD0E2ABE69/datasets/poses/{seq}.txt",
    "crop": "/media/amax/PS2000/ral/outputs_5090/crop/{seq}.txt",
    "ya": "/media/amax/PS2000/ral/outputs_ya/{seq}.txt",
}
# ================================================


def project_point(pose, P_ecef):
    T = tp.build_camera_T(pose)
    m = np.linalg.inv(T[:3, :3]) @ (P_ecef - T[:3, 3])
    h = tp.K @ m
    return h[0] / h[2], h[1] / h[2]


def diagnose_sequence(seq):
    """返回 {src: dict(err, du, dv, yaw)} 的逐帧数组；文件缺失返回 None。"""
    rtk_path = RTK_TEMPLATE.format(seq=seq)
    click_path = CLICK_TEMPLATE.format(seq=seq)
    if not (os.path.isfile(rtk_path) and os.path.isfile(click_path)):
        print(f"[跳过] {seq}: 缺 RTK 或 click 文件")
        return None

    rtk = tp.load_targets_3d(rtk_path)
    click = tp.load_gt_2d(click_path)

    out = {}
    for tag, tmpl in POSE_SOURCES.items():
        pose_path = tmpl.format(seq=seq)
        if not os.path.isfile(pose_path):
            print(f"[跳过] {seq}/{tag}: 缺 pose 文件")
            continue
        poses = tp.load_poses(pose_path)
        names = [n for n in rtk if n in poses and n in click]
        du, dv, err, yaw = [], [], [], []
        for n in names:
            P = np.array(WGS84_to_ECEF(list(rtk[n])))
            u, v = project_point(poses[n], P)
            gx, gy = click[n]
            du.append(u - gx)
            dv.append(v - gy)
            err.append(np.hypot(u - gx, v - gy))
            yaw.append(poses[n][5])  # [lon,lat,alt,roll,pitch,yaw]
        out[tag] = {
            "err": np.array(err),
            "du": np.array(du),
            "dv": np.array(dv),
            "yaw": np.array(yaw),
        }
    return out


def main():
    agg = {tag: {"du": [], "dv": [], "err": [], "yaw": []} for tag in POSE_SOURCES}

    for seq in SEQUENCES:
        res = diagnose_sequence(seq)
        if res is None:
            continue
        print(f"\n=== {seq} ===")
        for tag in POSE_SOURCES:
            if tag not in res:
                continue
            r = res[tag]
            print(
                f"  {tag:9s} n={len(r['err']):4d} err_mean={r['err'].mean():6.2f}px "
                f"du={r['du'].mean():+7.2f}(std{r['du'].std():5.1f}) "
                f"dv={r['dv'].mean():+7.2f}(std{r['dv'].std():5.1f})"
            )
            for k in agg[tag]:
                agg[tag][k].append(res[tag][k])

    print("\n========== 全部序列汇总 ==========")
    for tag in POSE_SOURCES:
        if not agg[tag]["err"]:
            continue
        du = np.concatenate(agg[tag]["du"])
        dv = np.concatenate(agg[tag]["dv"])
        err = np.concatenate(agg[tag]["err"])
        yaw = np.concatenate(agg[tag]["yaw"])
        # du 对 yaw 回归: du = a*yaw + b
        a, b = np.polyfit(yaw, du, 1)
        print(
            f"{tag:9s} N={len(err):5d} err_mean={err.mean():6.2f}px | "
            f"系统偏移 du={du.mean():+7.2f}(std{du.std():5.1f}) dv={dv.mean():+7.2f}(std{dv.std():5.1f}) | "
            f"du~yaw: 斜率={a:+.3f}px/deg 截距={b:+.2f}px"
        )
    print("\n解读: du 均值=常量视轴偏置; du~yaw 斜率显著=偏航零位/比例问题; datasets 偏移最大=onboard 先验有系统偏差")


if __name__ == "__main__":
    main()
