import os

import cv2
import numpy as np

# 复用 target_project 的相机模型与投影逻辑（同一个 pose）
from target_project import load_poses, load_targets_3d, load_gt_2d, project


# ===================== 配置（按需修改） =====================
SEQ = "DJI_20250612194622_0018_V"

# 真实图片目录: {seq}/{name}.png
IMAGES_DIR = f"/media/amax/AE0E2AFD0E2ABE69/datasets/images/{SEQ}"

# 同一个 pose（所有 3D 点都用它投影）
POSE_FILE = f"/media/amax/AE0E2AFD0E2ABE69/datasets/poses/{SEQ}.txt"

# 不同来源的 3D 目标点 (tag, BGR颜色, 文件)
TARGET_3D_FILES = [
    ("gt",   (0, 255, 0),   f"/home/amax/Downloads/out-lxy_pose/gt/{SEQ}.txt"),
    ("crop", (0, 165, 255), f"/home/amax/Downloads/out-lxy_pose/crop/{SEQ}.txt"),
    ("ya",   (0, 0, 255),   f"/home/amax/Downloads/out-lxy_pose/ya/{SEQ}.txt"),
]

# 操作员点击像素真值 (tag, BGR颜色, 文件)，可设为 None
GT_2D_FILE = f"/media/amax/AE0E2AFD0E2ABE69/datasets/target_pos/{SEQ}_xy.txt"
GT_2D_COLOR = (255, 255, 0)

# 只画这些帧；留空 [] 表示全部
FRAMES = []

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "overlay_out", SEQ
)
# ==========================================================


def draw_marker(img, u, v, color, label):
    """在像素 (u,v) 画十字+圆圈+文字，自动裁剪到画面内仍标注。"""
    h, w = img.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    inside = 0 <= ui < w and 0 <= vi < h
    cu = min(max(ui, 0), w - 1)
    cv_ = min(max(vi, 0), h - 1)
    cv2.circle(img, (cu, cv_), 14, color, 3)
    cv2.line(img, (cu - 22, cv_), (cu + 22, cv_), color, 2)
    cv2.line(img, (cu, cv_ - 22), (cu, cv_ + 22), color, 2)
    txt = label if inside else f"{label}(out)"
    cv2.putText(img, txt, (cu + 18, cv_ - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def main():
    poses = load_poses(POSE_FILE)
    sources = [(tag, color, load_targets_3d(path)) for tag, color, path in TARGET_3D_FILES]
    gt_2d = load_gt_2d(GT_2D_FILE) if GT_2D_FILE else {}

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 取所有来源都有的帧
    names = set(poses)
    for _, _, tgt in sources:
        names &= set(tgt)
    if FRAMES:
        names &= set(FRAMES)
    names = sorted(names, key=lambda n: int(n.split("_")[0]) if n.split("_")[0].isdigit() else 0)

    n_ok = 0
    for name in names:
        img_path = os.path.join(IMAGES_DIR, name)
        if not os.path.exists(img_path):
            print(f"[跳过] 无图片: {img_path}")
            continue
        img = cv2.imread(img_path)
        if img is None:
            print(f"[跳过] 读图失败: {img_path}")
            continue

        pose = poses[name]
        legend = []
        for tag, color, tgt in sources:
            u, v, in_front = project(pose, tgt[name])
            if not in_front:
                print(f"[{name}] {tag} 在相机背面，跳过")
                continue
            draw_marker(img, u, v, color, tag)
            legend.append((f"{tag}: ({u:.0f},{v:.0f})", color))

        if name in gt_2d:
            gu, gv = gt_2d[name]
            draw_marker(img, gu, gv, GT_2D_COLOR, "click")
            legend.append((f"click: ({gu:.0f},{gv:.0f})", GT_2D_COLOR))

        # 左上角图例
        y0 = 40
        for text, color in legend:
            cv2.putText(img, text, (30, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
            y0 += 40

        out_path = os.path.join(OUTPUT_DIR, name)
        cv2.imwrite(out_path, img)
        n_ok += 1

    print(f"\n完成 {n_ok}/{len(names)} 帧，标注图已写入: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
