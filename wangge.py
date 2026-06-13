

import cv2
import numpy as np
from pathlib import Path


# =========================
# 1. 需要你修改的参数
# =========================


INPUT_DIR = "/media/amax/PortableSSD/test/crop/DJI_20250612194622_0018_V"
OUTPUT_DIR = "/media/amax/PortableSSD/test/crop/DJI_20250612194622_0018_V_grid_small"

ROWS = 20
COLS = 20

LINE_COLOR = (0, 255, 0)
LINE_THICKNESS = 1

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


# =========================
# 2. 读取图片，支持中文路径
# =========================

def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


# =========================
# 3. 保存图片，支持中文路径
# =========================

def imwrite_unicode(path, img):
    ext = Path(path).suffix
    success, encoded_img = cv2.imencode(ext, img)

    if success:
        encoded_img.tofile(str(path))
    else:
        print(f"保存失败: {path}")


# =========================
# 4. 缩小图片两倍
# =========================

def resize_to_512_width(img):
    """
    按比例缩放图片。
    如果原图宽度是 3840，则缩放到宽度 512。
    高度也按相同比例缩放。
    """

    h, w = img.shape[:2]

    scale = 512 / w

    new_w = 512
    new_h = int(round(h * scale))

    img_small = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return img_small


# =========================
# 5. 给图片画网格
# =========================

def draw_grid(img, rows, cols):
    h, w = img.shape[:2]

    cell_w = w / cols
    cell_h = h / rows

    # 画竖线
    for c in range(cols + 1):
        x = int(round(c * cell_w))

        cv2.line(
            img,
            (x, 0),
            (x, h),
            LINE_COLOR,
            LINE_THICKNESS
        )

    # 画横线
    for r in range(rows + 1):
        y = int(round(r * cell_h))

        cv2.line(
            img,
            (0, y),
            (w, y),
            LINE_COLOR,
            LINE_THICKNESS
        )

    return img


# =========================
# 6. 批量处理
# =========================

def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []

    for ext in IMAGE_EXTS:
        image_paths.extend(input_dir.glob(f"*{ext}"))

    print(f"找到 {len(image_paths)} 张图片")

    for img_path in image_paths:
        img = imread_unicode(img_path)

        if img is None:
            print(f"读取失败: {img_path}")
            continue

        # 第一步：先缩小两倍
        img_small = resize_to_512_width(img)

        # 第二步：再画网格
        img_grid = draw_grid(img_small.copy(), ROWS, COLS)

        save_path = output_dir / img_path.name
        imwrite_unicode(save_path, img_grid)

        print(f"已保存: {save_path}")

    print("全部处理完成")


if __name__ == "__main__":
    main()