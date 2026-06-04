# 16:02 锚点 patch 包（来自聊天转录 L≤181）

本目录 **不依赖** 当前已改乱的 PiLoT 工作区，只依赖：

1. 转录 `6dc00ec9-…jsonl` 里 L181 前的 `StrReplace` / `Write`
2. 你在 **另一文件夹** 里准备的 **聊天开始前基线** 源码

## 文件说明

| 文件 | 含义 |
|------|------|
| `MANIFEST.json` | 36 步顺序、目标路径、对应 `.old`/`.new`/`.full` |
| `NNN_Lxxx_StrReplace_….old` | 该步替换前的精确片段（必须在基线里能搜到） |
| `NNN_Lxxx_StrReplace_….new` | 替换后片段 |
| `008_L47_Write_….full` | 新建 `verify_p2dr.py` 的全文 |
| `apply_to_target.py` | 按顺序自动应用 |

## 使用步骤

```bash
# 1. 在另一目录放好「聊天前」的 PiLoT（含 DirectAbsoluteCostCuda/setup.py 等）
OTHER=/path/to/your/baseline/PiLoT

# 2. 应用全部 patch（任一步失败会停）
python3 docs/16x02_patches/apply_to_target.py "$OTHER"

# 3. 编译 CUDA
cd "$OTHER/DirectAbsoluteCostCuda"
rm -rf build dist *.egg-info
python setup.py build_ext --inplace
python verify_p2dr.py

# 4. 按 docs/16x02锚点复现指南_聊天记录版.md §7 做 grep + 跑一帧验收
```

## 注意

- **起点必须是基线**：若 `OTHER` 里已是改过的树，很多步会 `old_string not found`。
- **第 007 步**（L45）向 `.cu` 插入约 11k 字符内核；基线 `.cu` 需与 `007_….old` 一致（通常是 `_ya` 版末尾占位注释那段）。
- patch **不包含** `main.py` / `get_depth.py` 等（L181 前聊天未改）。
