# `main.py` 全流程、CUDA 路径、Cost 与 LM 优化实现说明

> 分析对象：仓库根目录 `main.py` 及其**实际调用链**  
> 代码快照：Git `153712a`  
> 生成日期：2026-06-28  
> 本文只解释当前代码，不描述同仓库中未被 `main.py` 调用的历史版本。

## 1. 先给结论

当前系统是一个“**动态 DOM/DSM 地图裁剪 + 稠密特征直接对齐 + 多候选位姿 LM 优化 + 上一帧结果反馈**”的定位流水线。

它不是纯 CPU，也不是全部 CUDA 化，而是混合实现：

- CPU：GeoTIFF/DSM/DOM 读取、四角射线与 DSM 求交、透视裁剪、OpenCV resize、随机采样、`pyproj` 坐标转换、部分深度/角度先验计算。
- PyTorch CUDA：候选位姿生成、局部 ECEF 点云、相机与 Pose 张量、MobileOne + U-Net 特征网络、多尺度 LM 张量计算、6×6 线性系统求解。
- 自定义 CUDA 扩展：`DirectAbsoluteCostCuda/p2dr_kernel.inc` 中的 `residual_jacobian_p2dr_cuda()`，融合计算投影、特征采样、特征残差、雅可比、鲁棒权重、梯度与 Hessian。
- CPU/GPU 混合先验：深度与角度先验在启用时会把候选位姿暂时搬到 CPU，执行 ECEF/WGS84/DSM 相关计算，再把残差与 Jacobian 搬回 GPU，与 CUDA 投影项融合。

当前真正使用的 cost 文件是：

```text
pixloc/pixlib/geometry/costs.py
```

原因是：

```text
LearnedOptimizer
  -> 继承 BaseOptimizer
  -> BaseOptimizer._init()
  -> from ..geometry.costs import DirectAbsoluteCost2
  -> self.cost_fn = DirectAbsoluteCost2()
```

仓库根目录的 `costs.py`、`DirectAbsoluteCostCuda/costs_quat.py`，以及各种 `*_depth.py`、`*_stable.py`、`*_ya.py` 不是本入口的 active cost 路径。

## 2. 总体调用链

```text
main.py::__main__
  ├─ 读取 configs/feicuiwan_m4t.yaml
  ├─ DualProcessTask(config, name)
  │   ├─ 读取首帧 GT 位姿作为初始反馈位姿
  │   ├─ 构造 query/render Camera
  │   ├─ 读取整段 query 图像列表
  │   └─ 初始化 pose_q
  └─ DualProcessTask.run()
      ├─ spawn rendering_worker 进程
      │   ├─ 一次性加载 DOM/DSM/DSM-npy
      │   ├─ 从 pose_q 取当前先验位姿
      │   ├─ DSM 四角射线求交
      │   ├─ DOM/DSM 透视裁剪为参考图及逐像素 3D 点
      │   ├─ resize/padding
      │   ├─ 随机选择最多 500 个有效 2D-3D 点
      │   └─ task_q -> 定位进程
      └─ spawn localization_worker 进程
          ├─ 创建 RenderLocalizer，加载 checkpoint 到 GPU
          ├─ 每帧从 task_q 取参考图与 2D-3D 点
          ├─ get_3D_samples_v3：EPSG:4547 -> ECEF、中心化、生成 1210 个候选
          ├─ query/reference 稠密特征提取
          ├─ coarse-to-fine LM：level 2 -> 1 -> 0
          │   ├─ DirectAbsoluteCost2
          │   │   ├─ CUDA 投影/特征残差项
          │   │   ├─ DSM 深度先验
          │   │   └─ roll/pitch 角度先验
          │   ├─ 组装 grad/Hessian
          │   ├─ LM 阻尼与 6x6 求解
          │   └─ 右乘增量更新 Pose
          ├─ 过滤失败/跳变候选并选择最小 loss
          ├─ 转回 WGS84 + Euler
          ├─ 大于 20 m 或 20° 时用 GT 重置下一帧先验
          └─ pose_q -> 裁剪进程，驱动下一帧地图裁剪
```

## 3. 配置与实际生效值

默认命令行配置为 `configs/feicuiwan_m4t.yaml`。

| 配置 | 当前值 | 实际作用 |
|---|---:|---|
| `checkpoint` | `model@airzoo@512@Fourier@1203.ckpt` | 加载特征网络和各尺度 optimizer 参数 |
| `extractor.name` | `unet_fusion` | MobileOne 编码器 + U-Net 解码器 |
| `encoder` | `mobileone_s0` | 图像特征主干 |
| `encoder_depth` | 3 | 三层 U-Net 解码路径 |
| `decoder_channels` | `[128,64,32]` | 三个 decoder block 的输出通道 |
| `output_dim` | `[32,32,32]` | 三层 descriptor 都是 32 维 |
| `compute_uncertainty` | `true` | 每层额外输出 1 通道置信度 |
| `scales` | `[1,2,4]` | 三层特征尺度 |
| `duplicate_optimizer_per_scale` | `true` | checkpoint 中每尺度有独立 optimizer 实例 |
| `optimizer.name` | `learned_optimizer` | 使用当前 `learned_optimizer.py` |
| `optimizer.learned_damping` | `true` | LM 阻尼由 6 维可学习参数产生 |
| `padding` | `true` | 参考图 pad 到 16 的倍数 |
| `mul` | `0.001` | ECEF/局部坐标整体缩放 |
| `dis_thes` | 100 | 最终候选相对先验的平移过滤阈值 |
| `R_thes` | 100 | 最终候选相对先验的旋转过滤阈值（度） |
| `num_init_pose` | 64 | 被传入 `get_3D_samples_v3()`，但当前硬编码候选网格不按它控制数量 |

两个容易误判的配置事实：

1. `refinement.multiscale: [4,1]` 没有控制当前 `BaseRefiner.refine_pose_using_features()` 的循环；当前代码实际遍历全部三层特征。
2. `optimizer.num_iters: 3` 也没有直接控制当前迭代数；`LearnedOptimizer._run()` 根据尺度宽度硬编码为 2、3、4 次。

## 4. 初始化阶段

### 4.1 多进程模式

`main.py` 一开始执行：

```python
mp.set_start_method("spawn", force=True)
```

这不是 CUDA 算子加速，但对 CUDA 很重要：避免 Linux `fork` 复制已经初始化的 CUDA runtime/context。`run()` 又显式使用 `mp.get_context("spawn")` 创建两个子进程。

### 4.2 初始位姿的真实来源

`DualProcessTask.__init__()` 调用：

```python
self.euler_angles, self.translation, self.origin = get_init(self.gt_pose)
```

即：

- 从数据集 pose 文件第一行读取 `[lon, lat, alt, roll, pitch, yaw]`；
- 内部欧拉角顺序整理为 `[pitch, roll, yaw]`；
- 第一帧平移转为 ECEF，作为 `origin`；
- 初始位姿连续放入 `pose_q` 两次，供流水线启动。

命令行虽然解析 `--init_euler` 和 `--init_trans`，但 `__main__` 最终只执行：

```python
DualProcessTask(config, name=name)
```

没有把这两个命令行值传入构造函数。因此当前入口的真实初值来自 GT pose 文件首行，不是命令行参数。

### 4.3 相机与图像缩放

配置 query 原始分辨率是 3840×2160，`max_size=512`：

```text
query_resize_ratio = 3840 / 512 = 7.5
```

随后宽高、焦距和主点都除以 7.5，得到大约 512×288 的定位相机。`read_image_list()` 按同一比例加载 query 图像。

### 4.4 第一处显式 CUDA

```python
self.device = 'cuda'
self.origin = torch.tensor(self.origin, device=self.device)
self.query_camera = self.query_camera.to(self.device)
self.render_camera = self.render_camera.to(self.device)
```

从这里开始，定位所用相机和局部原点常驻 GPU。

## 5. 裁剪进程：从先验位姿生成 2.5D 参考地图

### 5.1 地图只加载一次

`rendering_worker()` 固定使用：

```text
DOM: DSM0.3_ortho_merge.tif
DSM: DSM0.3_DSM_merge.tif
NPY: DSM0.3.npy
```

`read_DSM_config()` 一次性读入：

- GDAL geotransform；
- 射线求交用 DSM 数组 `area`；
- 有效高程中位数 `area_minZ`；
- Rasterio DSM 数组与 affine transform；
- 三通道 DOM 数组。

这些大数据常驻裁剪子进程内存，不逐帧重读。

### 5.2 坐标与裁剪外参

每帧从 `pose_q` 取：

```text
euler = [pitch, roll, yaw]
trans = [lon, lat, alt]
```

裁剪前改成：

```text
pose_data = [lon, lat, alt, roll, pitch, yaw]
```

`transform_colmap_pose_intrinsic()` 将 WGS84 水平坐标转为 `EPSG:4547`，并构造裁剪用外参。裁剪内参不是定位配置里的 512 相机，而是该文件中固定的 1920×1080 内参：

```text
fx=1350, fy=1350, cx=957.85, cy=537.55
```

### 5.3 四角射线与 DSM 求交

`generate_ref_map()` 使用图像四角：

```text
(0,0), (width-1,0), (width-1,height-1), (0,height-1)
```

`TargetLocation.predict_points_alt()` 一次批量处理四条射线：

1. WGS84 相机位置转 `EPSG:4547`。
2. 用相机内参逆矩阵把四个像素变成相机射线。
3. 通过相机姿态把射线转到投影世界坐标。
4. 每条射线从相机到 `area_minZ` 平面采样 4000 个位置。
5. 根据 geotransform 把采样位置变为 DSM 行列。
6. 从 DSM 取对应高程。
7. 找到 `|ray_z - dsm_height|` 最小的位置，作为射线与地表近似交点。

输出的四个地面点定义当前视锥覆盖的地图四边形。

### 5.4 DOM/DSM 透视裁剪

`crop_dsm_dom_point()`：

1. 将四个地面点转成 DSM 像素行列。
2. 先对完整 DOM/DSM 做轴对齐矩形裁剪，降低后续 warp 开销。
3. 按四边形上下边/左右边长度确定输出 `out_w/out_h`。
4. `cv2.getPerspectiveTransform()` 将地图四边形映射到规则矩形。
5. 用相同单应矩阵分别 warp：
   - DOM RGB；
   - DSM 高程；
   - 每个 DSM 像素对应的投影坐标 X；
   - 每个 DSM 像素对应的投影坐标 Y。
6. 拼成逐像素 `xyz=[X_4547,Y_4547,Z_DSM]`。

因此 reference 不只有一张正射 RGB 图，还带一张与 RGB 像素严格对齐的 2.5D 点云图。

### 5.5 resize、padding 与点采样

回到 `rendering_worker()`：

- DOM 和点云 resize 到定位 render camera 尺寸；
- RGB/XYZ 用线性插值，mask 用最近邻；
- pad 到 16 的倍数，使用 `BORDER_REPLICATE`；
- 有效点条件为 XYZ 全部有限且 `Z>0`；
- 从全部有效像素中无放回随机选最多 500 点；
- 同步保存每个 3D 点对应的 reference 像素 `p2d_r=(x,y)`；
- 通过 `task_q` 传给定位进程。

这一步的随机数没有固定 seed，因此相同输入的 500 个点不保证每次完全相同。

## 6. 反投影/坐标整理与多候选初始化

虽然函数名仍是 `back_project()`，当前代码并不是从深度图重新反投影。它接收的 `points_3d_input` 已经是裁剪阶段生成的 `EPSG:4547` 三维点。

### 6.1 输入先上 GPU

```python
points_3d = torch.as_tensor(..., device='cuda', dtype=float32)
p2d_r = p2d_r.to('cuda')
```

渲染先验由 Euler/WGS84 先在 CPU 形成 ECEF 4×4 矩阵，再拷到 GPU。

### 6.2 当前候选数量为什么是 1210

`get_3D_samples_v3()` 的候选网格是硬编码的：

- pitch：仅 `[0] + base_pitch`，1 个；
- roll：仅 `[0] + base_roll`，1 个；
- yaw：`[9,7,5,3,1,-1,-3,-5,-7,-9] + base_yaw`，10 个；
- ECEF X：`-10,-8,...,8,10`，11 个；
- ECEF Y：`-10,-8,...,8,10`，11 个；
- ECEF Z：仅 0，1 个。

笛卡尔积：

```text
1 × 1 × 10 × 11 × 11 × 1 = 1210 candidates
```

所以配置中的 `num_init_pose=64` 当前并不决定真实候选数。

网格生成后，代码还为每个候选右乘一个随机 Pose：旋转扰动范围是 0°，因此实际没有额外旋转；平移扰动模长在 `[0, 0.001]` 内部缩放单位内随机取值、方向随机。第 0 个候选的随机旋转和平移都被强制清零。这个随机扰动同样没有固定 seed。

### 6.3 EPSG:4547 点转 ECEF

对最多 500 个采样点：

1. 在 GPU 再过滤有限值和 `Z>0`，同步过滤 `p2d_r`。
2. 为执行 `pyproj`，将点转到 CPU/NumPy。
3. 使用缓存的 transformer 做 `EPSG:4547 -> EPSG:4978(ECEF)`。
4. 再将 ECEF 点拷回 GPU float32。

这说明这一段“输入输出在 CUDA”，但 CRS 转换本身仍是 CPU。

### 6.4 缩放与两次中心化

`mul=0.001` 同时作用于：

- ECEF 点；
- render 位姿平移；
- query 候选位姿平移；
- origin；
- 后续随机平移扰动范围。

随后：

1. 所有点和相机平移减去首帧 ECEF `origin`，避免直接优化百万米量级坐标。
2. 再以当前局部点云包围盒中心 `dd` 做第二次中心化。
3. 同步修正 render/query 的 w2c 平移，使几何关系不变。

最终返回：

```text
Points_3D_ECEF_origin_center  [P,3]
T_render                      render w2c
initial_poses_w2c             [1210] query w2c candidates
dd                            当前点云中心偏移
p2d_r                         [P,2]
render_T_original_ecef        原始 render ECEF 平移
```

## 7. Localizer、网络结构与 GPU 特征提取

### 7.1 checkpoint 加载

`RenderLocalizer` 继承 `Localizer`：

1. `torch.cuda.is_available()` 时选择 `cuda:0`。
2. `load_checkpoint()` 根据 `conf.name=two_view_refiner` 创建整个 pipeline。
3. pipeline 包含 `unet_fusion` extractor 和每尺度一个 `learned_optimizer`。
4. checkpoint 先在 CPU 读入，再 `pipeline.to(device)`。
5. `FeatureExtractor` 自身也 `.to(device).eval()`。

### 7.2 `unet_fusion` 的具体结构

当前特征网络：

```text
Input RGB
  -> segmentation_models_pytorch.get_encoder('mobileone_s0', depth=3, ImageNet)
  -> 3 个 encoder stage 特征
  -> U-Net decoder
       block 1: 128 channels
       block 2: 64 channels
       block 3: 32 channels
       每层上采样并与对应 encoder skip 拼接
  -> 每层 3×3 smooth conv -> 32-D descriptor
  -> 每层 1×1 conv + sigmoid -> 1-D confidence
  -> 反转输出顺序，形成 scales=[1,2,4] 的特征金字塔
```

query 图和裁剪 reference 图分别独立前向同一个网络。这里是共享权重的 Siamese 特征提取，不是把两张图拼接后送进网络。

进入网络前，`BaseRefiner` 还调用 `zero_pad(query_width, image)`，把约 512×288 的 query/reference 都放到左上角并用 0 补成 512×512 方图。这个补零与裁剪进程中用于对齐 16 倍数的 `BORDER_REPLICATE` padding 是两个不同阶段。

### 7.3 特征归一化与置信度

`BaseRefiner` 将每层输出拆为：

```text
descriptor: 前 32 通道
confidence: 最后 1 通道
```

query descriptor 在通道维做 L2 normalize。reference descriptor 不在整张 feature map 上预先 normalize，而是在 cost 中对采样后的 reference 特征做 normalize。

置信度有两个用途：

1. `_filter_points_by_uncertainty()` 在最高分辨率 confidence map 上取点值，并保留 top-500；由于前面最多已采 500 点，通常不会进一步减少，除非有效点本来更多或上游策略变化。
2. cost 内分别插值 query/reference confidence，相乘作为每个观测的 `w_unc`。

## 8. 多尺度优化调度

`refine_pose_using_features()` 对三层特征按逆序运行：

```text
level 2（最粗） -> level 1 -> level 0（最细）
```

512 宽输入对应的相机宽度约为：

| level | 约等于宽度 | LM 迭代数 |
|---:|---:|---:|
| 2 | 128 | 2 |
| 1 | 256 | 3 |
| 0 | 512 | 4 |

迭代数由 `learned_optimizer.py` 中 `ref_camera[0][0]` 与 `480/3.75`、`960/3.75`、`1920/3.75` 的比较硬编码得到。

reference 采样坐标 `p2d_r` 也按 `feature_width / camera_width` 等比例缩放，X/Y 强制使用相同 scale，以保持 padding 后的成像比例。

第一个粗尺度优化完成后：

- 如果候选数大于 128；
- 将 failed 候选 loss 设为 `1e12`；
- 只保留 loss 最小的 128 个候选进入后续细尺度。

因此实际候选流是：

```text
1210 --粗层 LM--> top 128 --中层 LM--> 128 --细层 LM--> 128
```

## 9. Active Cost：`DirectAbsoluteCost2`

### 9.1 输入张量的典型形状

记：

- `B=1`；
- `N=1210`，粗层后为 128；
- `P<=500`；
- `C=32`。

典型输入：

```text
pose_data_q  [1,N,12]     9 个 R 元素 + 3 个 t 元素
f_r          [1,C,H,W]
f_q          [1,C,H,W]
cam_data_q   [1,N,6]      [w,h,fx,fy,cx,cy]
p3D          [1,P,3]
c_ref        [1,1,H,W]
c_query      [1,1,H,W]
p2d_r        [1,P,2]
visible_r    [1,P]
```

### 9.2 当前启用开关

`DirectAbsoluteCost2.__init__()` 当前为：

```text
use_cuda_p2dr       = True
use_gpu_dsm         = torch.cuda.is_available()
enable_depth_prior  = True
enable_angle_prior  = True
```

先验是否真的进入某一帧，还需要数据条件：

```text
depth active = enable_depth_prior
               and render_T_ecef is not None
               and gt_depth is not None
               and dsm_path is not None

angle active = enable_angle_prior
               and render_T_ecef is not None
               and (gt_roll is not None or gt_pitch is not None)
```

`main.py` 会从外部 txt 按帧读取 `gt_depth`、`gt_roll`、`gt_pitch`。文件存在且行数足够时，两种先验都会生效。

## 10. CUDA 到底在哪里上、怎么上的

### 10.1 普通 PyTorch CUDA 路径

以下部分直接依赖 PyTorch tensor device：

1. `main.py`：origin、Camera、采样点、2D 坐标放到 CUDA。
2. `get_3D_samples_v3()`：角度网格、ECEF 平移网格、1210 个 4×4 位姿、Pose 逆变换和中心化在 CUDA。
3. `Localizer`：checkpoint pipeline `.to(cuda:0)`。
4. `unet_fusion`：两张图的 encoder/decoder/descriptor/confidence 前向在 CUDA。
5. `BaseRefiner`：特征 normalize、top-k、各层相机和 Pose 在 CUDA。
6. `costs.py`：深度/角度残差回传后，梯度/Hessian 融合在 CUDA。
7. `optimization.py`：LM 的 batched 6×6 Cholesky/solve 在原设备执行，通常为 CUDA。

### 10.2 自定义 CUDA 扩展入口

扩展定义：

```text
DirectAbsoluteCostCuda/setup.py
  name = direct_abs_cost_cuda
  source = DirectAbsoluteCost_cuda.cu
```

`DirectAbsoluteCost_cuda.cu` 又包含：

```cpp
#include "p2dr_kernel.inc"
```

并通过 pybind 导出：

```text
residual_jacobian_p2dr_cuda
```

`costs.py` 每次 cost 计算都会尝试：

```python
import direct_abs_cost_cuda
direct_abs_cost_cuda.residual_jacobian_p2dr_cuda(...)
```

如果普通 import 失败，会把仓库 `DirectAbsoluteCostCuda/` 插入 `sys.path` 后再 import。

### 10.3 CUDA kernel 具体融合了什么

`fused_p2dr_kernel` 以一个线程处理一个 `(batch, candidate, point)`：

```text
thread id <-> (b,n,p)
```

单线程内完成：

1. 读取 reference 像素 `p2d_r` 和 `visible_r`。
2. 在 reference feature map 对 32 个通道做双线性插值。
3. 对 reference descriptor 做 L2 normalize。
4. 用当前 query candidate 把 3D 点变到 query camera。
5. 透视投影到 query feature 坐标，检查正深度和 4 像素边界。
6. 对 query 32 通道做中心及 `x±1,y±1` 双线性采样。
7. 中心差分得到 `J_feature_x/J_feature_y`。
8. 计算 32 维特征残差：

   \[
   r_p = F_q(\pi(TP_p)) - \hat F_r(u_p)
   \]

9. 计算投影 Jacobian：

   \[
   J = J_F\,J_\pi\,J_{TP}
   \]

10. 计算逐点平方 cost、Cauchy/log 型鲁棒导数。
11. 插值 query/reference confidence，得到不确定性权重。
12. 形成逐点：

   \[
   g_p = w_p J_p^T r_p,
   \qquad H_p = w_p J_p^T J_p
   \]

13. 用 `atomicAdd` 累积到每个候选的 6 维 grad 和 6×6 Hessian。

kernel 的约束：

- 所有输入必须是 CUDA tensor；
- 所有输入必须 float32；
- descriptor 通道 `C<=32`；
- 当前配置正好 `C=32`；
- grad/Hessian 累加缓冲使用 float64，返回 Python 前转回 float32。

### 10.4 CUDA 失败时的真实行为

`costs.py` 用一个宽泛的 `except Exception` 包住扩展 import 和调用：

```text
成功 -> _cuda_ok=True，使用扩展输出
失败 -> _cuda_ok=False，静默走 PyTorch fallback
```

所以“代码打开了 `use_cuda_p2dr=True`”只表示**尝试使用**自定义 kernel。某次真实运行是否成功命中扩展，要同时满足：

- 扩展已按当前 PyTorch/CUDA ABI 编译安装；
- import 成功；
- 输入形状、dtype、device 满足约束；
- kernel 调用不抛异常。

当前代码不会打印 fallback 原因，这是判断 CUDA 扩展是否真正生效时需要特别注意的点。

### 10.5 哪个 CUDA optimizer 没有用上

`DirectAbsoluteCost_cuda.cu` 还导出了：

```text
optimizer_step_cuda
optimizer_step_cuda_v2
optimizer_step_cuda_v3
```

但当前 active `learned_optimizer.py` 没有调用它们。当前 LM 线性求解调用的是：

```text
pixloc/pixlib/geometry/optimization.py::optimizer_step()
```

这仍会在 GPU 上执行，因为 `g/H` 位于 CUDA；只是它使用 PyTorch 的 `torch.linalg.cholesky_ex`、`torch.cholesky_solve` 和 `torch.linalg.solve`，不是自定义 CUDA 求解 kernel。

### 10.6 CUDA 投影与 CPU 先验之间的同步

扩展路径启用且深度/角度先验 active 时：

1. `pose_data_q` 复制到 CPU，供 `pyproj`、NumPy、SciPy 路径使用。
2. CUDA kernel 异步计算投影项。
3. CPU 同时计算深度/角度先验。
4. `torch.cuda.current_stream(...).synchronize()` 等待投影 kernel 完成。
5. 将 CPU 生成的 prior residual/Jacobian 拷回 GPU。
6. 在 GPU 合并投影、深度、角度的 grad/Hessian。

计时字段分别记录：

```text
proj_ms, proj_sync_ms,
prior_pose_cpu_ms, prior_h2d_ms,
depth_ms, depth_center_ms, depth_dsm_ms, depth_fd_ms,
angle_ms, angle_setup_ms, angle_fd_ms,
system_ms
```

## 11. PyTorch fallback 投影 cost

自定义扩展不可用时，`costs.py` 纯 PyTorch 路径执行同一类计算：

1. 在 `p2d_r` 上双线性插值 reference descriptor。
2. 对无效 reference 点置零。
3. 把点和 reference descriptor broadcast 到所有候选。
4. `transform_p3d()` 将点变到每个 query camera。
5. `project_p3d()` 得到 query 像素与可见 mask。
6. 在 query feature map 插值 descriptor 和中心差分梯度。
7. `res = fp_q - fp_r`。
8. 链式计算：

   \[
   J_{feature/pose}
   =J_{feature/pixel}
    J_{pixel/camera3D}
    J_{camera3D/pose}
   \]

9. 结合鲁棒核与 confidence：

   \[
   g_{proj}=\sum_p w_pJ_p^Tr_p,
   \qquad
   H_{proj}=\sum_p w_pJ_p^TJ_p
   \]

这条 fallback 仍然可以在 CUDA tensor 上运行；“fallback”表示不用自定义 fused kernel，不等于退回 CPU。

## 12. 深度先验：DSM cost 如何进入 LM

### 12.1 深度残差定义

输入 `gt_depth` 是当前 query 图像中心射线的外部深度，单位米。

对每个候选：

1. 从 w2c 得到候选相机中心 `C_ecef`。
2. 取 `R_c2w` 的相机 Z 轴作为中心射线方向。
3. 中心三维点：

   \[
   X_{center}=C_{ecef}+R_{c2w}[:,2]\,d_{gt}
   \]

4. `ECEF -> WGS84`。
5. WGS84 水平坐标转 `EPSG:4547`。
6. 在 DSM 上双线性插值地表高程。
7. 深度/地表一致性残差：

   \[
   r_d=z_{center}-h_{DSM}(x_{center},y_{center})
   \]

8. 进入优化前除以 `DEPTH_NORM=10`。

这里约束的不是简单的“候选相机高度 - GT 高度”，而是“按 GT 中心深度打出的中心射线落点是否落在 DSM 表面”。

### 12.2 DSM GPU 插值

`use_gpu_dsm=True` 时：

- DSM 数组第一次转为 `[1,1,H,W]` CUDA tensor 并缓存；
- WGS84 -> EPSG:4547 的 `pyproj` 仍在 CPU；
- 像素列/行转 CUDA；
- 用 `F.grid_sample(..., align_corners=True, padding_mode='border')` 插值高程；
- 插值结果再回 CPU/NumPy，供当前 residual/有限差分代码使用。

因此 DSM 查询是混合路径，不是端到端 GPU。

### 12.3 深度 Jacobian

当前：

```text
depth_translation_only = True
fd_dims = [3,4,5]
depth_fd_eps_trans = 0.2
```

只对 3 个平移自由度做前向有限差分，旋转三列强制为 0：

\[
J_d[:,k]\approx
\frac{r_d(\xi+\epsilon e_k)-r_d(\xi)}{\epsilon}
\]

残差和 Jacobian 都除以 10，再转为 tensor。

### 12.4 深度鲁棒核与门控

深度使用独立 `truncate=2.0` 的 log/Cauchy 型鲁棒核，避免直接复用投影 `truncate=0.1` 导致深度梯度几乎消失。

深度残差门控：

- 小于 4 m：gate 约为 1；
- 4–20 m：线性衰减；
- 下限 `depth_gate_min=0.35`。

先计算未缩放深度梯度：

\[
g_d=J_d^T(w_dr_d),
\qquad H_d=J_d^Tw_dJ_d
\]

再按投影与深度梯度范数自适应缩放：

\[
s_d=
\operatorname{clamp}
\left(
0.5\cdot\frac{\|g_p\|}{\|g_d\|+\epsilon}\cdot0.3,
0.05,20
\right)
\cdot gate
\]

如果深度梯度和投影梯度方向冲突，还乘一个由余弦相似度得到的 `align_factor∈[0.2,1]`。

最后：

\[
g\leftarrow g_p+s_dg_d,
\qquad
H\leftarrow H_p+s_dH_d
\]

注意当前 `depth_selection_weight=0.0`：

- 深度项会进入 LM 的梯度/Hessian，改变每个候选的优化轨迹；
- 但最终候选 loss 排名不直接加入深度 cost。

“参与优化”和“参与最终 winner 打分”是两个不同开关。

## 13. 角度先验：roll/pitch 如何进入 LM

### 13.1 候选姿态转局部 ENU

对每个候选：

1. 从 w2c 计算相机中心 ECEF。
2. ECEF -> WGS84 得到 lon/lat。
3. 根据 lon/lat 构造 East/North/Up 基底。
4. `R_c2w` 的 Y/Z 列取反，以匹配项目相机轴约定。
5. 计算：

   \[
   R_{pose}^{enu}=R_{enu}^{ecef\,T}R_{c2w}
   \]

6. 提取：

   \[
   roll=\arcsin(R_{20})
   \]

   \[
   pitch=-\operatorname{atan2}(-R_{21},R_{22})
   \]

### 13.2 角度残差与 Jacobian

与 txt 中 `gt_roll/gt_pitch` 做差，先在度域 wrap 到 `[-180°,180°]`，再转弧度：

\[
r_a=[roll-roll_{gt},\ pitch-pitch_{gt}]
\]

角度 Jacobian 使用右乘扰动一致的有限差分：

```text
eps = 1e-4 rad
只扰动 3 个旋转自由度
平移 Jacobian 为 0
```

因此 `J_angle` 形状为 `[N,2,6]`，后 3 列全 0。

### 13.3 角度自适应融合

\[
g_a=J_a^T(w_ar_a),
\qquad H_a=J_a^Tw_aJ_a
\]

缩放：

\[
s_a=
\operatorname{clamp}
\left(
0.5\cdot\frac{\|g_p\|}{\|g_a\|+\epsilon}\cdot0.3,
0.05,20
\right)
\cdot gate_a
\]

角度残差范数：

- 8° 内 gate 接近 1；
- 8–25° 逐渐衰减；
- 最低保留 `angle_gate_min=0.2`。

融合：

\[
g\leftarrow g+s_ag_a,
\qquad H\leftarrow H+s_aH_a
\]

当前 `angle_selection_weight=1.0`，所以角度不仅影响 LM 更新，也直接参与最终候选 loss 排名。

## 14. Cost、鲁棒权重与候选打分

投影逐点原始 cost：

\[
c_{p}=\|r_p\|_2^2
\]

默认鲁棒核 `alpha=0, truncate=0.1`：

\[
\rho(c)=2t^2\log\left(1+\frac{c}{2t^2}\right)
\]

一阶权重：

\[
\rho'(c)=\frac{2}{c/t^2+2}
\]

为了避免“有效点少的候选因为求和项少而显得 loss 更小”，候选投影 cost 乘：

```text
valid_norm = total_point_count / valid_count
```

最终 cost tensor 由以下项拼接：

```text
robust projection costs per point
+ depth selection term × depth_selection_weight(0.0)
+ angle selection term × angle_selection_weight(1.0)
```

最后 `LearnedOptimizer` 对 cost tensor 的最后一维求和，得到每个候选一个 `total_cost_loss`。

## 15. LM 优化的完整实现

### 15.1 每次迭代

`LearnedOptimizer._run()`：

```text
for iteration:
  (-grad, H, ..., cost) = DirectAbsoluteCost2(...)
  failed |= valid_points < 10
  delta = optimizer_step(-grad, H, lambda, mask=~failed)
  clamp rotation delta <= 2°
  clamp translation delta <= 2.0 internal units
  T_delta = Pose.from_aa(dw, dt)
  T = T @ T_delta
```

这里 `Pose.to_flat()` 不是注释中猜测的 7 维四元数，而是明确的 12 维：

```text
[R00,R01,...,R22,tx,ty,tz]
```

### 15.2 可学习阻尼

`DampingNet` 保存 6 个可学习参数，对 6 个自由度分别产生阻尼：

\[
\lambda=10^{min+\sigma(c)(max-min)}
\]

其中默认 log 范围 `[-6,5]`。checkpoint 会加载训练后的 `const`。配置中的 `optimizer.lambda_=0.01` 不是当前迭代实际使用的阻尼值；实际传入求解器的是 `self.dampingnet()`。

### 15.3 `optimizer_step()` 解什么

cost 返回的是 `-grad`，所以求解器接收：

\[
B=-g,\qquad A=H
\]

目标是：

\[
(H+\lambda D)\Delta=-g
\]

当前实现：

1. `H = 0.5*(H+H^T)` 强制对称。
2. 阻尼不是简单 `lambda*I`，而是：

   \[
   D=diag(H)
   \]

   并将对角增量 clamp 到至少 `1e-6`。
3. failed 候选用单位阵替换 H，B 置 0，因此 `delta=0`。
4. 在原设备（通常 GPU）调用 `torch.linalg.cholesky_ex()`。
5. 非正定时从 `1e-6` 开始逐次给对角加 jitter，每次 ×10，最多 8 次。
6. Cholesky 成功后用 `torch.cholesky_solve()`。
7. 仍失败则用 `torch.linalg.solve()`。
8. 最终仍失败时返回零步长，避免整帧崩溃。

### 15.4 位姿更新约定

更新顺序为：

```python
dw, dt = delta.split([3,3])
T_delta = Pose.from_aa(dw, dt)
T = T @ T_delta
```

即右乘局部增量。角度先验的有限差分也显式按 `R_w2c @ dR` 构造，以匹配这个更新约定。

### 15.5 最后一次 post-update cost

每层只在最后一次 pose 更新之后额外调用：

```python
residual_jacobian_batch_quat(..., cost_only=True)
```

这样用于候选排序的是更新后的姿态 cost，而不是更新前最后一次线性化的 cost。

failed 候选最终 loss 被强制设为 `1e12`。

## 16. 最终候选选择与坐标恢复

三层 LM 完成后，`BaseRefiner`：

1. 将每个优化后的局部 w2c Pose 恢复为 ECEF c2w：
   - 撤销 `dd`；
   - 除以 `mul`；
   - 恢复相机 Y/Z 轴；
   - 加回 `origin`。
2. 计算每个候选相对 render 先验的旋转和平移变化。
3. 有效候选条件：

   ```text
   not failed
   and translation change <= dis_thes(100)
   and rotation change <= R_thes(100°)
   ```

4. 在有效候选中选择 `overall_loss` 最小者。
5. `pixloc_to_osg()` 转为：

   ```text
   euler_angles_refined = [pitch, roll, yaw]
   translation_refined = [lon, lat, alt]
   ```

## 17. 帧间反馈、GT 重置与输出

每帧定位后，`main.py` 用 GT 计算：

- ECEF 平移误差；
- 两个旋转矩阵之间的角度误差。

如果：

```text
translation error > 20 m
or rotation error > 20°
```

下一帧不使用预测位姿，而是把当前帧 GT 位姿送回 `pose_q`，并清空历史观测。否则把预测位姿送回。

这意味着当前运行逻辑包含三个 GT/外部监督入口：

1. 初始位姿取 GT pose 文件首行；
2. 深度和角度 txt 作为 LM 先验；
3. 误差超过阈值时用 GT 重置轨迹。

因此当前结果不能直接解释成“不依赖 GT 的纯在线定位”。

输出：

- 估计轨迹 txt；
- `gt_reset_report.txt`；
- 每帧裁剪参考图（`save_crop_frames=True`）；
- 每帧 crop/localization/back-project/feature/optimizer/postprocess 及各 LM 子阶段计时。

## 18. 每帧关键张量生命周期

| 数据 | 产生位置 | 典型形状 | 主要设备 |
|---|---|---:|---|
| DOM crop | `proj2map.py` | H×W×3 | CPU NumPy |
| point cloud crop | `proj2map.py` | H×W×3 | CPU NumPy，EPSG:4547 |
| sampled XYZ | `rendering_worker` | ≤500×3 | CPU NumPy |
| sampled p2d_r | `rendering_worker` | 1×1×P×2 | CPU Torch |
| ECEF centered points | `get_3D_samples_v3` | P×3 | CUDA float32 |
| initial query poses | `get_3D_samples_v3` | 1210×Pose | CUDA float32 |
| descriptor pyramid | `unet_fusion` | 3×(32,Hs,Ws) | CUDA |
| confidence pyramid | `unet_fusion` | 3×(1,Hs,Ws) | CUDA |
| grad | `costs.py/CUDA extension` | 1×N×6 | CUDA |
| Hessian | `costs.py/CUDA extension` | 1×N×6×6 | CUDA |
| LM delta | `optimizer_step` | N×6 | CUDA |
| final ECEF c2w | `build_c2w_batch` | N×4×4 | CUDA float64，随后 CPU |
| WGS84 output | `pixloc_to_osg` | lon/lat/alt + Euler | CPU NumPy |

## 19. 当前实现中必须明确的技术事实

1. **active cost 是 `pixloc/pixlib/geometry/costs.py`，不是根目录 `costs.py`。**
2. **投影 fused CUDA 默认尝试启用，但异常会静默 fallback。**只看开关无法证明某次运行真的命中扩展。
3. **自定义 CUDA 只替代投影/特征 cost 的主要组装。**深度/角度先验仍含 CPU，LM 线性求解使用 PyTorch CUDA。
4. **深度和角度当前都默认开启。**旧文档或旧版本中“默认关闭”的结论不适用于这个快照。
5. **深度进入 LM，但 `depth_selection_weight=0`，不直接进入 winner 排名。**
6. **角度既进入 LM，也以 `angle_selection_weight=1` 进入 winner 排名。**
7. **真实初始候选是 1210，不是配置写的 64。**
8. **粗层之后裁剪到 128 个候选。**
9. **实际 LM 次数是粗/中/细 2/3/4，不是统一的配置 3。**
10. **CLI 的 `--init_euler/--init_trans` 当前没有进入 `DualProcessTask`。**
11. **当前流程使用 GT 初值、GT 深度/角度文件和 GT reset。**评估时必须说明这些条件。
12. **`mul=0.001` 后 LM 内部平移是缩放单位。**解释步长、阈值或日志时要区分内部尺度和恢复后的物理尺度。

## 20. 关键文件索引

| 文件 | 作用 |
|---|---|
| `main.py` | 双进程调度、地图裁剪任务、定位循环、反馈、GT reset、结果与计时 |
| `configs/feicuiwan_m4t.yaml` | active 模型、相机、尺度与优化配置 |
| `pixloc/crop/utils.py` | DOM/DSM 一次性加载 |
| `pixloc/crop/transform_colmap.py` | WGS84 -> EPSG:4547、裁剪相机外参/内参 |
| `pixloc/crop/ray_casting.py` | 图像四角射线与 DSM 求交 |
| `pixloc/crop/proj2map.py` | DOM/DSM 四边形裁剪、透视 warp、逐像素 XYZ |
| `pixloc/utils/get_depth.py` | 候选位姿网格、EPSG:4547 -> ECEF、缩放与中心化 |
| `pixloc/localization/localizer.py` | checkpoint/device 初始化、RenderLocalizer |
| `pixloc/localization/feature_extractor.py` | 图像转 CUDA tensor、网络前向与尺度记录 |
| `pixloc/pixlib/models/unet_fusion.py` | MobileOne + U-Net descriptor/confidence 网络 |
| `pixloc/localization/base_refiner.py` | 双图特征提取、多尺度调度、top-128、候选筛选与坐标恢复 |
| `pixloc/pixlib/models/base_optimizer.py` | active cost 类的导入与初始化 |
| `pixloc/pixlib/models/learned_optimizer.py` | 每尺度 LM 循环、可学习阻尼、步长限制与 post cost |
| `pixloc/pixlib/geometry/costs.py` | CUDA/fallback 投影 cost、DSM 深度先验、角度先验、grad/Hessian 融合 |
| `pixloc/pixlib/geometry/optimization.py` | 阻尼、Cholesky+jitter、线性求解 |
| `pixloc/pixlib/geometry/wrappers.py` | Pose 12 维表示、逆、复合、右乘更新 |
| `DirectAbsoluteCostCuda/setup.py` | CUDA 扩展构建入口 |
| `DirectAbsoluteCostCuda/DirectAbsoluteCost_cuda.cu` | pybind 导出及其他实验 CUDA 接口 |
| `DirectAbsoluteCostCuda/p2dr_kernel.inc` | 当前 cost 调用的 fused projection CUDA kernel |

## 21. 最简数学总览

每个候选位姿 \(T\) 的目标可以概括为：

\[
E(T)=
\sum_p \rho\left(
\|F_q(\pi(TP_p))-F_r(u_p)\|^2
\right)
+E_{depth}(T)
+E_{angle}(T)
\]

在当前位姿线性化：

\[
g=g_{proj}+s_dg_d+s_ag_a
\]

\[
H=H_{proj}+s_dH_d+s_aH_a
\]

LM 求解：

\[
(H+\lambda\,diag(H))\Delta=-g
\]

限制增量后右乘更新：

\[
T\leftarrow T\,\exp(\Delta)
\]

通过三层 coarse-to-fine 优化、粗层 top-128 筛选和最终先验跳变过滤，得到本帧输出位姿，再反馈给下一帧的地图裁剪。
