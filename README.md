# YOLO Trainer

简介在哔哩哔哩！点击链接看使用教程！
【不会视觉检测？嫌Yolo训练太麻烦？我为你们带来了一站式训练工具！小白瞬间上手！】 https://www.bilibili.com/video/BV1N9Nt6zE7o/?share\_source=copy\_web\&vd\_source=6f709a4591475a827d8f0e8b3cbfc39f

and YouTube
https://youtu.be/f5tu9Om_j8g?si=isIzqQwKu2uVoIUV
> 一站式 YOLO 目标检测工具：视频抽帧 → 图片标注 → 模型训练 → 目标检测

## 功能
### AI 辅助标注

在“图片标注”中导入文件夹，添加或选中目标类别，再从右侧“智能辅助标注”选择模式。默认保留手动画框。

| 模式 | 操作 |
| --- | --- |
| SAM 2.1 Tiny · 点选 / 框选 | 左键点目标或拖框圈定范围。继续左击补充区域，右击排除背景。重新拖框会替换本次提示。蓝色半透明区域用于预览。 |
| YOLOE-26n · 文本识别 | 输入单个提示词，例如选“人物”类时输入 `person`，点“识别本图”。留空时使用当前类别名。 |
| YOLOE-26n · 示例框 | 拖一个紧贴目标的框作为示例。翻页后点“识别本图”可复用示例。切换类别或模式会重置示例。 |

- 蓝色虚线表示候选框。YOLOE 模式下右键移除单个误检，可调阈值后重新识别。勾选“翻页自动识别未标注图片”可逐张预览，已有标注的图片会跳过自动推理。
- Enter 接受当前候选，Esc 放弃当前候选或中止推理。切图前先确认，未确认的结果不会保存。已有同类框与候选框 IoU 达到 0.85 时保留原框。
- Ctrl+Z / Ctrl+Y 整组撤销、重做。Ctrl+S 将已确认的矩形框写入图片目录的 `annotations.json`。导出为 YOLO 检测框，分割蒙版只用于预览。
- 辅助标注仅内置 SAM 2.1 Tiny（`weights/sam2.1_t.pt`），可离线点选或框选。辅助标注优先使用 CUDA，不可用时使用 CPU。切回手动模式或离开标注页可释放模型。
- YOLOE 为可选功能，首次使用可能联网下载。离线使用时，请从 [Ultralytics 官方发布页](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 下载 `yoloe-26n-seg.pt` 并放入 `weights/` 目录。文本识别还需在该目录放入 `mobileclip2_b.ts`。

### 视频抽帧

* 支持 MP4/AVI/MOV/MKV 等格式
* 4种抽帧模式：按帧率、按间隔、场景变化检测、运动检测
* 实时预览，拖拽支持

### 图片标注

* 鼠标拖拽绘制矩形标注框
* 多类别管理
* 一键导出 YOLO 格式数据集（自动划分 train/val）

### 模型训练

* 支持 YOLOv8 / YOLO11 / YOLO26全系列（n/s/m/l/x）
* GPU/CPU 自动检测，支持 CUDA 加速
* 可调参数：Epochs、Batch Size、Image Size、Device

### 目标检测

* 支持图片、视频、摄像头实时检测
* 可调置信度和 IoU 阈值
* 导出 CSV 检测结果
* 保存标注后的图片/视频

### 其他

* 中英文双语界面
* 深色主题，现代 UI 设计
* Windows 分步安装，可切换 CPU 和 CUDA 推理

## 快速开始

### Windows 便携版

将整个 `YOLO-Trainer-GUI` 文件夹解压到可写目录，保留两个 EXE 和旁边的 `app` 文件夹。无需单独安装 Python 或 Conda。

* **启动.exe** 打开软件。基础版可以抽帧、手动标注和导出数据集。
* **安装推理环境.exe** 在首次使用智能标注、训练或检测前运行。请先关闭主程序并联网。选择 CPU 或 NVIDIA GPU，再选择国内镜像或官方源，点击「开始安装」。安装器会把依赖装到 `app/runtime`，验证 PyTorch 和 ONNX 推理。成功后可直接启动主程序。

国内模式可分别设置 PyPI 通用依赖源（包括清华大学、阿里云）和 PyTorch 核心库源（上海交通大学、南京大学、教育网）。「自动选择」会依次尝试国内镜像；指定某个站点时只使用该站点。更换到官方源或从 GPU 转用 CPU 前会询问。各站点的版本和可用性可能随时间变化。CUDA 11.8 使用 PyTorch GPU 和 ONNX CPU。

可展开日志查看错误，或勾选「重新安装核心库」重装 PyTorch、torchvision 和 ONNX Runtime。命令行参数 `--cpu` 可预选 CPU。便携版模型目录是 `app/tools` 和 `app/weights`。

从源码构建便携版时，先完成下方的 01 步骤，再在项目根目录运行 `conda run -n yolo-trainer python packaging/build_windows.py`。需要 Windows x64 和 .NET Framework 的 C# 编译器。构建会测试两个入口并生成 `dist/YOLO-Trainer-GUI.zip`。再次构建前先移走旧目录和压缩包，以保留已安装的环境和个人数据。

### Windows 源码版

先安装 64 位 Miniconda、Anaconda 或 Miniforge。下载并解压源码，或用 Git 克隆仓库。首次使用按顺序双击以下文件。

1. **`01_一键安装Conda环境.bat`** 创建或复用 `yolo-trainer` 环境（Python 3.11），安装界面和图像处理依赖。已有的 PyTorch 会保留。
2. **`02_安装推理环境.bat`** 自动识别 NVIDIA 显卡和驱动，安装 PyTorch、torchvision、Ultralytics、CLIP、ONNX、onnxslim 和匹配的 ONNX Runtime。脚本使用随机初始化的小型 YOLO 模型和 ONNX 卷积分别测试两个推理后端，无需下载权重。
3. **`启动.bat`** 打开程序。以后直接运行这个脚本。

如果脚本找不到自定义路径下的 Conda，请在 Anaconda Prompt 中进入项目目录运行 01。普通依赖使用当前 pip 配置的下载源，PyTorch 及 torchvision 使用官方对应版本的下载源。

### 手动运行

已完成上述安装后，也可以在 Anaconda Prompt 中运行以下命令。

```bat
conda activate yolo-trainer
python main.py
```

## 使用流程

```
视频抽帧 → 图片标注 → 导出数据集 → 模型训练 → 目标检测
```

1. **视频抽帧**：导入视频，选择抽帧模式，导出图片
2. **图片标注**：导入图片文件夹，添加类别，绘制标注框
3. **导出数据集**：一键导出 YOLO 格式，自动划分训练集/验证集
4. **模型训练**：选择数据集和模型，开始训练
5. **目标检测**：加载训练好的 `.pt` 模型或从训练页导出的 `.onnx` 模型，检测图片、视频或摄像头画面

## 训练数据集自动识别

在训练页选择数据集根目录。后台扫描完成后，日志会列出可用的训练和验证图片数、类别数以及未配对文件的示例。

| 数据组织方式 | 示例 |
| --- | --- |
| YOLO 图片和标注分别存放 | `images/train2017/a.jpg` 与 `labels/train2017/a.txt` |
| 按训练、验证集分别存放 | `train/images/a.jpg` 与 `train/labels/a.txt`，验证目录可用 `val`、`valid` 或 `validation` |
| 嵌套或平铺 | `images/cam1/a.jpg` 与 `labels/cam1/a.txt`，或同目录的 `a.jpg` 与 `a.txt` |
| YAML 或图片清单 | YAML 中的 `path`、`train`、`val`、`names`、`nc`，或根目录的 `train.txt` 和 `val.txt` |
| COCO 检测框 | `annotations/instances_train2017.json` 或各分组的 `_annotations.coco.json`，需要 `images`、`categories`、`annotations` 和像素坐标 `bbox` |

YOLO 扫描全部选中标注，跳过无对应文件的图片和标注。纯背景图片请保留空 TXT。类别名称优先使用 YAML，也可提供 `classes.txt` 或本程序的 `annotations.json`。没有类别表时按最大编号加一配置类别数，缺省名称为 `class_0` 等。COCO 按类别 ID 升序映射为连续编号，跳过 `iscrowd` 标注。

训练时在数据集的 `.cache/yolo-trainer/` 下生成配置、清单及必要的转换文件，保留原始 YAML。没有独立验证集时会复用训练图片，此时验证指标无法衡量模型对新图片的表现。

## 支持的模型

`tools/` 目录已包含 `yolov8n.pt`、`yolo11n.pt` 和 `yolo26n.pt` 三个预训练权重，可直接在训练页选择。使用其他型号时，请将对应的 `.pt` 文件放入该目录并重新启动程序。

|模型|参数量|推荐场景|
|-|-|-|
|yolov8n / yolo11n /yolo26n|\~3M|快速训练、边缘部署|
|yolov8s / yolo11s /yolo26s|\~11M|平衡速度与精度|
|yolov8m / yolo11m /yolo26m|\~25M|中等规模数据集|
|yolov8l / yolo11l /yolo26l|\~43M|高精度需求|
|yolov8x / yolo11x /yolo26x|\~68M|最高精度|

## 切换推理环境

运行 02 前请关闭程序和训练进程。推理和训练共用同一个 Conda 环境，切换时会替换 PyTorch、torchvision 和 ONNX Runtime。安装脚本不会改动系统驱动。

脚本读取程序默认使用的第一张可见 NVIDIA 显卡（`cuda:0`）的计算能力和驱动支持的 CUDA 版本，从 `cu128`、`cu126`、`cu118` 中选择安装包，优先复用通过测试的现有 CUDA 环境。没有匹配版本、CUDA 安装失败或推理测试失败时，脚本自动切换到 CPU 并重新测试。两种方式都失败时会报错退出。

02 按实际通过验证的 PyTorch 版本和 [ONNX Runtime 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 选择运行时，同一环境只保留 CPU 版或 GPU 版。CUDA 12.8 使用 1.21 至 1.26 系列 GPU 包，CUDA 12.6 使用 1.20.1，复用 CUDA 13 时使用 1.27 以上的 GPU 包。脚本所用 CUDA 11.8 版 PyTorch 的 cuDNN 与对应 ONNX GPU 包不兼容，因此 ONNX 使用 CPU。ONNX GPU 安装或卷积测试失败时，仅 ONNX 回退到 CPU，保留已验证的 PyTorch GPU 加速。

可在项目目录的 PowerShell 中运行以下命令。

```powershell
# 仅查看推荐版本，不修改环境
.\02_安装推理环境.bat --check
# PyTorch 和 ONNX Runtime 均切换到 CPU
.\02_安装推理环境.bat --cpu
```

## 项目结构

```
yolo-trainer/
├── main.py              # 程序入口
├── 01_一键安装Conda环境.bat
├── 02_安装推理环境.bat
├── requirements-base.txt # 基础依赖
├── requirements.txt     # Python 依赖
├── 启动.bat             # Windows 启动脚本
├── ui/                  # 界面模块
│   ├── main\_window.py   # 主窗口
│   ├── extract\_page.py  # 视频抽帧页面
│   ├── annotate\_page.py # 图片标注页面
│   ├── detect\_page.py   # 目标检测页面
│   ├── train\_page.py    # 模型训练页面
│   └── components.py    # 通用组件
├── utils/               # 工具模块
│   ├── annotations.py   # 标注管理
│   ├── dataset\_parser.py # 数据集解析
│   └── i18n.py          # 国际化
├── weights/             # 仅内置 SAM 2.1 Tiny
└── tools/               # 训练权重，内置 YOLOv8n、YOLO11n 和 YOLO26n
```

## 依赖

* PyQt6 >= 6.6.0
* ultralytics >= 8.4.257, < 9
* openai-clip >= 1.0.1
* Pillow >= 10.0.0
* tqdm >= 4.65.0
* opencv-python >= 4.8.0

## 许可证

[MIT License](LICENSE)

## 致谢

* [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLO 模型实现
* [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) - GUI 框架

