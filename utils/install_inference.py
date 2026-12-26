"""Select and test PyTorch and ONNX Runtime in the Windows Conda environment."""
import argparse
import ctypes
import os
from importlib import metadata
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
# Matched Windows x64 / CPython 3.11 wheels from the PyTorch release index.
# Exact local version tags also allow switching between builds of the same version.
BUILDS = {
    "cu128": ("2.11.0", "0.26.0"),
    "cu126": ("2.11.0", "0.26.0"),
    "cu118": ("2.7.1", "0.22.1"),
    "cpu": ("2.11.0", "0.26.0"),
}
ORT_CPU = "onnxruntime>=1.20,<2"
ONNX_PACKAGES = ("onnx>=1.16,<2", "onnxslim>=0.1.82")


def runtime_for(build):
    # PyPI GPU wheels changed to CUDA 13 in ORT 1.27. CUDA 11.8 wheels
    # require cuDNN 8, incompatible with the cuDNN 9 in our torch build.
    if build.startswith("cu13"):
        return "onnxruntime-gpu>=1.27,<2"
    if build.startswith("cu12"):
        if build in ("cu128", "cu129"):
            return "onnxruntime-gpu>=1.21,<1.27"
        return "onnxruntime-gpu==1.20.1"
    return ORT_CPU


def gpu_info():
    """Query CUDA device 0, the same visible device used by the inference worker."""
    # Load only the NVIDIA driver installed in System32, independently of torch.
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)

    def check(code):
        if code:
            raise OSError(f"CUDA 驱动返回错误码 {code}")

    def read_int(function, *args):
        value = ctypes.c_int()
        check(function(ctypes.byref(value), *args))
        return value.value

    check(driver.cuInit(0))
    device = read_int(driver.cuDeviceGet, 0)
    name = ctypes.create_string_buffer(256)
    check(driver.cuDeviceGetName(name, len(name), device))
    version = read_int(driver.cuDriverGetVersion)
    # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
    major = read_int(driver.cuDeviceGetAttribute, 75, device)
    minor = read_int(driver.cuDeviceGetAttribute, 76, device)
    driver_version = (version // 1000, version % 1000 // 10)
    return name.value.decode(errors="replace"), (major, minor), driver_version


def select_build(capability, driver):
    # Newer drivers can run older CUDA builds. Maxwell/Pascal need legacy wheels,
    # while Blackwell requires cu128 or newer. Avoid guessing for unknown families.
    major, _ = capability
    if major in (10, 12):
        return "cu128" if driver >= (12, 8) else "cpu"
    if major not in (5, 6, 7, 8, 9):
        return "cpu"
    if driver >= (12, 8) and capability >= (7, 5):
        return "cu128"
    if driver >= (12, 6):
        return "cu126"
    if driver >= (11, 8):
        return "cu118"
    return "cpu"


def recommend():
    try:
        name, capability, driver = gpu_info()
    except (AttributeError, OSError) as error:
        print(f"未检测到可用的 NVIDIA 设备或驱动（{error}），使用 CPU。")
        return "cpu"
    print(f"显卡：{name}，计算能力 {capability[0]}.{capability[1]}，"
          f"驱动支持 CUDA {driver[0]}.{driver[1]}")
    build = select_build(capability, driver)
    if build == "cpu":
        print("没有匹配的 CUDA 安装包，使用 CPU。")
    return build


def installed_build():
    # Keep all torch imports in child processes so pip can replace DLLs on Windows.
    probe = subprocess.run(
        [sys.executable, "-c",
         "import torch, torchvision; v = torch.version.cuda; "
         "print('cu' + v.replace('.', '') if v else 'cpu')"],
        capture_output=True, text=True, errors="replace", timeout=90,
    )
    return probe.stdout.strip() if probe.returncode == 0 else ""


def install(build):
    pip = [sys.executable, "-m", "pip", "install"]
    requirements = [*pip, "-r", str(ROOT / "requirements.txt")]
    current = installed_build()
    device = "cpu" if build == "cpu" else "cuda"
    if current.startswith("cu") and device == "cuda" and current != build:
        print(f"检测到已有 {current}，先测试能否直接复用。", flush=True)
        subprocess.run(requirements, check=True)
        if test_backend(device):
            return True
    if current != build:
        torch, vision = BUILDS[build]
        print(f"安装 PyTorch {torch} 和 torchvision {vision} ({build})", flush=True)
        subprocess.run([
            *pip, f"torch=={torch}+{build}", f"torchvision=={vision}+{build}",
            "--index-url", f"https://download.pytorch.org/whl/{build}",
        ], check=True)
    else:
        print(f"复用现有 PyTorch ({build})。", flush=True)
    subprocess.run(requirements, check=True)
    return test_backend(device)


def test_backend(device):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--verify", device],
        cwd=ROOT, timeout=180,
    )
    return result.returncode == 0


def verify(device):
    import clip  # noqa: F401
    import torch
    import torchvision
    from ultralytics import YOLO

    print(f"PyTorch {torch.__version__} / torchvision {torchvision.__version__}")
    if device == "cuda":
        if not torch.cuda.is_available():
            sys.exit("PyTorch 无法使用 CUDA。")
        print("GPU:", torch.cuda.get_device_name(0))
    elif torch.version.cuda is not None:
        sys.exit("当前 PyTorch 仍是 CUDA 版，CPU 版切换失败。")

    # Exercise both native torchvision ops and a local, untrained YOLO model.
    with torch.inference_mode():
        boxes = torch.tensor([[0., 0., 1., 1.]], device=device)
        torchvision.ops.nms(boxes, torch.ones(1, device=device), 0.5)
        model = YOLO("yolo11n.yaml", verbose=False).model.eval().to(device)
        model(torch.zeros(1, 3, 64, 64, device=device))
        if device == "cuda":
            torch.cuda.synchronize()
    print(f"PyTorch {device.upper()} 推理测试通过。")


def verify_onnx(device):
    import numpy as np
    if device == "cuda":
        import torch  # Load torch's DLLs first, just as the detection workers do.
        if __package__:
            from .onnx_env import prepare_onnx_env
        else:
            from onnx_env import prepare_onnx_env
        prepare_onnx_env("check.onnx")
    import onnxruntime as ort
    import onnxslim  # noqa: F401
    from onnx import TensorProto, helper

    # A real convolution exercises cuDNN. Listing providers alone can report
    # CUDA even when initialization fails and ORT silently retries on CPU.
    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])], "check",
        [tensor("x", [1, 1, 4, 4]), tensor("w", [1, 1, 3, 3])],
        [tensor("y", [1, 1, 2, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    options = ort.SessionOptions()
    if device == "cuda":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(model.SerializeToString(), options, providers=[provider])
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        sys.exit(f"ONNX Runtime 未启用 {provider}")
    inputs = {i.name: np.ones(i.shape, np.float32) for i in session.get_inputs()}
    np.testing.assert_allclose(session.run(None, inputs)[0], 9.0)
    print(f"ONNX Runtime {ort.__version__} {provider} 卷积测试通过。")


def install_runtime(requirement):
    # Both distributions own the same files. If both are registered, remove
    # both before reinstalling, otherwise pip skips the damaged remaining one.
    gpu = requirement.startswith("onnxruntime-gpu")
    other = "onnxruntime" if gpu else "onnxruntime-gpu"
    pip = [sys.executable, "-m", "pip"]
    installed = {p.name.lower() for p in metadata.distributions() if p.name}
    if other in installed:
        remove = sorted(installed & {"onnxruntime", "onnxruntime-gpu"})
        subprocess.run([*pip, "uninstall", "-y", *remove], check=True)
    subprocess.run([*pip, "install", *ONNX_PACKAGES, requirement], check=True)
    return test_backend("onnx-cuda" if gpu else "onnx-cpu")


def configure_onnx(build):
    runtime = runtime_for(build)
    if build != "cpu" and runtime == ORT_CPU:
        print(f"{build} 无匹配的 GPU 运行时，ONNX 使用 CPU，保留 PyTorch CUDA。")
    for target in ([runtime, ORT_CPU] if runtime != ORT_CPU else [ORT_CPU]):
        print(f"安装并验证 {target}", flush=True)
        try:
            if install_runtime(target):
                return
        except (OSError, subprocess.SubprocessError) as error:
            print(f"{target} 安装或验证出错：{error}", flush=True)
        if target != ORT_CPU:
            print("ONNX GPU 测试未通过，仅将 ONNX 切换到 CPU。", flush=True)
    sys.exit("ONNX Runtime 未通过验证，请检查上方错误后重新安装推理环境。")


def configure(build):
    for target in ([build, "cpu"] if build != "cpu" else ["cpu"]):
        try:
            if install(target):
                return
        except (OSError, subprocess.SubprocessError) as error:
            print(f"{target} 安装或验证出错：{error}", flush=True)
        if target != "cpu":
            print("CUDA 安装或推理测试未通过，自动切换到 CPU。", flush=True)
    sys.exit("CPU 环境未通过验证，请检查上方错误后重新安装推理环境。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    mode.add_argument("--check", action="store_true", help="仅显示推荐版本")
    mode.add_argument("--verify", choices=["cpu", "cuda", "onnx-cpu", "onnx-cuda"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        if args.verify.startswith("onnx-"):
            return verify_onnx(args.verify[5:])
        return verify(args.verify)
    build = "cpu" if args.cpu else recommend()
    print(f"安装方案：{build}，PyTorch {BUILDS[build][0]}，torchvision {BUILDS[build][1]}", flush=True)
    print(f"推荐 ONNX 运行时：{runtime_for(build)}", flush=True)
    if not args.check:
        configure(build)
        # configure() may have reused another CUDA version or recovered to CPU.
        configure_onnx(installed_build())
        launcher = "启动.exe" if os.getenv("YOLO_TRAINER_PORTABLE") == "1" else "启动.bat"
        print(f"推理环境验证通过。请运行 {launcher}。")


if __name__ == "__main__":
    main()
