"""Installer worker. Run in a fresh process so Windows can replace native DLLs."""
import argparse
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from utils import install_inference as ai

PYPI = {
    "清华大学": "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
    "阿里云": "https://mirrors.aliyun.com/pypi/simple",
    "中国科学技术大学": "https://mirrors.ustc.edu.cn/pypi/simple",
    "华为云": "https://repo.huaweicloud.com/repository/pypi/simple",
    "腾讯云": "https://mirrors.cloud.tencent.com/pypi/simple",
    "南京大学": "https://mirrors.nju.edu.cn/pypi/web/simple",
    "北京外国语大学": "https://mirrors.bfsu.edu.cn/pypi/web/simple",
    "上海交通大学": "https://mirror.sjtu.edu.cn/pypi/web/simple",
    "浙江大学": "https://mirrors.zju.edu.cn/pypi/web/simple",
    "北京大学": "https://mirrors.pku.edu.cn/pypi/web/simple",
    "教育网 MirrorZ": "https://mirrors.cernet.edu.cn/pypi/web/simple",
    "南方科技大学": "https://mirrors.sustech.edu.cn/pypi/web/simple",
    "豆瓣": "https://pypi.doubanio.com/simple",
    "南阳理工学院": "https://mirror.nyist.edu.cn/pypi/web/simple",
}
TORCH = {
    "上海交通大学": "https://mirror.sjtu.edu.cn/pytorch-wheels",
    "南京大学": "https://mirrors.nju.edu.cn/pytorch/whl",
    "教育网 MirrorZ": "https://mirrors.cernet.edu.cn/pytorch/whl",
}
OFFICIAL = "official"
AUTO = "auto"
SOURCE_FAILED, VERIFY_FAILED = 10, 11
PIP = [sys.executable, "-u", "-m", "pip"]


def indexes(choice, build=None):
    if choice == OFFICIAL:
        return [("官方", f"https://download.pytorch.org/whl/{build}" if build else "https://pypi.org/simple")]
    sources = TORCH if build else PYPI
    names = sources if choice == AUTO else [choice]
    return [(name, sources[name] + (f"/{build}" if build else "")) for name in names]


def pip_run(choice, args, build=None):
    for name, url in indexes(choice, build):
        print(f"使用 {name} · {url}", flush=True)
        cmd = [*PIP, *args, "--index-url", url, "--progress-bar", "raw",
               "--timeout", "15", "--retries", "1", "--no-input"]
        if subprocess.run(cmd).returncode == 0:
            return
        print(f"{name} 未能完成此步骤，请查看上方 pip 错误。", flush=True)
    raise SystemExit(SOURCE_FAILED)


def stage(number, label):
    print(f"STAGE {number} {label}", flush=True)


def setup(build, pypi, torch_source, repair=False):
    stage(1, "检查已安装的环境")
    current = ai.installed_build()
    device = "cpu" if build == "cpu" else "cuda"
    torch, vision = ai.BUILDS[build]
    packages = [f"torch=={torch}+{build}", f"torchvision=={vision}+{build}"]
    stage(2, f"准备 PyTorch · {build}")
    if repair or current != build:
        # Fetch the two exact platform wheels only. Resolve their normal
        # dependencies from the selected PyPI index in the next step.
        pip_run(torch_source, ["install", "--no-deps", "--force-reinstall",
                               "--only-binary=:all:", *packages], build)
    else:
        print(f"复用已安装的 PyTorch · {current}")
    stage(3, "安装训练与检测依赖")
    # Require the selected wheels explicitly so the resolver cannot replace
    # CUDA with an untagged build when filling in transitive dependencies.
    constraints = packages if repair or current != build else []
    pip_run(pypi, ["install", *constraints, "-r", str(ai.ROOT / "requirements.txt")])
    stage(4, "验证 PyTorch 推理")
    if not ai.test_backend(device):
        raise SystemExit(VERIFY_FAILED)

    requirement = ai.runtime_for(build)
    gpu = requirement.startswith("onnxruntime-gpu")
    stage(5, "安装 ONNX Runtime · " + ("GPU" if gpu else "CPU"))
    # Both ORT distributions share files. Fetch a replacement before removing either.
    other = "onnxruntime" if gpu else "onnxruntime-gpu"
    installed = {p.name.lower() for p in metadata.distributions() if p.name}
    if other in installed or repair:
        with TemporaryDirectory() as folder:
            pip_run(pypi, ["download", "--only-binary=:all:", "--no-deps", "-d", folder, requirement])
            wheel = next(Path(folder).glob("*.whl"))
            remove = sorted(installed & {"onnxruntime", "onnxruntime-gpu"})
            if remove:
                subprocess.run([*PIP, "uninstall", "-y", *remove], check=True)
            pip_run(pypi, ["install", *ai.ONNX_PACKAGES, str(wheel)])
    else:
        pip_run(pypi, ["install", *ai.ONNX_PACKAGES, requirement])
    stage(6, "验证 ONNX 卷积推理")
    if not ai.test_backend("onnx-cuda" if gpu else "onnx-cpu"):
        raise SystemExit(VERIFY_FAILED)
    print(f"验证通过 · PyTorch {device.upper()} / ONNX {'GPU' if gpu else 'CPU'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", choices=ai.BUILDS)
    parser.add_argument("pypi", choices=[AUTO, OFFICIAL, *PYPI])
    parser.add_argument("torch_source", choices=[AUTO, OFFICIAL, *TORCH])
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    for key in ("PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_TRUSTED_HOST", "PIP_INDEX_URL"):
        os.environ.pop(key, None)
    setup(**vars(args))


if __name__ == "__main__":
    main()
