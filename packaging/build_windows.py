"""Create a Windows x64 base package. AI packages are installed on the target PC."""
from importlib.metadata import distribution
from pathlib import Path
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path(sys.prefix)
OUT = ROOT / "dist" / "YOLO-Trainer-GUI"
BASE_PACKAGES = (
    "PyQt6", "PyQt6-Qt6", "PyQt6-sip", "opencv-python", "numpy", "Pillow",
    "PyYAML", "tqdm", "colorama", "mss", "pip", "setuptools", "wheel", "packaging",
)


def copy_tree(source, target, *exclude):
    shutil.copytree(source, target, copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pdb", *exclude))


def copy_runtime(runtime):
    # Preserve sys.executable for the training, detection and annotation workers.
    runtime.mkdir()
    for name in ("python.exe", "LICENSE_PYTHON.txt"):
        shutil.copy2(PREFIX / name, runtime)
    for directory in (PREFIX, PREFIX / "Library/bin"):
        for dll in directory.glob("*.dll"):
            if not (runtime / dll.name).exists():
                shutil.copy2(dll, runtime)
    copy_tree(PREFIX / "DLLs", runtime / "DLLs")
    copy_tree(PREFIX / "Lib", runtime / "Lib", "site-packages", "test", "idlelib")
    site = PREFIX / "Lib/site-packages"
    destination = runtime / "Lib/site-packages"
    destination.mkdir()
    # Include shared namespaces, wheel metadata and native directories like numpy.libs.
    entries = set()
    for package in BASE_PACKAGES:
        dist = distribution(package)
        if not dist.files or dist.locate_file("").resolve() != site:
            sys.exit(f"Missing local package files: {package}")
        entries.update(f.parts[0] for f in dist.files if not Path(f).anchor and f.parts[0] != "..")
    for name in sorted(entries):
        if (site / name).is_dir():
            copy_tree(site / name, destination / name)
        else:
            shutil.copy2(site / name, destination / name)


def build():
    if (sys.platform != "win32" or sys.maxsize <= 2**32 or
            sys.version_info[:2] != (3, 11) or not (PREFIX / "conda-meta").is_dir()
            or PREFIX.name.lower() != "yolo-trainer"):
        sys.exit("请使用项目的 Windows x64 yolo-trainer Conda 环境（Python 3.11）。")
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        sys.exit("缺少 .NET Framework C# 编译器 " + str(compiler))
    archive = OUT.with_suffix(".zip")
    if OUT.exists() or archive.exists():
        sys.exit(f"为避免覆盖已安装的环境，请先移走旧目录 {OUT}")
    app = OUT / "app"
    app.mkdir(parents=True)
    (app / "runtime.lock").touch()
    for exe in ("启动.exe", "安装推理环境.exe"):
        subprocess.run([compiler, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                        "/optimize+", "/reference:System.Windows.Forms.dll",
                        *(["/define:INSTALLER"] if exe == "安装推理环境.exe" else []),
                        f"/out:{OUT / exe}", ROOT / "packaging/Launcher.cs"], check=True)
    for name in ("main.py", "train_helper.py", "export_helper.py", "detect_helper.py",
                 "detect_server.py", "requirements.txt", "requirements-base.txt", "LICENSE",
                 "tools/yolov8n.pt", "tools/yolo11n.pt", "tools/yolo26n.pt", "weights/sam2.1_t.pt"):
        (app / name).parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / name, app / name)
    for name in ("ui", "utils"):
        (app / name).mkdir()
        for source in (ROOT / name).glob("*.py"):
            shutil.copy2(source, app / name)
    print("正在复制基础运行库…", flush=True)
    copy_runtime(app / "runtime")
    subprocess.run([OUT / "启动.exe", "--smoke-test"], check=True, timeout=120)
    subprocess.run([OUT / "安装推理环境.exe", "--smoke-test"], check=True, timeout=60)
    print("正在压缩并校验…", flush=True)
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=3) as bundle:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(OUT.parent))
    with ZipFile(archive) as bundle:
        bad_file = bundle.testzip()
        if bad_file:
            sys.exit(f"压缩包校验失败 {bad_file}")
    print("构建完成", archive)


if __name__ == "__main__":
    build()
