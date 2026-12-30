"""Prepare the environment for ONNX models running on GPU.

onnxruntime-gpu needs CUDA/cuDNN DLLs at session-creation time. On a
PyTorch machine those DLLs already exist under ``torch/lib`` but are not
on the default DLL search path, so the CUDA execution provider fails to
initialize and silently falls back to CPU.
"""

from __future__ import annotations

import os


def prepare_onnx_env(model_path) -> None:
    """Call before loading a .onnx model with ultralytics.

    - Skips ultralytics' auto pip-install of onnxruntime-gpu (its default
      build targets a different CUDA major than PyTorch's bundled libs).
    - Adds torch/lib to the DLL search path so CUDAExecutionProvider
      can load (cublas/cudnn/cudart shipped with PyTorch).
    """
    if not str(model_path).lower().endswith(".onnx"):
        return

    os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")

    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
            if os.path.isdir(torch_lib):
                parts = os.environ.get("PATH", "").split(os.pathsep)
                if torch_lib not in parts:
                    os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
                try:
                    # Python 3.8+: explicit dirs for dependent-DLL resolution
                    os.add_dll_directory(torch_lib)
                except (OSError, AttributeError):
                    pass
    except Exception:
        pass

    try:
        # onnxruntime >= 1.21 official helper (no-op on 1.20.x)
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
    except Exception:
        pass
