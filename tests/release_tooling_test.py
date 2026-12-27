from __future__ import annotations

from pathlib import Path

from hello_ot.diagnose import collect_diagnostics
from hello_ot._native_compat import native_runtime_compatibility


ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "tests").parent
RESOURCES = ROOT / "release/hello" if (ROOT / "release/hello").is_dir() else ROOT


def test_diagnostics_reports_all_native_extensions() -> None:
    # CN: 诊断必须逐一报告全部扩展，缺失时也不能在收集阶段崩溃。
    # EN: Diagnostics must report all required extensions without crashing when any are absent.
    report = collect_diagnostics()
    assert set(report["native_extensions"]) == {
        "sparse_pair_cost",
        *{f"scan_{part}" for part in ("initial", "initial_small", "pricing", "pricing_small", "cost")},
        "support_sparsifier",
        "cupdlpx",
    }
    assert isinstance(report["wsl2"], bool)
    assert report["native_runtime_compatible"] == native_runtime_compatibility()[0]


def test_native_build_script_has_explicit_release_architectures() -> None:
    # CN: 构建脚本不能根据构建机可见 GPU 隐式缩窄发行架构。
    # EN: The build script must not implicitly narrow release architectures to GPUs visible on the builder.
    text = (RESOURCES / "scripts/build_native_wheel.sh").read_text(encoding="utf-8")
    assert "8.0 8.6 8.9 9.0+PTX" in text
    assert "torch==2.7.1+cu118" in text
    assert "release 11.8" in text
    assert "cuda_runtime.h" in text
    assert "_GLIBCXX_USE_CXX11_ABI" in text


def test_layered_environment_installers_pin_compatible_stacks() -> None:
    # CN: 三层安装必须共享 Python/PyTorch 数值栈，并隔离 JAX 的 cuDNN 8。
    # EN: The three installers must share one Python/PyTorch stack and isolate JAX cuDNN 8.
    create = (RESOURCES / "scripts/create_hello_ot_env.sh").read_text(encoding="utf-8")
    native = (RESOURCES / "scripts/install_native.sh").read_text(encoding="utf-8")
    jax = (RESOURCES / "scripts/install_jax_gpu.sh").read_text(encoding="utf-8")
    assert "numpy==1.26.4 scipy==1.15.3" in create
    installer = (RESOURCES / "scripts/install_backend.py").read_text(encoding="utf-8")
    assert 'install_backend.py" native' in native
    assert '"--no-deps", "--force-reinstall"' in installer
    assert "hello_ot_{args.backend}" in installer
    assert "jaxlib==0.4.25+cuda11.cudnn86" in jax
    assert "nvidia-cudnn-cu11==8.9.6.50" in jax
    assert 'ACTIVATE_DIR="$ENV_PREFIX/etc/conda/activate.d"' in jax
    assert 'LD_LIBRARY_PATH="$JAX_CUDNN_LIB' in jax
    assert "PYTORCH_CUDA_LIBS" in jax
