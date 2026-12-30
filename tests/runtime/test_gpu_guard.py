# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _build_config
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from cudaq_pulse.quantum_systems.base import PhysicalQudit
from cudaq_pulse.runtime import gpu

from tests._handles import Q
from tests.runtime._lowering import evolve, on

compiler_only = pytest.mark.skipif(
    _build_config.GPU_RUNTIME_ENABLED, reason="checks the compiler-only configuration"
)


@pytest.fixture(scope="module")
def frontend_diagnostics():
    fixture = Path(__file__).parents[1] / "parity/fixtures/frontend_diagnostics.json"
    return json.loads(fixture.read_bytes())


@pytest.fixture(autouse=True)
def _fresh_guard(monkeypatch):
    monkeypatch.delenv("CUDM_RUNTIME_LIB", raising=False)
    monkeypatch.setattr(gpu, "_runtime", None)


def test_error_classes_are_distinct():
    errors = (gpu.GpuSupportNotBuiltError, gpu.GpuRuntimeLoadError, gpu.GpuDeviceUnavailableError)
    for error in errors:
        assert issubclass(error, gpu.GpuRuntimeError)
        assert all(not issubclass(error, other) for other in errors if other is not error)


def _assert_runtime_metadata(error, expected):
    assert getattr(error, "code", None) == expected["code"]
    assert error.location is expected["location"]
    assert [
        {"message": problem.message, "fix": problem.fix} for problem in error.problems
    ] == expected["problems"]


@compiler_only
def test_compiler_only_build_reports_missing_gpu_support(frontend_diagnostics):
    expected = frontend_diagnostics["gpu_support_not_built"]
    with pytest.raises(gpu.GpuSupportNotBuiltError) as caught:
        gpu.require_gpu_runtime()
    assert type(caught.value).__name__ == expected["kind"]
    assert str(caught.value) == expected["exact_message"]
    _assert_runtime_metadata(caught.value, expected)


@compiler_only
def test_evolve_on_compiler_only_build_raises_not_built():

    @pulse.kernel
    def kernel(q0):
        d0 = get_drive_line(q0)
        drive(d0, gaussian(40, 0.3, 10.0))

    target = pulse.quantum_system(
        name="guard",
        qudits={
            0: PhysicalQudit(
                index=0, frequency_hz=5.0e9, anharmonicity_hz=-200.0e6, t1_us=0.0, t2_star_us=0.0
            )
        },
    )
    with pytest.raises(gpu.GpuSupportNotBuiltError):
        evolve(on(target, kernel, Q[0]), t_start=0.0, t_end=20.0, step_count=10)


def test_override_pointing_nowhere_is_a_load_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDM_RUNTIME_LIB", str(tmp_path / "missing.so"))
    with pytest.raises(gpu.GpuRuntimeLoadError, match="not a file"):
        gpu.require_gpu_runtime()


def test_invalid_runtime_override_display_matches_oracle(monkeypatch, frontend_diagnostics):
    for case in frontend_diagnostics["gpu_runtime_invalid_overrides"]:
        monkeypatch.setenv("CUDM_RUNTIME_LIB", case["path"])
        with pytest.raises(gpu.GpuRuntimeLoadError) as caught:
            gpu.require_gpu_runtime()
        assert type(caught.value).__name__ == case["kind"]
        assert str(caught.value) == case["exact_message"]
        _assert_runtime_metadata(caught.value, case)


def test_unloadable_library_is_a_load_error(monkeypatch, tmp_path):
    bogus = tmp_path / "libcudm-runtime.so"
    bogus.write_bytes(b"not a shared library")
    monkeypatch.setenv("CUDM_RUNTIME_LIB", str(bogus))
    with pytest.raises(gpu.GpuRuntimeLoadError) as info:
        gpu.require_gpu_runtime()
    assert isinstance(info.value.__cause__, OSError)


@pytest.mark.parametrize(("count", "status"), [(0, 0), (1, 0), (0, 35)])
def test_runtime_device_count_without_cuda(tmp_path, count, status, frontend_diagnostics):
    def get_count(output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int)).contents.value = count
        return status

    runtime = SimpleNamespace(
        cudaGetDeviceCount=get_count, cudaGetErrorString=lambda _code: b"mock CUDA failure"
    )
    path = tmp_path / "libcudm-runtime.so"
    if count:
        assert gpu._device_count(runtime, path) == count
    else:
        cases = frontend_diagnostics["gpu_device_unavailable"]
        expected = next(case for case in cases if case["status"] == status)
        with pytest.raises(gpu.GpuDeviceUnavailableError) as caught:
            gpu._device_count(runtime, path)
        assert type(caught.value).__name__ == expected["kind"]
        assert str(caught.value) == expected["message_template"].format(path=path)
        _assert_runtime_metadata(caught.value, expected)


def test_runtime_library_resolves_symbols_in_its_own_scope(
    monkeypatch, tmp_path, frontend_diagnostics
):
    root = Path(__file__).resolve().parents[2]
    source = root / "rust/cudaq-pulse/tests/fixtures/gpu_runtime.cpp"
    if not source.is_file():
        pytest.skip("needs the shared mock runtime from the source tree")

    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    extension = "dylib" if sys.platform == "darwin" else "so"

    def build(name, *flags):
        library = tmp_path / f"{name}.{extension}"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++20",
                shared,
                "-fPIC",
                "-I",
                str(root / "core/runtime/cudm"),
                *flags,
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
        return library

    runtime_path = build("runtime", "-DMOCK_GPU_COUNT=1", "-DMOCK_GPU_STATUS=0")
    dependency_path = build("dependency", "-DMOCK_GPU_DEPENDENCY")
    dependency = ctypes.CDLL(str(dependency_path), mode=ctypes.RTLD_LOCAL)
    monkeypatch.setenv("CUDM_RUNTIME_LIB", str(runtime_path))
    monkeypatch.delenv("CUDAQ_PULSE_CUDA", raising=False)
    monkeypatch.setattr(gpu, "_installed_cuda_majors", lambda: [])

    def call(library, name):
        function = getattr(library, name)
        function.argtypes = []
        function.restype = ctypes.c_int
        return function()

    expected = frontend_diagnostics["gpu_runtime_library"]
    runtime = gpu.require_gpu_runtime()
    assert call(runtime.library, expected["symbol"]) == expected["value"]
    assert call(dependency, expected["symbol"]) == expected["dependency_value_for_same_symbol"]
    assert call(dependency, expected["dependency_symbol"]) == expected["dependency_value"]
    for name in (expected["dependency_symbol"], expected["missing"]):
        with pytest.raises(AttributeError):
            getattr(runtime.library, name)


def _gpu_after_fork_probe(path):
    def get_count(output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int)).contents.value = 1
        return 0

    library = SimpleNamespace(cudaGetDeviceCount=get_count, cudaGetErrorString=lambda _: b"")
    with (
        patch.dict(os.environ, CUDM_RUNTIME_LIB=path),
        patch.object(gpu, "_installed_cuda_majors", return_value=[]),
        patch.object(gpu, "_load", return_value=library) as load,
    ):
        os.environ.pop("CUDAQ_PULSE_CUDA", None)
        runtime = gpu.require_gpu_runtime()
        assert runtime.device_count == 1
        child = os.fork()
        if child == 0:
            signal.alarm(10)
            try:
                try:
                    gpu.require_gpu_runtime()
                except gpu.GpuDeviceUnavailableError as error:
                    assert load.call_count == 1
                    assert error.location is None
                    diagnostic = {
                        "kind": type(error).__name__,
                        "code": getattr(error, "code", None),
                        "location": None,
                        "problems": [{"message": p.message, "fix": p.fix} for p in error.problems],
                        "exact_message": str(error),
                    }
                    print(json.dumps(diagnostic), flush=True)
                else:
                    raise AssertionError("the child loaded a runtime after fork")
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)

        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert gpu.require_gpu_runtime() is runtime
        assert load.call_count == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires a forked child process")
def test_initialized_gpu_runtime_is_unavailable_after_fork(tmp_path, frontend_diagnostics):
    library = tmp_path / "mock-runtime.so"
    library.touch()
    output = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tests.runtime.test_gpu_guard import _gpu_after_fork_probe; "
            "_gpu_after_fork_probe(sys.argv[1])",
            str(library),
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert output.returncode == 0, output.stderr
    assert json.loads(output.stdout) == frontend_diagnostics["gpu_after_fork"]


def _fake_site(root, relatives):
    for relative in relatives:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


@pytest.mark.parametrize("major", [12, 13])
def test_cuda_wheel_libraries_are_found_in_load_order(tmp_path, major):
    # Namespace packages may be split across site directories.
    libraries = gpu._CUDA_WHEEL_LIBRARIES[major]
    nvidia = [r for r in libraries if r.startswith("nvidia/")]
    others = [r for r in libraries if r not in nvidia]
    _fake_site(tmp_path / "site_a", nvidia)
    _fake_site(tmp_path / "site_b", others)
    roots = {
        top: [tmp_path / "site_a" / top, tmp_path / "site_b" / top]
        for top in ("nvidia", "cutensor", "cuquantum")
    }

    found, missing = gpu._locate_cuda_wheel_libraries(libraries, lambda top: roots[top])

    assert missing == []
    assert [p.name for p in found] == [r.rsplit("/", 1)[1] for r in libraries]


@pytest.mark.parametrize(
    ("major", "cublas"),
    [
        (12, ["libcublasLt.so.12", "libcublas.so.12"]),
        (13, ["libcublasLt.so.13", "libcublas.so.13"]),
    ],
)
def test_cuda_wheel_libraries_report_what_is_not_installed(tmp_path, major, cublas):
    libraries = gpu._CUDA_WHEEL_LIBRARIES[major]
    present = [r for r in libraries if "cublas" not in r]
    _fake_site(tmp_path, present)

    found, missing = gpu._locate_cuda_wheel_libraries(libraries, lambda top: [tmp_path / top])

    assert missing == cublas
    assert len(found) == len(present)


def test_load_error_names_libraries_missing_from_wheels(tmp_path):
    bogus = tmp_path / "libcudm-runtime.so"
    bogus.write_bytes(b"not a shared library")
    with pytest.raises(gpu.GpuRuntimeLoadError, match="libcublas.so.12"):
        gpu._load(bogus, ["libcublas.so.12"])


def test_in_process_jit_executes_llvm_dialect():
    module = MLIRPipeline().jit_llvm_dialect(
        """
        llvm.func @add(%a: i64, %b: i64) -> i64 {
          %sum = llvm.add %a, %b : i64
          llvm.return %sum : i64
        }
        """,
        [],
    )
    add = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_int64)(module.lookup("add"))
    assert add(40, 2) == 42


def test_in_process_jit_reports_unknown_symbols():
    module = MLIRPipeline().jit_llvm_dialect("llvm.func @noop() { llvm.return }", [])
    with pytest.raises(RuntimeError, match="missing_entry"):
        module.lookup("missing_entry")
