"""Exercise the Pulse Lab local MLIR and Python routes with a prebuilt SDK."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check_recipe(engine, source, backend):
    recipe = engine.call("read_recipe", path=source)["recipe"]
    assert recipe["routine"]["kind"] == backend
    recipe["axes"] = []
    recipe["parameters"] = {"amplitude": 0.16, "detuning_hz": 0.0}
    path = f"experiments/qualification-{backend}.lab.json"
    revision = engine.call("create_recipe", path=path, recipe=recipe)["revision"]
    result = {}
    for action in ("compile", "run"):
        job = engine.call("submit", path=path, action=action, revision=revision)
        run = engine.service.runs.wait(job["id"], 30)
        if run["status"] != "succeeded":
            log_path = engine.state / "runs" / job["id"] / "worker.log"
            log = log_path.read_text(errors="replace") if log_path.is_file() else ""
            raise AssertionError(f"{backend} {action}: {run.get('error')}\n{log}")
        assert len(run["results"]) == 1, run
        point = engine.point(run)
        assert point["schedule"]["duration_ns"] == 32, point["schedule"]
        scheduled = engine.call("read_artifact", id=job["id"], index=0, name="scheduled_mlir")
        assert "pulse.drive" in scheduled["text"], scheduled
        controller = engine.artifact_json(run, "controller")
        assert controller["format"] == "cudaq-pulse.controller/1", controller
        result[action] = {
            "duration_ns": point["schedule"]["duration_ns"],
            "controller": controller["format"],
            "artifacts": sorted(point["artifacts"]),
        }
        if action == "run":
            population = point["metrics"]["population"]
            assert math.isfinite(population) and 0 <= population <= 1, point["metrics"]
            result[action]["population"] = population
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True, help="Pulse Lab source directory")
    parser.add_argument("--python-package", type=Path, required=True, help="SDK Python import root")
    parser.add_argument("--capi", type=Path, required=True)
    args = parser.parse_args()
    lab = args.lab.resolve(strict=True)
    python_package = args.python_package.resolve(strict=True)
    capi = args.capi.resolve(strict=True)
    sys.path[:0] = [str(lab), str(python_package)]

    import cudaq_pulse
    from native.capi import PulseABI
    from tests.engine_fixture import EngineFixture

    assert Path(cudaq_pulse.__file__).is_relative_to(python_package), cudaq_pulse.__file__
    abi = PulseABI(capi)
    assert abi.version == (0, 58), abi.version
    profile = {
        "python": sys.executable,
        "capi_library": str(capi),
        "variables": {"PYTHONPATH": str(python_package)},
    }
    with tempfile.TemporaryDirectory(prefix="pulse-lab-worker-smoke-") as directory:
        with EngineFixture(directory, profile) as engine:
            routes = {
                "mlir": check_recipe(engine, "experiments/rabi.lab.json", "mlir"),
                "python": check_recipe(engine, "experiments/rabi-python.lab.json", "python"),
            }

    print(
        json.dumps(
            {
                "lab_revision": subprocess.check_output(
                    ["git", "-C", os.fspath(lab), "rev-parse", "HEAD"], text=True
                ).strip(),
                "capi_version": list(abi.version),
                "capi_build_stamp": abi.build_stamp,
                "capi_library": str(capi),
                "python": sys.version.split()[0],
                "python_package": cudaq_pulse.__file__,
                "routes": routes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
