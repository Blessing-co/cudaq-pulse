# Pulse workload inputs for cuDensityMat

The [workload catalog](catalog.json) and [input archive](workload-inputs.tar.xz)
collect the relevant Pulse simulation workloads across transmons, cat qubits,
and neutral atoms. The archive contains 28 inspected intervals from 11
runnable cases. The catalog also links the related simulation, scheduling,
and decoder code that does not produce cuDensityMat input.

Follow the calibrated Surface-17 pair from its
[Hamiltonian and collapse terms](surface17-pair.hamiltonian-qop.mlir) through
[cuDensityMat operator construction](surface17-pair.cudm.mlir) to the
[emitted `cudm_*` ABI calls](surface17-pair.runtime-llvm.mlir).
All three files come from the same interval in the archive.

## Start here

| Workload | Captured input |
| --- | --- |
| [Calibrated Surface-17 pair](../../../examples/transmon/transmon_surface17_evolve_gpu.py#L14-L49) | D2 and X1, 9 × 9 density matrix, 10 Hamiltonian and 6 collapse terms, 2,001 device steps |
| [Surface-17 stabilizer neighborhood](../../../docs/tutorials/scripts/simulation_size-transmons.py#L18-L75) | D4, D5, D7, D8, Z2, 243 × 243 density matrix, 33 Hamiltonian and 13 collapse terms, 33,600 steps; CZ slots are waits |
| [Eight-qubit ladder](../../../tests/runtime/test_8qubit_gpu.py#L74-L110) | 256-amplitude pure state and 200 RK4 steps |
| [Concurrent drive trains](../../../tests/runtime/test_concurrent_runs_gpu.py#L25-L69) | All eight 160-pulse programs under fused and dense lowering; capture visits members in index order |
| [Batched measurement branches](../../../tests/runtime/test_batched_branches_gpu.py#L45-L98) | Four windows with 1, 3, 9, and 27 states; later inputs come from the CPU reference integrator |
| [Net-zero flux CZ](../../../examples/transmon/transmon_surface17_flux_cz.py#L219-L258) and [repetition-code syndrome](../../../docs/tutorials/scripts/realtime_decoding.py#L174-L187) | CPU operator inputs for the calibrated flux pulse and five-qubit feedback sequence |
| [Modeled cat hold](../../../examples/cat/stabilized_cat.py#L46-L70) and [dispersive storage Ramsey](../../../examples/cat/dispersive_shift.py#L98-L123) | CPU operator inputs for dissipative two-photon pumping and a storage coupled to a transmon |
| [Neutral-atom blockade](../../../examples/neutral_atom/van_der_waals_blockade.py#L90-L104) | CPU operator input for two Rydberg atoms under a collective drive |

Each GPU interval contains the annotated Pulse MLIR sent to the GPU lowering,
QOp Hamiltonian and collapse terms, cuDensityMat MLIR with elementary matrices
and callback arguments, and LLVM IR calling the `cudm_*` ABI. The operator
JSON includes the local factors, complex coefficients, callback parameters,
mode extents, time window, integration step count, and state shape.
The separate initial state buffer contains little-endian complex128 values
in column-major order, one batch member after the next.

The CPU cases record the operator tuple handed to the CPU integrator,
including sampled coupling coefficients where the device model maps them.
The neutral-atom solver, modeled cat pump, and actual flux-CZ pulses use
CPU paths today. The catalog links eliminated-buffer and trajectory cat
workloads separately because they use specialized CPU solvers.
[Coupling-line dispatch](../../../core/frontend/cudaq_pulse/runtime/_coupled.py#L97-L101) · [Trajectory backend](../../../core/frontend/cudaq_pulse/runtime/_trajectories.py#L511-L515) · [Neutral-atom backend](../../../core/frontend/cudaq_pulse/quantum_systems/neutral_atom.py#L149-L151)

## Hardware benchmark starting point

The calibrated pair is a correctness check. The stabilizer neighborhood
provides a realistic seed to extend to 8 and 9 driven, dissipative qutrits
on H200 or B200 using the supported microwave drives, fixed exchange, and
residual ZZ. Nine qutrits give a dimension of 19,683. Complex128 input and
output states plus seven scratch states take about 55.8 GB before the
cuDensityMat workspace. This sizing estimate does not measure GPU
utilization. [GPU scratch allocation](../../../core/runtime/cudm/cudm_runtime.cpp#L1033-L1050)

## Reproduce

Use this source checkout with a compatible native SDK, NumPy and pytest.
No GPU is needed to capture the operations. The script hooks the GPU launch
boundary and stops before CUDA execution. The batch case advances on the
CPU to derive later branch states; pulse train inputs are collected serially.

```sh
python benchmarks/simulation/workload_inputs/capture.py --list
python benchmarks/simulation/workload_inputs/capture.py \
  --case surface17-pair --output /tmp/pulse-pair
python benchmarks/simulation/workload_inputs/capture.py \
  --all --output /tmp/pulse-workload-inputs
```

`--omit-llvm` saves space for larger captures. The deposited inputs used the
existing macOS SDK built from `c73f26a78189` with LLVM 22.1.8 and the
`2050c689a8e2` workload sources. Verification replayed all 23 GPU lowering
intervals byte for byte using their recorded operator lowering modes and
checked dimensions and state buffers for all 28 intervals. No run measured
GPU time or occupancy.
