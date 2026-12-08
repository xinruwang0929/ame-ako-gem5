# AME AKO gem5 experiments

RISC-V AME kernels and gem5 evaluation harness for pre_split_mixes and pre_big_fuse.

| Kernel | Atomic SE best | Baseline | 12-case geometric mean ROI speedup |
|---|---|---|---|
| pre_split_mixes | 011 | 001 | 9.4555x |
| pre_big_fuse | 018 | 002 | 3.609877x |

Numbered MLIR files include experimental variants. The legacy shell alias best can select 001. Use explicit variant numbers in the evaluation entry point.

## Local dependencies

Use an AME/Ztt-enabled Buddy/LLVM toolchain under build/ame-dialect/{buddy,llvm}/bin, an AME-enabled gem5.opt under references/AME_gem5/build/RISCV, and the compatible ld.lld via --linker-root. Supply the MutaKernel validator at references/mutakernel-validation. Python needs NumPy and PyTorch. Validate dependency revisions against your local toolchain before comparing performance. Timing configuration is included for investigation. Published best results use Atomic SE.

## Atomic smoke tests

Run from the repository root after installing the dependencies.

```bash
exp=experiments/mhc_input_profiles/model_inputs_timing
python3 "$exp/generate.py" --out "$exp/inputs" --case n4-heterogeneous
python3 "$exp/run_cases.py" --simulator atomic --no-trace --op pre_split_mixes --variant 011 --case n4-heterogeneous --output outputs/split-011-smoke
python3 "$exp/run_cases.py" --simulator atomic --no-trace --op pre_big_fuse --variant 018 --case n4-heterogeneous --output outputs/fuse-018-smoke
```

See trajectory/ for previously measured results.
