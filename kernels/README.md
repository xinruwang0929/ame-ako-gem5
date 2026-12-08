# 算子优化版本

两个算子独立编号。历史基线为 `<算子>.000.mlir`，历史最优实现为 `<算子>.001.mlir`。
以 `001` 为当前优化起点，保留已有版本，后续依次创建 `002`、`003`、`004`。

`run_cases.py` 默认运行 `001`。`--variant baseline` 等价于 `--variant 000`，`--variant best` 等价于 `--variant 001`。

## 编译产物

Timing 构建按算子保存到 `kernels/<算子>/compile/<用例>/<运行目录>/latest/`。
每次运行独立保存。按 lowering 顺序查看：

1. `00_handwritten.mlir`：实际送入编译的 AME Dialect MLIR。
2. `01_ame_lowered.mlir`：`buddy-opt --lower-ame` 输出。
3. `02_llvm.mlir`：通用 MLIR 转换后的 LLVM Dialect。
4. `03_kernel.ll`：`buddy-translate --buddy-to-llvmir` 输出。
5. `04_kernel.o`：`buddy-llc` 生成的算子对象文件。
6. `05_kernel.dis`：算子对象文件的反汇编和重定位记录。

## 仿真结果目录

运行时按模拟器配置传入 `--output`。Atomic 保存到
`outputs/pre_split_mixes/atomic/<版本>-<用例范围>-<时间戳>/`，Timing 保存到
`outputs/pre_split_mixes/timing/<版本>-<用例范围>-<时间戳>/`。
同一批对照运行可以共用时间戳。运行目录下的 `profiles/` 按算子和用例保存结果，
实际配置以 `config.ini` 和 `profile.json` 为准。
