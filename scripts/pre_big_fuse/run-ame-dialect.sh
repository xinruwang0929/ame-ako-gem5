#!/usr/bin/env bash
# 流程：手写 AME MLIR → Buddy 降低 → LLVM 生成 Ztt 目标文件 → 链接 → gem5 → 导出。
# 原始 TileLang 算子提供公式和形状，脚本的编译入口是手写 MLIR。
# 命令失败、变量未定义或管道中任一命令失败时终止流程。
set -euo pipefail
# 以脚本位置定位工程根目录，因此可从任意当前目录调用。
work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
src="$work/kernels/pre_big_fuse"
out="$work/outputs/pre_big_fuse"
# Buddy 提供方言转换、IR 翻译和代码生成驱动。LLVM 提供 Clang、汇编器和反汇编器。
buddy="$work/build/ame-dialect/buddy/bin"
llvm="$work/build/ame-dialect/llvm/bin"
# 复用现有 AME_gem5、它的链接器，以及 Buddy 上游的 gem5 示例。
engine="${AME_ENGINE:-$HOME/AME_gem5}"
example="$work/external/ame-dialect/buddy-mlir/examples/AMEDialect/gem5"
tool="${AME_LINKER_ROOT:-$engine/toolchain/install}"
# 可以从命令行设置不同的测试规模。三个值分别对应 GEMM 分片、token 和 hidden。
splits="${BIG_FUSE_SPLITS:-3}"
tokens="${BIG_FUSE_TOKENS:-3}"
hidden="${BIG_FUSE_HIDDEN:-9}"
profile="${BIG_FUSE_PROFILE:-0}"
[[ "$profile" =~ ^[012]$ ]] || { echo "Invalid BIG_FUSE_PROFILE" >&2; exit 2; }
for dim in "$splits" "$tokens" "$hidden"; do
    if [[ ! "$dim" =~ ^[1-9][0-9]*$ ]]; then
        printf '测试维度应为正整数。\n' >&2
        exit 2
    fi
done
# 普通运行保存到当前算子的 latest，复跑成功后替换上一次结果。
source "$work/scripts/ame-dialect/run-output.sh"
# 保存编译入口和 C 驱动的源码快照，并记录 AME_gem5 提交。
# 默认编译复用 tile 的版本。基线仍可通过同一工具链和相同输入单独复跑。
case "${AME_KERNEL_VARIANT:-001}" in
    baseline|000) source_mlir="$src/pre_big_fuse.000.mlir" ;;
    best|001) source_mlir="$src/pre_big_fuse.001.mlir" ;;
    candidate) source_mlir="${AME_CANDIDATE_MLIR:?缺少候选 MLIR 路径}" ;;
    *) printf '未知算子版本：%s\n' "$AME_KERNEL_VARIANT" >&2; exit 2 ;;
esac
test -f "$source_mlir"
ame_begin_run "${AME_OUTPUT_ROOT:-$out}"
kernel_ir="$run/kernel.ll"
kernel_obj="$run/kernel.o"
if [[ "${AME_BUILD_ONLY:-0}" == 1 ]]; then
    kernel_ir="$run/03_kernel.ll"
    kernel_obj="$run/04_kernel.o"
fi
cp -- "$source_mlir" "$run/00_handwritten.mlir"
cp -- "$src/gem5_driver.c" "$run/"
if [[ -z "${AME_MODEL_HEADER:-}" ]]; then
    git -C "$engine" rev-parse HEAD > "$run/gem5-commit.txt"
fi
model_flags=()
if [[ -n "${AME_MODEL_HEADER:-}" ]]; then
    model_flags=(-include "$AME_MODEL_HEADER")
fi
printf '{"splits": %s, "tokens": %s, "hidden": %s, "profile": %s, "mhc_mult": 4, "sinkhorn_repeat": 10, "post_mult": 2, "eps": 1e-6}\n' \
    "$splits" "$tokens" "$hidden" "$profile" > "$run/config.json"

# 先把 AME 方言操作转换成 llvm.riscv.ztt.* intrinsic 调用。
# 01_ame_lowered.mlir 仍可含 SCF、MemRef、Arith 等 MLIR 方言。
"$buddy/buddy-opt" "$run/00_handwritten.mlir" --lower-ame \
    -o "$run/01_ame_lowered.mlir"
# 继续降低通用操作：SCF 循环和分支变成控制流，MemRef 描述符变成 LLVM 表示。
# math.exp 降为 expf 调用，函数转换生成 C ABI 包装，最后清理中间类型转换。
# 02_llvm.mlir 仍是 MLIR 文本，里面主要使用 LLVM 方言。
"$buddy/buddy-opt" "$run/01_ame_lowered.mlir" \
    --convert-scf-to-cf --expand-strided-metadata --lower-affine \
    --convert-math-to-libm --convert-math-to-llvm --convert-arith-to-llvm \
    --convert-cf-to-llvm --convert-func-to-llvm --finalize-memref-to-llvm \
    --reconcile-unrealized-casts -o "$run/02_llvm.mlir"
# 把 LLVM 方言翻译成真正的 LLVM IR，保存为 kernel.ll。
"$buddy/buddy-translate" --buddy-to-llvmir "$run/02_llvm.mlir" -o "$kernel_ir"
# 启用 XAME 和 gem5 对应特性。buddy-llc 调用 LLVM RISC-V 后端选择 Ztt 指令、
# 分配寄存器并生成可重定位的 kernel.o，同时检查机器指令。
features=+m,+a,+f,+d,+c,+xame,+xame-gem5
"$buddy/buddy-llc" "$kernel_ir" -mtriple=riscv64-unknown-elf \
    -mattr="$features" -target-abi=lp64d -code-model=medium \
    -verify-machineinstrs -filetype=obj -o "$kernel_obj"
if [[ "${AME_BUILD_ONLY:-0}" == 1 ]]; then
    "$llvm/llvm-objdump" -dr --mattr="$features" "$kernel_obj" > "$run/05_kernel.dis"
fi

# Clang 编译 C 驱动。驱动准备输入和 memref 描述符，提供标量 expf，
# 调用算子后输出结果。浮点收缩关闭，避免驱动中的乘加被合并。
"$llvm/clang" --target=riscv64-unknown-linux-gnu -march=rv64gc -mabi=lp64d \
    -nostdinc -isystem "$("$llvm/clang" -print-resource-dir)/include" -O2 -ffreestanding -fno-builtin -ffp-contract=off -fno-pic -fno-pie \
    "-DBIG_FUSE_SPLITS=$splits" "-DBIG_FUSE_TOKENS=$tokens" "-DBIG_FUSE_HIDDEN=$hidden" "-DBIG_FUSE_PROFILE=$profile" \
    "${model_flags[@]}" -c "$run/gem5_driver.c" -o "$run/driver.o"
# 汇编上游的 _start，并直接复用 pre_split_mixes 的 SE 输出系统调用封装。
"$llvm/llvm-mc" -triple=riscv64 -mattr="$features" -target-abi=lp64d \
    -filetype=obj "$example/demo-start.S" -o "$run/start.o"
"$llvm/llvm-mc" -triple=riscv64 -mattr="$features" -target-abi=lp64d \
    -filetype=obj "$work/kernels/pre_split_mixes/guest_write.S" -o "$run/guest_write.o"
# 将启动、输出、驱动、算子四个目标文件静态链接成 gem5 加载的 RISC-V ELF。
"$tool/bin/ld.lld" -m elf64lriscv -static -e _start --no-relax \
    "$run/start.o" "$run/guest_write.o" "$run/driver.o" "$kernel_obj" \
    -o "$run/pre_big_fuse.elf"
# 先反汇编整个 ELF，再单独摘出 pre_big_fuse 函数，便于找到 Ztt 指令。
"$llvm/llvm-objdump" -d --mattr="$features" "$run/pre_big_fuse.elf" > "$run/pre_big_fuse.dis"
awk '/^[[:xdigit:]]+ <pre_big_fuse>:/ {p=1; print; next}
     p && /^[[:xdigit:]]+ </ {exit}
     p' "$run/pre_big_fuse.dis" > "$run/kernel.dis"
# 逐项检查 LLVM IR 中的 intrinsic 和算子反汇编中的助记符。缺失时脚本会退出。
for op in ame.acquire msettyp mls.rm mmul.ew madd.ew mss.rm ame.release; do
    grep -F "llvm.riscv.ztt.$op" "$kernel_ir" >/dev/null
    grep -m 1 -F "$op" "$run/kernel.dis"
done

# The upstream demo uses integer only; this kernel also needs scalar FP.
# 启用 F/D 供标量浮点使用，启用 Zcd 供编译器生成的压缩双精度装载/存储使用。
if [[ "${AME_BUILD_ONLY:-0}" == 1 ]]; then
    exit 0
fi
sed 's/"M", "Zicsr"/"M", "F", "D", "Zcd", "Zicsr"/' "$example/run-se.py" > "$run/run-se.py"
# 以 syscall-emulation 模式运行 ELF。run.log 含 guest 标记输出，m5out 保存模拟配置、统计和结果报告。
# 对照实验记录模拟指令的 tick，用 C 接口入口和返回定位算子区间。
trace_options=()
if [[ "${AME_KERNEL_TRACE:-0}" == 1 ]]; then
    trace_options=(--debug-flags=Exec --debug-file=exec.log)
fi
"$engine/build/RISCV/gem5.opt" -d "$run/m5out" "${trace_options[@]}" "$run/run-se.py" \
    --binary "$run/pre_big_fuse.elf" 2>&1 | tee "$run/run.log"
# 解码全部输出并与宿主独立公式对照。随后就地加中文注释，供逐层阅读。
if [[ "${BIG_FUSE_EXTERNAL_ORACLE:-0}" == 1 ]]; then
    python3 "$work/scripts/pre_big_fuse/check-results.py" "$run" --decode-only
else
    python3 "$work/scripts/pre_big_fuse/check-results.py" "$run"
fi
python3 "$work/scripts/pre_big_fuse/annotate-artifacts.py" "$run"
printf 'Results: %s\n' "$run"
