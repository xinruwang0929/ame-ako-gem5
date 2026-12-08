#!/usr/bin/env bash
# 流程：手写 AME MLIR → Buddy 降低 → LLVM 生成 Ztt 目标文件 → 链接 → gem5 → 导出。
# 原始 TileLang 算子提供公式和形状，脚本的编译入口是手写 MLIR。
# 命令失败、变量未定义或管道中任一命令失败时终止流程。
set -euo pipefail
# 以脚本位置定位工程根目录，因此可从任意当前目录调用。
work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
src="$work/kernels/pre_split_mixes"
out="$work/outputs/pre_split_mixes"
# Buddy 提供方言转换、IR 翻译和代码生成驱动。LLVM 提供 Clang、汇编器和反汇编器。
buddy="$work/build/ame-dialect/buddy/bin"
llvm="$work/build/ame-dialect/llvm/bin"
# 复用现有 AME_gem5、它的链接器，以及 Buddy 上游的 gem5 示例。
engine="${AME_ENGINE:-$HOME/AME_gem5}"
example="$work/external/ame-dialect/buddy-mlir/examples/AMEDialect/gem5"
tool="${AME_LINKER_ROOT:-$engine/toolchain/install}"
# 普通运行保存到当前算子的 latest，复跑成功后替换上一次结果。
source "$work/scripts/ame-dialect/run-output.sh"
# 保存编译入口和 C 驱动的源码快照，并记录 AME_gem5 提交。
# 默认编译复用 tile 的版本。基线仍可通过同一工具链和相同输入单独复跑。
case "${AME_KERNEL_VARIANT:-001}" in
    baseline|000) source_mlir="$src/pre_split_mixes.000.mlir" ;;
    best|001) source_mlir="$src/pre_split_mixes.001.mlir" ;;
    candidate) source_mlir="${AME_CANDIDATE_MLIR:?请提供候选 MLIR 路径}" ;;
    *) printf '未知算子版本：%s\n' "$AME_KERNEL_VARIANT" >&2; exit 2 ;;
esac
if [[ ! -f "$source_mlir" || ! -r "$source_mlir" ]]; then
    printf '无法读取 MLIR：%s\n' "$source_mlir" >&2
    exit 2
fi
tokens="${AME_TOKENS:-3}"
profile="${AME_INPUT_PROFILE:-0}"
[[ "$tokens" =~ ^[1-9][0-9]*$ && "$profile" =~ ^[0-6]$ ]] || {
    printf 'Invalid test tokens/profile\n' >&2
    exit 2
}
ame_begin_run "${AME_OUTPUT_ROOT:-$out}"
python3 - "$work/scripts/pre_split_mixes/cases.json" "$run" "$tokens" "$profile" <<'PY_CASE'
import json
import math
from pathlib import Path
import sys

manifest, run = map(Path, sys.argv[1:3])
tokens, profile = map(int, sys.argv[3:])
cases = [case for case in json.loads(manifest.read_text()) if case["profile"] == profile]
case = next((case for case in cases if case["tokens"] == tokens), cases[0] if cases else None)
if case is None:
    raise SystemExit(f"Unknown input profile: {profile}")
defines = []
for field, macro, length in (
    ("mhc_scale", "AME_SCALE_VALUES", 3),
    ("mhc_base", "AME_BASE_VALUES", 24),
):
    values = case[field]
    if len(values) != length or not all(math.isfinite(v) for v in values):
        raise SystemExit(f"Invalid {field}")
    literals = ", ".join(float(v).hex() + "f" for v in values)
    defines.append(f"#define {macro} {{{literals}}}")
(run / "input-values.h").write_text("\n".join(defines) + "\n")
(run / "config.json").write_text(json.dumps({**case, "tokens": tokens}) + "\n")
PY_CASE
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
    -include "$run/input-values.h" -DAME_TOKENS="$tokens" -DAME_INPUT_PROFILE="$profile" \
    -nostdinc -isystem "$("$llvm/clang" -print-resource-dir)/include" -O2 -ffreestanding -fno-builtin -ffp-contract=off -fno-pic -fno-pie \
    "${model_flags[@]}" -c "$run/gem5_driver.c" -o "$run/driver.o"
# 汇编上游的 _start 和本地的输出系统调用封装。这两份汇编负责运行支持。
"$llvm/llvm-mc" -triple=riscv64 -mattr="$features" -target-abi=lp64d \
    -filetype=obj "$example/demo-start.S" -o "$run/start.o"
"$llvm/llvm-mc" -triple=riscv64 -mattr="$features" -target-abi=lp64d \
    -filetype=obj "$src/guest_write.S" -o "$run/guest_write.o"
# 将启动、输出、驱动、算子四个目标文件静态链接成 gem5 加载的 RISC-V ELF。
"$tool/bin/ld.lld" -m elf64lriscv -static -e _start --no-relax \
    "$run/start.o" "$run/guest_write.o" "$run/driver.o" "$kernel_obj" \
    -o "$run/pre_split.elf"
# 先反汇编整个 ELF，再单独摘出 pre_split_mixes 函数，便于找到 Ztt 指令。
"$llvm/llvm-objdump" -d --mattr="$features" "$run/pre_split.elf" > "$run/pre_split.dis"
awk '/^[[:xdigit:]]+ <pre_split_mixes>:/ {p=1; print; next}
     p && /^[[:xdigit:]]+ </ {exit}
     p' "$run/pre_split.dis" > "$run/kernel.dis"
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
    --binary "$run/pre_split.elf" 2>&1 | tee "$run/run.log"
# 在宿主侧读取模拟结果，检查本轮三组输出并导出十六进制位模式与十进制 CSV。
python3 - "$run" <<'PY'
import json
import math
from pathlib import Path
import re
import struct
import sys

run = Path(sys.argv[1])
# 先确认 guest 正常退出，再读取它输出的三组带标签数据。
report = json.loads((run / "m5out/result.json").read_text())
if not report["passed"] or report["guest_exit_code"] != 0:
    raise SystemExit("gem5 guest failed")
log = (run / "run.log").read_text().splitlines()
tokens = json.loads((run / "config.json").read_text())["tokens"]
for name, width in (("pre", 4), ("post", 4), ("comb", 16)):
    prefix = name + ":"
    lines = [line[len(prefix):] for line in log if line.startswith(prefix)]
    words = [line.split(",") for line in lines]
    # 逐组检查行数、列数和每个 FP32 字的十六进制格式。
    if len(words) != tokens or any(len(row) != width for row in words):
        raise SystemExit(f"{name}: incomplete output")
    if any(not re.fullmatch(r"[0-9a-fA-F]{8}", w) for row in words for w in row):
        raise SystemExit(f"{name}: invalid FP32 word")
    # 把 8 位十六进制字按 FP32 位模式解码。驱动预填 NaN，有限值检查可发现未覆盖位置。
    rows = [[struct.unpack(">f", bytes.fromhex(w))[0] for w in row] for row in words]
    if any(not math.isfinite(v) for row in rows for v in row):
        raise SystemExit(f"{name}: non-finite or unwritten output")
    # .hex 保留 guest 输出的 FP32 位模式，.csv 每行对应一个 token。
    (run / f"{name}.hex").write_text("\n".join(lines) + "\n")
    (run / f"{name}.csv").write_text(
        "".join(",".join(format(v, ".9g") for v in row) + "\n" for row in rows))
    print(f"{name}: {tokens} x {width}")
PY
# 所有步骤通过后打印本次结果目录。
printf 'Results: %s\n' "$run"
