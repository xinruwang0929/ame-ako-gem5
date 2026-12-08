"""Build the archived AME kernels with the selected input bytes and profile them."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TENSORS = {
    "pre_split_mixes": {"input_mixes", "mhc_scale", "mhc_base"},
    "pre_big_fuse": {
        "gemm_out_mul", "gemm_out_sqrsum", "mhc_scale", "mhc_base", "residual"
    },
}


def write_header(case, header):
    directory = HERE / "inputs" / case["op"] / case["name"]
    manifest = json.loads((directory / "manifest.json").read_text())
    if any(manifest.get(key) != value for key, value in case.items()):
        raise ValueError(f"Manifest differs from case definition: {directory}")
    if manifest["byte_order"] != "little" or manifest["layout"] != "C":
        raise ValueError(f"Unsupported tensor layout: {directory}")
    if set(manifest["tensors"]) != TENSORS[case["op"]]:
        raise ValueError(f"Unexpected tensors: {directory}")

    lines = ["#define AME_MODEL_INPUTS 1"]
    # Encodings from gem5's RISC-V m5op.S and generic m5ops.h.
    for name, opcode in (("BEGIN", 0x5A), ("END", 0x5B)):
        asm = f"li a0, 0\nli a1, 0\n.word {0x7B | (opcode << 25):#x}"
        lines.append(f'#define AME_WORK_{name}() __asm__ volatile ({json.dumps(asm)} ::: "a0", "a1", "memory")')
    for name, meta in manifest["tensors"].items():
        path = directory / (name + ".bin")
        data = path.read_bytes()
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"Input integrity check failed: {path}")
        symbol = "ame_input_" + name
        # pre_big_fuse reads the embedded BF16 residual directly, as halfwords.
        alignment = '.balign 2\n' if case["op"] == "pre_big_fuse" and name == "residual" else ''
        assembly = (
            f'.pushsection .rodata\n{alignment}.globl {symbol}\n{symbol}:\n'
            f'.incbin {json.dumps(str(path), ensure_ascii=False)}\n.popsection\n'
        )
        lines.append(f"__asm__({json.dumps(assembly, ensure_ascii=False)});")
        lines.append(f"extern const unsigned char {symbol}[{len(data)}];")
    lines.append(
        "#define AME_COPY(dst, src) do { "
        '_Static_assert(sizeof(dst) == sizeof(ame_input_##src), "input size mismatch"); '
        "unsigned char *bytes = (unsigned char *)&(dst); "
        "for (__SIZE_TYPE__ i = 0; i < sizeof(dst); ++i) bytes[i] = ame_input_##src[i]; "
        "} while (0)"
    )
    header.write_text("\n".join(lines) + "\n", encoding="utf-8")


def extend_best_sinkhorn(source, repeat):
    # The archived best unrolls the nine row/column pairs after the first round.
    if repeat == 10:
        return source
    if repeat < 10:
        raise ValueError("The best variant requires at least ten Sinkhorn rounds")
    match = re.search(r"(?ms)^ +%u_9r = .*?^ +%out_9c = [^\n]+\n", source)
    if not match:
        raise ValueError("Cannot locate the last unrolled Sinkhorn pair")
    pairs = []
    for index in range(10, repeat):
        pair = re.sub(r"_9([rc])\b", rf"_{index}\1", match[0])
        pairs.append(pair.replace("%out_8c", f"%out_{index - 1}c"))
    tail = source[match.end():].replace("%out_9c", f"%out_{repeat - 1}c")
    return source[:match.end()] + "".join(pairs) + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--op", choices=sorted(TENSORS))
    parser.add_argument("--case", help="Exact case name")
    parser.add_argument("--variant", default="001",
                        help="baseline, best, or an existing three-digit version such as 001")
    parser.add_argument("--linker-root", type=Path, default=Path.home() / "AME_gem5/toolchain/install")
    parser.add_argument("--simulator", choices=("timing", "atomic"), default="timing")
    # Opt-in slim mode, passed through to run_profile.py. Default behaviour is unchanged.
    parser.add_argument("--no-trace", action="store_true",
                        help="omit the per-instruction Exec trace (ROI cycles, instructions and checks are kept)")
    # Opt-in build reuse: identical (MLIR, inputs header, compile script, driver, toolchain) -> same ELF.
    parser.add_argument("--reuse-build", action="store_true",
                        help="reuse an existing ELF when the compiled inputs are byte-identical; default always rebuilds")
    args = parser.parse_args()
    cases = [
        case for case in json.loads((HERE / "cases.json").read_text(encoding="utf-8-sig"))
        if (not args.op or case["op"] == args.op) and (not args.case or case["name"] == args.case)
    ]
    if not cases:
        parser.error("No matching cases")
    if not re.fullmatch(r"[0-9]{3}", args.variant) and args.variant not in ("baseline", "best"):
        parser.error("--variant must be baseline, best, or a three-digit version")
    if args.variant not in ("baseline", "best", "000", "001") and not args.op:
        parser.error(f"--variant {args.variant} requires an explicit --op")
    # The selected version has to exist for every op that will run, before any output is created.
    number = {"baseline": "000", "best": "001"}.get(args.variant, args.variant)
    sources = {op: ROOT / "kernels" / op / (op + "." + number + ".mlir")
               for op in sorted({case["op"] for case in cases})}
    for path in sources.values():
        if not path.is_file():
            parser.error(f"Kernel file not found: {path}")
    if number not in ("000", "001"):
        for case in cases:
            if case["op"] == "pre_big_fuse" and case["scalars"]["sinkhorn_repeat"] != 20:
                parser.error(f"pre_big_fuse variant {number} supports exactly 20 Sinkhorn rounds; "
                             f"{case['name']} requests {case['scalars']['sinkhorn_repeat']}")
    engine = ROOT / "references/AME_gem5"
    gem5 = engine / "build/RISCV/gem5.opt"
    for executable in (gem5, args.linker_root / "bin/ld.lld"):
        if not os.access(executable, os.X_OK):
            parser.error(f"Executable required: {executable}")

    if subprocess.run([sys.executable, "-c", "import torch"]).returncode:
        parser.error("MutaKernel requires PyTorch in the Python environment running this script")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runs = []
    for case in cases:
        op = case["op"]
        label = op + "." + case["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", label):
            raise ValueError(f"Invalid case label: {label}")
        compile_root = ROOT / "kernels" / op / "compile" / label
        compile_root.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(prefix=output.name + "-", dir=compile_root))
        header = build / "inputs.h"
        write_header(case, header)
        env = dict(
            os.environ, AME_ENGINE=str(engine), AME_LINKER_ROOT=str(args.linker_root.resolve()),
            AME_KERNEL_VARIANT=args.variant, AME_RUN_SLOT="latest", AME_BUILD_ONLY="1",
            AME_OUTPUT_ROOT=str(build), AME_MODEL_HEADER=str(header), AME_INPUT_PROFILE="0",
            BIG_FUSE_PROFILE="0", AME_TOKENS=str(case["tokens"]),
        )
        if op == "pre_split_mixes" and args.variant not in ("baseline", "000"):
            env.update(AME_KERNEL_VARIANT="candidate", AME_CANDIDATE_MLIR=str(sources[op]))
        elf = "pre_split.elf"
        if op == "pre_big_fuse":
            elf = "pre_big_fuse.elf"
            for dimension in ("TOKENS", "SPLITS", "HIDDEN"):
                env["BIG_FUSE_" + dimension] = str(case[dimension.lower()])
            candidate = sources[op]
            if number in ("000", "001"):
                source = candidate.read_text()
                repeat = int(case["scalars"]["sinkhorn_repeat"])
                source, count = re.subn(r"%c10 = arith.constant 10 : index", f"%c10 = arith.constant {repeat} : index", source)
                if count != 1:
                    raise ValueError("Cannot set the archived kernel's Sinkhorn loop bound")
                if number == "001":
                    source = extend_best_sinkhorn(source, repeat)
                candidate = build / (op + ".mlir")
                candidate.write_text(source)
            env.update(AME_KERNEL_VARIANT="candidate", AME_CANDIDATE_MLIR=str(candidate))

        reused = None
        entry = None
        if args.reuse_build:
            # The ELF is a pure function of what is compiled: the exact MLIR, the generated
            # inputs header, the compile script and driver, and the toolchain. Index by all of them.
            key = hashlib.sha256()
            for part in (candidate.read_bytes(), header.read_bytes(),
                         (ROOT / "scripts" / op / "run-ame-dialect.sh").read_bytes(),
                         (ROOT / "kernels" / op / "gem5_driver.c").read_bytes(),
                         f"{engine}|{args.linker_root.resolve()}|{elf}".encode()):
                key.update(len(part).to_bytes(8, "big"))
                key.update(part)
            index = compile_root / "build-index"
            index.mkdir(exist_ok=True)
            entry = index / key.hexdigest()
            if entry.exists():
                previous = Path(entry.read_text(encoding="utf-8").strip())
                # Trust an entry only if its build is still complete and was compiled from this exact source.
                if ((previous / "latest" / elf).is_file() and (previous / "latest" / "00_handwritten.mlir").is_file()
                        and (previous / "latest" / "00_handwritten.mlir").read_bytes() == candidate.read_bytes()):
                    reused = previous

        if reused is None:
            subprocess.run(["bash", str(ROOT / "scripts" / op / "run-ame-dialect.sh")], env=env, check=True)
            if entry is not None:
                # Record the build only after it succeeded, so a failed or rolled-back build is never reused.
                entry.write_text(str(build) + "\n", encoding="utf-8")
        else:
            # Nothing was rebuilt: remove the unused fresh directory so it is not mistaken for a build.
            header.unlink()
            build.rmdir()
            build = reused
        runs.append({
            "name": label, "roi": True, "elf": str(build / "latest" / elf),
            "check": [sys.executable, str(HERE / "check_case.py"), op, case["name"]],
            **({"build_reused": True} if reused is not None else {}),
        })

    manifest = output / "runs.json"
    manifest.write_text(json.dumps(runs, indent=2) + "\n")
    subprocess.run(
        [sys.executable, str(HERE / "run_profile.py"), str(gem5), str(manifest), str(output / "profiles"),
         "--simulator", args.simulator, *(["--no-trace"] if args.no_trace else [])],
        check=True,
    )


if __name__ == "__main__":
    main()
