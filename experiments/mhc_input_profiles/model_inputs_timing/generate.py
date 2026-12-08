import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from inputs import BigFuse, SplitMixes, BUCKETS, validate

BUILDERS = {"pre_split_mixes": SplitMixes, "pre_big_fuse": BigFuse}


def export(c, root, fmt):
    data = BUILDERS[c["op"]].build_inputs(c)
    validate(c, data)
    parent = root / c["op"]
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / c["name"]
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "input"
        stage.mkdir()
        tensors = {}
        for name, value in data.items():
            a = np.ascontiguousarray(value)
            raw = a.tobytes()
            tensors[name] = dict(shape=a.shape, dtype="bf16" if a.dtype.kind == "u" else "f32",
                                 bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if fmt in ("bin", "both"):
                (stage / (name + ".bin")).write_bytes(raw)
            if fmt in ("c", "both"):
                with (stage / (name + ".h")).open("w", encoding="ascii") as out:
                    ty = "uint16_t" if a.dtype.kind == "u" else "float"
                    out.write(f"#pragma once\n#include <stdint.h>\nstatic const {ty} {name}[] = {{\n")
                    flat = a.ravel()
                    for i in range(0, flat.size, 12):
                        row = flat[i:i+12]
                        literals = [str(int(v)) if ty == "uint16_t" else format(float(v), ".9e")+"f" for v in row]
                        out.write(", ".join(literals) + ",\n")
                    out.write("};\n")
        manifest = dict(**c, tensors=tensors, numpy_version=np.__version__, byte_order="little", layout="C")
        (stage/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(dest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("cases.json"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--op", choices=BUILDERS)
    p.add_argument("--case")
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--format", choices=["bin","c","both"], default="bin")
    args = p.parse_args()
    cases = json.loads(args.config.read_text(encoding="utf-8-sig"))
    selected = [c for c in cases if (not args.op or c["op"] == args.op) and (not args.case or c["name"] == args.case)]
    if not selected:
        p.error("no matching cases")
    for c in selected:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", c["name"]) or c["bucket"] not in BUCKETS or c["tokens"] < 1:
            raise ValueError(c)
        label = f"{args.seed}/{c['op']}/{c['name']}"
        c["seed"] = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
        c["root_seed"] = args.seed
        export(c, args.out, args.format)
        print(c["op"], c["name"])


if __name__ == "__main__":
    main()

