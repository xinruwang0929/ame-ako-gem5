"""Compare one gem5 guest's output against the input-dependent mHC reference."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import struct
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "references/mutakernel-validation"))
from src.validation import OracleConfig, Tolerance, compare_outputs


def sequential_sum(values):
    result = torch.zeros_like(values[0])
    for value in values:
        result = result + value
    return result


def reference(op, inputs, scalars):
    scale = inputs["mhc_scale"].repeat_interleave(torch.tensor([4, 4, 16]))
    if op == "pre_split_mixes":
        affine = inputs["input_mixes"] * scale + inputs["mhc_base"]
    else:
        residual = inputs["residual"].float()
        mean = sequential_sum(inputs["gemm_out_sqrsum"]) / (4 * residual.shape[-1])
        rms = 1 / torch.sqrt(mean + scalars["rms_eps"])
        projection = sequential_sum(inputs["gemm_out_mul"]) * rms[:, None]
        affine = projection * scale + inputs["mhc_base"]
    pre = torch.sigmoid(affine[:, :4]) + scalars["mhc_pre_eps"]
    post = torch.sigmoid(affine[:, 4:8]) * scalars["mhc_post_mult_value"]
    comb = affine[:, 8:]
    if op == "pre_split_mixes":
        return {"pre": pre, "post": post, "comb": comb}

    eps = scalars["mhc_sinkhorn_eps"]
    comb = comb.reshape(-1, 4, 4)
    weights = torch.exp(comb - comb.amax(dim=2, keepdim=True))
    comb = weights / weights.sum(dim=2, keepdim=True) + eps
    comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    for _ in range(scalars["sinkhorn_repeat"] - 1):
        comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    layer = sequential_sum((pre[:, :, None] * residual).unbind(dim=1)).to(torch.bfloat16)
    return {"post_mix": post, "comb_mix": comb.flatten(1), "layer_input": layer}


def read_output(log, name, expected):
    tokens, width = expected.shape
    digits = 4 if expected.dtype == torch.bfloat16 else 8
    prefix = name + ":"
    rows = [line[len(prefix):].split(",") for line in log if line.startswith(prefix)]
    if len(rows) != tokens or any(len(row) != width for row in rows):
        raise ValueError(f"{name}: expected output shape {tokens} x {width}")
    words = [word for row in rows for word in row]
    if any(not re.fullmatch(f"[a-fA-F0-9]{{{digits}}}", word) for word in words):
        raise ValueError(f"{name}: invalid hexadecimal output")
    values = [struct.unpack(">f", bytes.fromhex(word.ljust(8, "0")))[0] for word in words]
    return torch.tensor(values, dtype=expected.dtype).reshape(tokens, width)


def main():
    op, case = sys.argv[1:]
    folder = HERE / "inputs" / op / case
    manifest = json.loads((folder / "manifest.json").read_text())
    dtypes = {"f32": torch.float32, "bf16": torch.bfloat16}
    inputs = {
        name: torch.frombuffer(bytearray((folder / (name + ".bin")).read_bytes()),
                               dtype=dtypes[meta["dtype"]]).reshape(meta["shape"])
        for name, meta in manifest["tensors"].items()
    }
    expected = reference(op, inputs, manifest["scalars"])
    log = Path("run.log").read_text(errors="replace").splitlines()
    actual = {name: read_output(log, name, value) for name, value in expected.items()}
    for name, value in expected.items():
        if not torch.isfinite(value).all() or not torch.isfinite(actual[name]).all():
            raise ValueError(f"{name}: non-finite reference or guest output")
        if value.dtype == torch.bfloat16:
            expected[name] = value.view(torch.int16)
            actual[name] = actual[name].view(torch.int16)
    oracle = OracleConfig(dtype_tolerances={torch.float32: Tolerance(rtol=2e-6, atol=2e-7)},
                          equal_nan=False)
    result = compare_outputs(expected, actual, oracle)
    report = json.dumps(asdict(result), default=str, indent=2)
    Path("mutakernel.json").write_text(report + "\n")
    print(result.status.value)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
