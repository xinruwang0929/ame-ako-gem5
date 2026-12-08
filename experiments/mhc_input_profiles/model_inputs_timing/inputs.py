"""mHC4 forward input builders. BF16 tensors use uint16 storage bits."""
import numpy as np

GROUP = np.repeat([0, 1, 2], [4, 4, 16])
BUCKETS = ("normal", "uniform", "saturation", "zero_sign", "heterogeneous")


def sample(rng, shape, bucket):
    if bucket == "uniform":
        return rng.uniform(-1, 1, shape).astype("<f4")
    return rng.standard_normal(shape, dtype=np.float32)


def bf16(x):
    bits = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")


def decode(bits):
    return (bits.astype("<u4") << 16).view("<f4")


class SplitMixes:
    @staticmethod
    def build_inputs(c):
        rng = np.random.default_rng(c["seed"])
        bucket = c["bucket"]
        n = c["tokens"]
        x = sample(rng, (n, 24), bucket)
        scale = np.ones(3, dtype="<f4")
        bias = rng.uniform(-0.1, 0.1, 24).astype("<f4")
        if bucket == "saturation":
            x[:, ::2] = 32
            x[:, 1::2] = -32
        elif bucket == "zero_sign":
            x[:, ::3] = 0
            x[:, 1::3] = 1
            x[:, 2::3] = -1
            scale[:] = [0, -1, 1]
            bias[:] = 0
        elif bucket == "heterogeneous":
            x = np.sign(x) * np.array([0.01, 1, 100], dtype="<f4")[GROUP]
        return dict(input_mixes=x, mhc_scale=scale, mhc_base=bias)


class BigFuse:
    @staticmethod
    def build_inputs(c):
        rng = np.random.default_rng(c["seed"])
        n, h, s = (c[k] for k in ("tokens", "hidden", "splits"))
        k = 4 * h
        if k % s:
            raise ValueError("splits must divide 4 * hidden for equal contiguous K slices")
        bucket = c["bucket"]
        raw = sample(rng, (n, 4, h), bucket)
        if bucket == "zero_sign":
            raw[::2] = 0
            raw[1::2, ::2] = -1
            raw[1::2, 1::2] = 1
        if bucket == "saturation":
            raw.reshape(n, k)[:, ::2] = 8
            raw.reshape(n, k)[:, 1::2] = -8
        bits = bf16(raw)
        x = decode(bits).reshape(n, s, k // s)
        w = rng.standard_normal((24, s, k // s), dtype=np.float32) * np.float32(1e-4)
        if bucket == "saturation":
            w[:] = x[0] / np.float32(k)
            w[1::2] *= -1
        if bucket == "heterogeneous":
            w *= np.array([0.01, 1, 100], dtype="<f4")[GROUP, None, None]
        mul = np.stack([x[:, i] @ w[:, i].T for i in range(s)])
        sq = np.ascontiguousarray(np.einsum("nsk,nsk->sn", x, x, dtype=np.float64).astype("<f4"))
        np.testing.assert_allclose(sq.sum(0, dtype=np.float64), np.einsum("nsk,nsk->n", x, x, dtype=np.float64), rtol=1e-6)
        scale = np.ones(3, dtype="<f4")
        bias = rng.uniform(-0.1, 0.1, 24).astype("<f4")
        if bucket == "saturation":
            scale[:] = 8
        return dict(gemm_out_mul=mul, gemm_out_sqrsum=sq, mhc_scale=scale, mhc_base=bias, residual=bits)


def validate(c, data):
    n = c["tokens"]
    big = c["op"] == "pre_big_fuse"
    expected = dict(mhc_scale=(3,), mhc_base=(24,))
    if big:
        s, h = c["splits"], c["hidden"]
        expected.update(residual=(n, 4, h), gemm_out_mul=(s, n, 24), gemm_out_sqrsum=(s, n))
    else:
        expected["input_mixes"] = (n, 24)
    if data.keys() != expected.keys():
        raise ValueError("tensor contract mismatch")
    for name, shape in expected.items():
        a = data[name]
        dtype = "<u2" if name == "residual" else "<f4"
        if a.shape != shape or a.dtype != dtype or not np.isfinite(decode(a) if name == "residual" else a).all():
            raise ValueError(f"{name}: invalid shape, dtype or finite range")
    if big:
        energy = data["gemm_out_sqrsum"]
        if np.any(energy < 0):
            raise ValueError("negative squared norm")
        values = decode(data["residual"])
        mixes = data["gemm_out_mul"].sum(0) / np.sqrt(energy.sum(0)[:, None] / (4*h) + c["scalars"]["rms_eps"])
    else:
        values = mixes = data["input_mixes"]
    bucket = c["bucket"]
    logits = mixes * data["mhc_scale"][GROUP] + data["mhc_base"]
    if bucket == "saturation":
        if not (np.all(logits[:, :8:2] > 20) and np.all(logits[:, 1:8:2] < -20)):
            raise ValueError("missing positive/negative saturation")
    if bucket == "heterogeneous":
        rms = [np.sqrt(np.mean(mixes[:, GROUP == g].astype("f8")**2)) for g in range(3)]
        if not (rms[2] > 3*rms[1] > 9*rms[0]):
            raise ValueError("group scales outside target")
    if bucket == "uniform" and np.max(np.abs(values)) > 1:
        raise ValueError("uniform bound exceeded")
    if bucket == "normal" and values.size >= 256 and not (0.7 < values.std() < 1.3):
        raise ValueError("normal standard deviation outside target")
    if bucket == "zero_sign":
        if not (values == 0).any() or ((not big or n > 1) and not (values.min() < 0 < values.max())):
            raise ValueError("missing zero or signed inputs")

