"""Python int32 fixed-point simulator for RWKV-v7 0.1B (milestone 3).

Reads the exact bytes that CMake will read (`weights.bin` + `meta.cmake`)
and runs the forward pass entirely in int32-space:

  - Each weight is (int32 mantissa, power-of-two scale): real = i / 2**s.
  - Activations carry the same (int, scale) pair. Mat-muls accumulate
    into int64 and renormalize to int32 with an adaptive scale.
  - sigmoid / SiLU / "wkv-w" (exp of -0.606531 * sigmoid) / tanh come
    from precomputed LUTs over a clipped fixed-point input domain.
  - LayerNorm rsqrt is Newton iterations in fixed point.

This module is the math oracle for the eventual CMake `-P` port. It is
not concerned with performance; it just must do, in integer math, what
the CMake script will do, so divergences with `reference.py` are
purely-quantization, not implementation.

Usage:
  python3 tools/sim.py build_real --prompt "The Eiffel Tower is in" --steps 20
  python3 tools/sim.py build_real --compare weights/rwkv7-0.1B-world-F16.gguf
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Match convert.py: leave 2 bits of headroom below int32 max.
INT32_TARGET_MAX = 1 << 29
INT32_MAX = (1 << 31) - 1
INT32_MIN = -(1 << 31)


# ---------------------------------------------------------------------------
# Per-op dump (CMake parity harness).
# Set by main() when --dump-op is given. Drives the _maybe_dump_* hooks below.
# ---------------------------------------------------------------------------

_DUMP_STATE: Optional[dict] = None
_CTX_LAYER: Optional[int] = None
_CTX_STEP: Optional[int] = None
_TRACE_X: bool = False


def _maybe_dump_lut(x: "IntArr", y: "IntArr", lut: "LUT") -> None:
    s = _DUMP_STATE
    if s is None or s["op"] != "lut":
        return
    if s["layer"] != _CTX_LAYER or s["step"] != _CTX_STEP:
        return
    if s["which"] != lut.name:
        return
    out = s["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "lut_x.bin").write_bytes(x.data.astype("<i4").tobytes())
    (out / "lut_y.bin").write_bytes(y.data.astype("<i4").tobytes())
    (out / "lut_table.bin").write_bytes(lut.table.astype("<i4").tobytes())
    lines = [
        "# lut dump from sim.py --dump-op lut",
        f'set(DUMP_LAYER {_CTX_LAYER})',
        f'set(DUMP_STEP {_CTX_STEP})',
        f'set(DUMP_WHICH "{lut.name}")',
        f'set(DUMP_S_IN {lut.s_in})',
        f'set(DUMP_S_OUT {lut.s_out})',
        f'set(DUMP_X_MIN_INT {lut.x_min_int})',
        f'set(DUMP_X_MAX_INT {lut.x_max_int})',
        f'set(DUMP_N_BINS {lut.n_bins})',
        f'set(DUMP_X_SCALE {x.scale})',
        f'set(DUMP_X_NELEM {x.data.size})',
        f'set(DUMP_X_SHAPE "{" ".join(str(d) for d in x.shape)}")',
        f'set(DUMP_Y_SCALE {y.scale})',
        f'set(DUMP_Y_NELEM {y.data.size})',
        f'set(DUMP_Y_SHAPE "{" ".join(str(d) for d in y.shape)}")',
    ]
    (out / "lut.cmake").write_text("\n".join(lines) + "\n")
    print(
        f"[dump] lut which={lut.name} L{_CTX_LAYER}S{_CTX_STEP}: "
        f"x.shape={x.shape}@{x.scale} y.shape={y.shape}@{y.scale} "
        f"n_bins={lut.n_bins} -> {out}",
        file=sys.stderr,
    )
    raise SystemExit(0)


def _maybe_dump_matmul(layer: int, step: int, which: str,
                      x: "IntArr", weight_name: str, y: "IntArr") -> None:
    s = _DUMP_STATE
    if s is None or s["op"] != "matmul":
        return
    if s["layer"] != layer or s["step"] != step or s["which"] != which:
        return
    out = s["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "matmul_x.bin").write_bytes(x.data.astype("<i4").tobytes())
    (out / "matmul_y.bin").write_bytes(y.data.astype("<i4").tobytes())
    lines = [
        "# matmul dump from sim.py --dump-op matmul",
        f'set(DUMP_LAYER {layer})',
        f'set(DUMP_STEP {step})',
        f'set(DUMP_WHICH "{which}")',
        f'set(DUMP_WEIGHT_NAME "{weight_name}")',
        f'set(DUMP_X_SCALE {x.scale})',
        f'set(DUMP_X_NELEM {x.data.size})',
        f'set(DUMP_X_SHAPE "{" ".join(str(d) for d in x.shape)}")',
        f'set(DUMP_Y_SCALE {y.scale})',
        f'set(DUMP_Y_NELEM {y.data.size})',
        f'set(DUMP_Y_SHAPE "{" ".join(str(d) for d in y.shape)}")',
    ]
    (out / "matmul.cmake").write_text("\n".join(lines) + "\n")
    print(
        f"[dump] matmul which={which} L{layer}S{step}: weight={weight_name} "
        f"x.shape={x.shape}@{x.scale} y.shape={y.shape}@{y.scale} -> {out}",
        file=sys.stderr,
    )
    # Exit cleanly — only one dump per invocation by design.
    raise SystemExit(0)


def _maybe_dump_wkv(layer: int, step: int, *,
                    wkv_in: "IntArr", w_in: "IntArr", kk_in: "IntArr",
                    a_in: "IntArr", k_in: "IntArr", v_in: "IntArr",
                    r_in: "IntArr",
                    s_vk: int, s_ab_full: int, s_wkv_w: int,
                    sh_w: int, sh_a: int, s_wkv_ab: int,
                    wkv_w_scale: int, wkv_ab_scale: int, vk_scale: int,
                    wkv_w_zero: bool, wkv_ab_zero: bool, vk_zero: bool,
                    s_common: int,
                    new_wkv: "IntArr", out_tmix: "IntArr",
                    H: int, N: int) -> None:
    s = _DUMP_STATE
    if s is None or s["op"] != "wkv":
        return
    if s["layer"] != layer or s["step"] != step:
        return
    out = s["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "wkv_state_in.bin").write_bytes(wkv_in.data.astype("<i4").tobytes())
    (out / "wkv_w.bin").write_bytes(w_in.data.astype("<i4").tobytes())
    (out / "wkv_kk.bin").write_bytes(kk_in.data.astype("<i4").tobytes())
    (out / "wkv_a.bin").write_bytes(a_in.data.astype("<i4").tobytes())
    (out / "wkv_k.bin").write_bytes(k_in.data.astype("<i4").tobytes())
    (out / "wkv_v.bin").write_bytes(v_in.data.astype("<i4").tobytes())
    (out / "wkv_r.bin").write_bytes(r_in.data.astype("<i4").tobytes())
    (out / "wkv_state_out.bin").write_bytes(
        new_wkv.data.astype("<i4").tobytes())
    (out / "wkv_out.bin").write_bytes(out_tmix.data.astype("<i4").tobytes())
    lines = [
        "# wkv dump from sim.py --dump-op wkv",
        f'set(DUMP_LAYER {layer})',
        f'set(DUMP_STEP {step})',
        f'set(DUMP_H {H})',
        f'set(DUMP_N {N})',
        f'set(DUMP_WKV_IN_SCALE {wkv_in.scale})',
        f'set(DUMP_W_SCALE {w_in.scale})',
        f'set(DUMP_KK_SCALE {kk_in.scale})',
        f'set(DUMP_A_SCALE {a_in.scale})',
        f'set(DUMP_K_SCALE {k_in.scale})',
        f'set(DUMP_V_SCALE {v_in.scale})',
        f'set(DUMP_R_SCALE {r_in.scale})',
        f'set(DUMP_S_VK {s_vk})',
        f'set(DUMP_S_AB_FULL {s_ab_full})',
        f'set(DUMP_S_WKV_W {s_wkv_w})',
        f'set(DUMP_SH_W {sh_w})',
        f'set(DUMP_SH_A {sh_a})',
        f'set(DUMP_S_WKV_AB {s_wkv_ab})',
        f'set(DUMP_WKV_W_SCALE {wkv_w_scale})',
        f'set(DUMP_WKV_AB_SCALE {wkv_ab_scale})',
        f'set(DUMP_VK_SCALE {vk_scale})',
        f'set(DUMP_WKV_W_ZERO {int(wkv_w_zero)})',
        f'set(DUMP_WKV_AB_ZERO {int(wkv_ab_zero)})',
        f'set(DUMP_VK_ZERO {int(vk_zero)})',
        f'set(DUMP_S_COMMON {s_common})',
        f'set(DUMP_NEW_WKV_SCALE {new_wkv.scale})',
        f'set(DUMP_OUT_SCALE {out_tmix.scale})',
    ]
    (out / "wkv.cmake").write_text("\n".join(lines) + "\n")
    print(
        f"[dump] wkv L{layer}S{step}: H={H} N={N} "
        f"new_wkv@{new_wkv.scale} out@{out_tmix.scale} -> {out}",
        file=sys.stderr,
    )
    raise SystemExit(0)


def _maybe_dump_layernorm(layer: int, step: int, which: str,
                          x: "IntArr", weight_name: str, bias_name: str,
                          y: "IntArr", eps_real: float) -> None:
    s = _DUMP_STATE
    if s is None or s["op"] != "layernorm":
        return
    if s["layer"] != layer or s["step"] != step or s["which"] != which:
        return
    out = s["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "layernorm_x.bin").write_bytes(x.data.astype("<i4").tobytes())
    (out / "layernorm_y.bin").write_bytes(y.data.astype("<i4").tobytes())

    xi64 = x.data.astype(np.int64)
    n = x.data.size
    mean = int(round(xi64.sum() / n))
    centered = xi64 - mean
    sumsq, extra_shift = _safe_sumsq(centered)
    var_int = sumsq // n
    var_scale = 2 * (x.scale - extra_shift)
    eps_int = _eps_int(eps_real, var_scale)
    rsqrt_int, rsqrt_scale = newton_rsqrt(var_int + eps_int, var_scale)
    eps_num, eps_den = float(eps_real).as_integer_ratio()
    if eps_den & (eps_den - 1):
        raise ValueError(f"eps denominator is not a power of two: {eps_den}")
    eps_den_shift = eps_den.bit_length() - 1

    lines = [
        "# layernorm dump from sim.py --dump-op layernorm",
        f'set(DUMP_LAYER {layer})',
        f'set(DUMP_STEP {step})',
        f'set(DUMP_WHICH "{which}")',
        f'set(DUMP_WEIGHT_NAME "{weight_name}")',
        f'set(DUMP_BIAS_NAME "{bias_name}")',
        f'set(DUMP_X_SCALE {x.scale})',
        f'set(DUMP_X_NELEM {x.data.size})',
        f'set(DUMP_X_SHAPE "{" ".join(str(d) for d in x.shape)}")',
        f'set(DUMP_Y_SCALE {y.scale})',
        f'set(DUMP_Y_NELEM {y.data.size})',
        f'set(DUMP_Y_SHAPE "{" ".join(str(d) for d in y.shape)}")',
        f'set(DUMP_EPS_NUM {eps_num})',
        f'set(DUMP_EPS_DEN_SHIFT {eps_den_shift})',
        f'set(DUMP_MEAN {mean})',
        f'set(DUMP_SUMSQ {sumsq})',
        f'set(DUMP_EXTRA_SHIFT {extra_shift})',
        f'set(DUMP_VAR_INT {var_int})',
        f'set(DUMP_VAR_SCALE {var_scale})',
        f'set(DUMP_EPS_INT {eps_int})',
        f'set(DUMP_RSQRT_INT {rsqrt_int})',
        f'set(DUMP_RSQRT_SCALE {rsqrt_scale})',
    ]
    (out / "layernorm.cmake").write_text("\n".join(lines) + "\n")
    print(
        f"[dump] layernorm which={which} L{layer}S{step}: "
        f"w={weight_name} b={bias_name} x.shape={x.shape}@{x.scale} "
        f"y.shape={y.shape}@{y.scale} -> {out}",
        file=sys.stderr,
    )
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# Integer-tensor type
# ---------------------------------------------------------------------------


class IntArr:
    """(int32 mantissa array, power-of-two scale s).  real = data / 2**s."""

    __slots__ = ("data", "scale")

    def __init__(self, data: np.ndarray, scale: int):
        if data.dtype != np.int32:
            data = data.astype(np.int32)
        self.data = data
        self.scale = int(scale)

    @property
    def shape(self):
        return self.data.shape

    def to_float(self) -> np.ndarray:
        return self.data.astype(np.float64) / float(1 << self.scale)

    def __repr__(self):
        return f"IntArr(shape={self.data.shape}, scale={self.scale})"


def from_float(x: np.ndarray, target_scale: Optional[int] = None) -> IntArr:
    """Quantize a float array to (int32, power-of-two scale).

    If target_scale is None, pick adaptively so |max| ~= INT32_TARGET_MAX.
    """
    flat = np.asarray(x, dtype=np.float64)
    m = float(np.max(np.abs(flat))) if flat.size else 0.0
    if target_scale is None:
        if m == 0.0:
            return IntArr(np.zeros(flat.shape, dtype=np.int32), 0)
        target_scale = int(np.floor(np.log2(INT32_TARGET_MAX / m)))
    scaled = np.round(flat * (1 << target_scale)) if target_scale >= 0 \
        else np.round(flat / (1 << -target_scale))
    scaled = np.clip(scaled, INT32_MIN, INT32_MAX).astype(np.int32)
    return IntArr(scaled, target_scale)


def renorm_int64(data64: np.ndarray, current_scale: int,
                 target_scale: Optional[int] = None) -> IntArr:
    """Take an int64 buffer at `current_scale`, return an int32 IntArr.

    If target_scale is None, pick adaptive so |max| ~ INT32_TARGET_MAX.
    Safe against extreme shifts: never lets a Python big-int leak into
    numpy ops (which would force object dtype and blow memory).
    """
    if data64.dtype != np.int64:
        data64 = data64.astype(np.int64)
    m = int(np.max(np.abs(data64))) if data64.size else 0
    if m == 0:
        return IntArr(np.zeros(data64.shape, dtype=np.int32), current_scale)
    if target_scale is None:
        shift = max(0, int(np.ceil(np.log2((m + 1) / INT32_TARGET_MAX))))
        target_scale = current_scale - shift
    shift = current_scale - target_scale
    if shift > 62:
        # data is below precision of the target representation.
        return IntArr(np.zeros(data64.shape, dtype=np.int32), target_scale)
    if shift > 0:
        bias = np.int64(1) << np.int64(shift - 1)
        # Stay int64 throughout — bias is at most 2^61, safe.
        out = (data64 + np.where(data64 >= 0, bias, -bias)) >> np.int64(shift)
    elif shift < 0:
        nshift = -shift
        if nshift > 62:
            # Result would overflow int64; clip to int32 range.
            return IntArr(
                np.clip(data64, INT32_MIN, INT32_MAX).astype(np.int32) * 0
                + np.where(data64 > 0, INT32_MAX, np.where(data64 < 0, INT32_MIN, 0)).astype(np.int32),
                target_scale,
            )
        out = data64 << np.int64(nshift)
    else:
        out = data64
    out = np.clip(out, INT32_MIN, INT32_MAX).astype(np.int32)
    return IntArr(out, target_scale)


# ---------------------------------------------------------------------------
# Basic ops on IntArr
# ---------------------------------------------------------------------------


def align_pair(a: IntArr, b: IntArr) -> tuple[np.ndarray, np.ndarray, int]:
    """Shift one of (a, b) so both share the higher scale, in int64.

    If the gap is too large for int64, drop the precision of the smaller
    operand to match the larger by right-shifting that one *down* and
    using the smaller scale instead — keeps everything int64-safe.
    """
    s = max(a.scale, b.scale)
    da = s - a.scale
    db = s - b.scale
    if max(da, db) > 30:
        # Pull both down to the lower scale to avoid overflow.
        s = min(a.scale, b.scale)
        da = a.scale - s
        db = b.scale - s
        ai = a.data.astype(np.int64) >> np.int64(min(da, 62))
        bi = b.data.astype(np.int64) >> np.int64(min(db, 62))
        return ai, bi, s
    ai = a.data.astype(np.int64) << np.int64(da)
    bi = b.data.astype(np.int64) << np.int64(db)
    return ai, bi, s


def add(a: IntArr, b: IntArr, target_scale: Optional[int] = None) -> IntArr:
    ai, bi, s = align_pair(a, b)
    return renorm_int64(ai + bi, s, target_scale)


def sub(a: IntArr, b: IntArr, target_scale: Optional[int] = None) -> IntArr:
    ai, bi, s = align_pair(a, b)
    return renorm_int64(ai - bi, s, target_scale)


def mul_elem(a: IntArr, b: IntArr, target_scale: Optional[int] = None) -> IntArr:
    """Broadcasting elementwise multiply."""
    ai = a.data.astype(np.int64)
    bi = b.data.astype(np.int64)
    prod = ai * bi  # numpy broadcasts
    return renorm_int64(prod, a.scale + b.scale, target_scale)


def matmul(a: IntArr, b: IntArr, target_scale: Optional[int] = None) -> IntArr:
    """1D x 2D matmul: a is shape (K,), b is (K, M). Returns shape (M,)."""
    ai = a.data.astype(np.int64)
    bi = b.data.astype(np.int64)
    acc = ai @ bi  # int64 accumulation
    return renorm_int64(acc, a.scale + b.scale, target_scale)


# ---------------------------------------------------------------------------
# meta.cmake parser
# ---------------------------------------------------------------------------


_SET_RE = re.compile(
    r"""set\(\s*(?P<key>\w+)\s+(?:"(?P<qval>[^"]*)"|(?P<bval>[^"\s)]+))\s*\)""",
    re.VERBOSE,
)


def parse_meta(meta_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0]
        m = _SET_RE.search(line)
        if not m:
            continue
        k = m.group("key")
        v = m.group("qval") if m.group("qval") is not None else m.group("bval")
        out[k] = v
    return out


def load_meta(build_root: Path):
    meta = parse_meta(build_root / "weights" / "meta.cmake")
    hp = {
        "arch": meta["LLM_ARCH"],
        "n_embd": int(meta["LLM_EMBEDDING_LENGTH"]),
        "n_layer": int(meta["LLM_BLOCK_COUNT"]),
        "n_ffn": int(meta["LLM_FEED_FORWARD_LENGTH"]),
        "head_size": int(meta["LLM_HEAD_SIZE"]),
        "head_count": int(meta["LLM_HEAD_COUNT"]),
        "eps": float(meta["LLM_LAYER_NORM_EPS"]),
        "decay_lora_rank": int(meta["LLM_ATTENTION_DECAY_LORA_RANK"]),
        "iclr_lora_rank": int(meta["LLM_ATTENTION_ICLR_LORA_RANK"]),
        "v_resid_lora_rank": int(
            meta["LLM_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK"]),
        "gate_lora_rank": int(meta["LLM_ATTENTION_GATE_LORA_RANK"]),
    }
    # Tensor table: name -> (offset, nelem, scale, shape)
    tensors = {}
    for k, v in meta.items():
        if k.startswith("W_") and k.endswith("_OFFSET"):
            base = k[2:-7]
            offset = int(v)
            nelem = int(meta[f"W_{base}_NELEM"])
            scale = int(meta[f"W_{base}_SCALE"])
            shape = tuple(int(x) for x in meta[f"W_{base}_SHAPE"].split())
            tensors[base] = (offset, nelem, scale, shape)
    return hp, tensors


def load_weights(build_root: Path, tensors: dict) -> dict[str, IntArr]:
    raw = (build_root / "weights" / "weights.bin").read_bytes()
    buf = np.frombuffer(raw, dtype="<i4")
    out: dict[str, IntArr] = {}
    for name, (offset, nelem, scale, shape) in tensors.items():
        start = offset // 4
        arr = buf[start:start + nelem].reshape(shape).astype(np.int32)
        out[name] = IntArr(arr, scale)
    return out


# ---------------------------------------------------------------------------
# LUTs
# ---------------------------------------------------------------------------


class LUT:
    """1D LUT over a clipped fixed-point input domain.

    Maps (int x at scale s_in, clamped to [x_min_int, x_max_int]) to
    (int y at scale s_out). Linear-spaced bins.
    """

    def __init__(self, fn, x_min: float, x_max: float, n_bins: int,
                 s_in: int, s_out: int, name: str = ""):
        # Quantize the domain.
        xs = np.linspace(x_min, x_max, n_bins, dtype=np.float64)
        ys = fn(xs)
        y_int = np.round(ys * (1 << s_out)).astype(np.int64)
        y_int = np.clip(y_int, INT32_MIN, INT32_MAX).astype(np.int32)
        self.table = y_int
        self.s_in = s_in
        self.s_out = s_out
        self.x_min_int = int(round(x_min * (1 << s_in)))
        self.x_max_int = int(round(x_max * (1 << s_in)))
        self.n_bins = n_bins
        self.name = name

    def lookup(self, x: IntArr) -> IntArr:
        # Bring x to s_in.
        shift = self.s_in - x.scale
        if shift >= 0:
            xi = x.data.astype(np.int64) << shift
        else:
            xi = x.data.astype(np.int64) >> (-shift)
        xi = np.clip(xi, self.x_min_int, self.x_max_int)
        # Linear interp in index space: idx_f = (xi - x_min_int) * (n_bins - 1)
        #                                       / (x_max_int - x_min_int)
        # Use integer step.
        span = self.x_max_int - self.x_min_int
        idx_num = (xi - self.x_min_int) * (self.n_bins - 1)
        idx = idx_num // span
        idx = np.clip(idx, 0, self.n_bins - 1).astype(np.int64)
        y = self.table[idx]
        out = IntArr(y.astype(np.int32), self.s_out)
        _maybe_dump_lut(x, out, self)
        return out


def build_luts():
    luts = {}
    # Activation input domain — most tensors after LN are O(1), but some go
    # bigger; use [-12, 12] to be safe. 4096 bins.
    N = 4096
    luts["sigmoid"] = LUT(
        lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))),
        -12.0, 12.0, N, s_in=24, s_out=30, name="sigmoid",
    )
    # tanh: used inside w-projection: tanh(xw @ w1).
    luts["tanh"] = LUT(
        np.tanh, -8.0, 8.0, N, s_in=25, s_out=30, name="tanh",
    )
    # Combined: w = exp(-0.606531 * sigmoid(z)). z is unbounded; the sigmoid
    # clamps the inner result to (0, 1), so w is in (0.545, 1).
    def wkv_w(z):
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        return np.exp(-0.606531 * s)
    luts["wkv_w"] = LUT(wkv_w, -12.0, 12.0, N, s_in=24, s_out=30, name="wkv_w")
    return luts


# ---------------------------------------------------------------------------
# LayerNorm / GroupNorm in fixed point
# ---------------------------------------------------------------------------


def _eps_int(eps_real: float, scale: int) -> int:
    """Quantize a small float to int at the given scale without float overflow."""
    if scale <= 50:
        return int(round(eps_real * (1 << scale)))
    return int(round(eps_real * (1 << 50))) << (scale - 50)


def newton_rsqrt(var_int: int, var_scale: int, iters: int = 8) -> tuple[int, int]:
    """Compute 1/sqrt(var) where var = var_int / 2**var_scale, in pure int math.

    Returns (y_int, y_scale) for 1/sqrt(var). The CMake port will mirror this
    exactly: only signed 64-bit int operations (the math(EXPR) budget).

    Strategy:
      1. Normalize var into [1/2, 2) at FRAC=28 fixed-point bits by a power-
         of-four scaling — pull out an even shift `2e` so the *result* can
         be re-scaled by 2^e at the end.
      2. Newton iterate y_{n+1} = y_n*(3 - v*y_n^2)/2 in FRAC-bit fixed point.
         With FRAC=28: y < 2^29, y^2 fits in 2^58; v*y2 fits in 2^60;
         y*(3-vy2) fits in 2^59. All safely under int64 (2^62).
      3. y at FRAC bits represents rsqrt(var * 4^e); to recover rsqrt(var)
         we multiply by 2^e: (y_int, y_scale) = (y, FRAC - e).
    """
    if var_int <= 0:
        return 0, 0
    FRAC = 28
    ONE = 1 << FRAC
    # Normalize: pick integer e so var * 4^e lands in [1/2, 2) at FRAC bits.
    # var_fp = var_int << (FRAC - var_scale + 2e); we want bit_length(var_fp)
    # ∈ {FRAC, FRAC+1}. Solve total_shift = FRAC - bl + b for b ∈ {0,1};
    # pick b so that (var_scale - bl + b) is even (since 2e must be integer).
    bl = var_int.bit_length()
    parity = (var_scale - bl) & 1
    b = parity  # 1 if var_scale-bl is odd → bump to make it even
    total_shift = FRAC - bl + b
    if total_shift >= 0:
        var_fp = var_int << total_shift
    else:
        var_fp = var_int >> (-total_shift)
    if var_fp == 0:
        return 0, 0
    two_e = var_scale - bl + b
    e = two_e >> 1  # exact, since two_e is even by construction
    # Newton starting from y = 1.0 (good for var ∈ [1/2, 2)).
    y = ONE
    for _ in range(iters):
        y2 = (y * y) >> FRAC
        vy2 = (var_fp * y2) >> FRAC
        three_minus = (3 * ONE) - vy2
        y = (y * three_minus) >> (FRAC + 1)
    # rsqrt(var_real) = y / 2^(FRAC - e)
    return int(y), FRAC - e


def _safe_sumsq(x: np.ndarray) -> tuple[int, int]:
    """Compute sum(x*x) safely: returns (value, extra_right_shift_applied).

    Down-shifts x so x*x is well under int64 max and the sum stays int64.
    """
    if x.size == 0:
        return 0, 0
    m = int(np.max(np.abs(x))) or 1
    # Target: |x| < 2^25 so x*x < 2^50, sum_N < N * 2^50; N up to 4096 → 2^62.
    shift = max(0, m.bit_length() - 25)
    if shift:
        xs = (x >> np.int64(shift)).astype(np.int64)
    else:
        xs = x.astype(np.int64)
    return int((xs * xs).sum()), shift


def layernorm(x: IntArr, w: IntArr, b: IntArr, eps_real: float = 1e-5) -> IntArr:
    """LN over the last (only) axis."""
    n = x.data.size
    xi64 = x.data.astype(np.int64)
    s = x.scale
    mean = int(round(xi64.sum() / n))  # int at scale s
    centered = xi64 - mean
    sumsq, extra_shift = _safe_sumsq(centered)
    var64 = sumsq // n
    var_scale = 2 * (s - extra_shift)
    eps_int = _eps_int(eps_real, var_scale)
    rsqrt_int, rsqrt_scale = newton_rsqrt(var64 + eps_int, var_scale)
    # normalized = centered * rsqrt; scale = s + rsqrt_scale.
    norm = centered * rsqrt_int
    norm_scale = s + rsqrt_scale
    norm_ia = renorm_int64(norm, norm_scale)
    # scale by w, then add b.
    y = mul_elem(norm_ia, w)
    y = add(y, b)
    return y


def group_norm(x: IntArr, n_groups: int, w: IntArr, b: IntArr,
               eps_real: float = 64e-5) -> IntArr:
    """Per-head (group) norm: x is shape (H*N,), n_groups=H."""
    H = n_groups
    N = x.data.size // H
    xi = x.data.reshape(H, N).astype(np.int64)
    s = x.scale
    out_pieces = []
    for h in range(H):
        v = xi[h]
        mean = int(round(v.sum() / N))
        centered = v - mean
        sumsq, extra_shift = _safe_sumsq(centered)
        var = sumsq // N
        var_scale = 2 * (s - extra_shift)
        eps_int = _eps_int(eps_real, var_scale)
        rsqrt_int, rsqrt_scale = newton_rsqrt(var + eps_int, var_scale)
        norm = centered * rsqrt_int
        norm_scale = s + rsqrt_scale
        out_pieces.append((norm, norm_scale))
    # Bring all groups to a common scale (max), capping shifts.
    common = max(ns for _, ns in out_pieces)
    full = np.zeros((H, N), dtype=np.int64)
    for h, (norm, ns) in enumerate(out_pieces):
        sh = common - ns
        if sh <= 0:
            full[h] = norm
        elif sh > 30:
            full[h] = 0
        else:
            full[h] = norm << np.int64(sh)
    norm_ia = renorm_int64(full.reshape(H * N), common)
    y = mul_elem(norm_ia, w)
    y = add(y, b)
    return y


def l2_normalize_per_head(x: IntArr, H: int) -> IntArr:
    """View x as (H, N), L2-normalize each row, return flat."""
    N = x.data.size // H
    xi = x.data.reshape(H, N).astype(np.int64)
    s = x.scale
    out_pieces = []
    for h in range(H):
        v = xi[h]
        sumsq, extra_shift = _safe_sumsq(v)
        var_scale = 2 * (s - extra_shift)
        eps_int = _eps_int(1e-12, var_scale)
        rsqrt_int, rsqrt_scale = newton_rsqrt(sumsq + eps_int, var_scale)
        normed = v * rsqrt_int
        out_pieces.append((normed, s + rsqrt_scale))
    common = max(ns for _, ns in out_pieces)
    full = np.zeros((H, N), dtype=np.int64)
    for h, (norm, ns) in enumerate(out_pieces):
        sh = common - ns
        if sh <= 0:
            full[h] = norm
        elif sh > 30:
            full[h] = 0
        else:
            full[h] = norm << np.int64(sh)
    return renorm_int64(full.reshape(H * N), common)


def relu_sq(x: IntArr) -> IntArr:
    """relu(x)**2 elementwise; output adaptive scale."""
    xi = x.data.astype(np.int64)
    xi = np.where(xi > 0, xi, 0)
    sq = xi * xi
    return renorm_int64(sq, 2 * x.scale)


# ---------------------------------------------------------------------------
# WKV7 update in int math
# ---------------------------------------------------------------------------


def wkv_update(wkv: IntArr, w: IntArr, kk: IntArr, a: IntArr, k: IntArr, v: IntArr,
               r: IntArr, H: int, N: int) -> tuple[IntArr, IntArr]:
    """One step of generalized delta rule.

      vk = v[:, None] @ k[None, :]                   # (H, N, N)
      ab = (-kk)[:, None] @ (kk * a)[None, :]        # (H, N, N)
      wkv = wkv * w[:, None, :] + wkv @ ab + vk      # (H, N, N)
      out = (wkv @ r[:, :, None]).flatten()          # (H*N,)
    """
    # Reshape per-head.
    vH = v.data.reshape(H, N).astype(np.int64)
    kH = k.data.reshape(H, N).astype(np.int64)
    rH = r.data.reshape(H, N).astype(np.int64)
    wH = w.data.reshape(H, N).astype(np.int64)
    kkH = kk.data.reshape(H, N).astype(np.int64)
    aH = a.data.reshape(H, N).astype(np.int64)
    wkv_data = wkv.data.reshape(H, N, N).astype(np.int64)
    s_wkv = wkv.scale

    # vk[h] = v[h,:,None] * k[h,None,:]  -> scale = v.scale + k.scale
    vk = vH[:, :, None] * kH[:, None, :]
    s_vk = v.scale + k.scale

    # ab[h] = -kk[h,:,None] * (kk*a)[h,None,:]
    # (kk*a) has scale kk.scale + a.scale
    kk_a = kkH * aH  # scale kk.scale + a.scale
    s_kk_a = kk.scale + a.scale
    ab_full = (-kkH[:, :, None]) * kk_a[:, None, :]
    s_ab_full = kk.scale + s_kk_a  # = 2*kk.scale + a.scale

    # wkv * w[h,None,:]  -> scale = s_wkv + w.scale
    wkv_w = wkv_data * wH[:, None, :]
    s_wkv_w = s_wkv + w.scale

    # wkv @ ab: (H, N, N) @ (H, N, N) per head -> (H, N, N).
    # The inner sum has N=64 terms, so per-element |product| must stay below
    # 2^57 to keep the int64 accumulator safe. Pre-shift each operand so its
    # max magnitude fits in ~2^27 bits.
    def _bound(arr_i64, target_bits=27):
        m = int(np.max(np.abs(arr_i64))) if arr_i64.size else 0
        sh = max(0, m.bit_length() - target_bits)
        if sh:
            return arr_i64 >> np.int64(sh), sh
        return arr_i64, 0
    wkv_safe, sh_w = _bound(wkv_data)
    ab_safe, sh_a = _bound(ab_full)
    wkv_ab = np.einsum("hij,hjk->hik", wkv_safe, ab_safe)
    s_wkv_ab = (s_wkv - sh_w) + (s_ab_full - sh_a)

    # Pre-renormalize each term to a moderate scale, then align cheaply.
    wkv_w_ia = renorm_int64(wkv_w, s_wkv_w)
    wkv_ab_ia = renorm_int64(wkv_ab.reshape(H, N, N), s_wkv_ab)
    vk_ia = renorm_int64(vk, s_vk)
    # A zero-magnitude operand keeps its (potentially huge) input scale from
    # renorm_int64 — exclude those when choosing the alignment target, or a
    # non-zero operand gets shifted out of int32 range when lifted.
    wkv_w_zero = int(np.max(np.abs(wkv_w_ia.data))) == 0
    wkv_ab_zero = int(np.max(np.abs(wkv_ab_ia.data))) == 0
    vk_zero = int(np.max(np.abs(vk_ia.data))) == 0
    nonzero = [ia for ia, z in
               ((wkv_w_ia, wkv_w_zero), (wkv_ab_ia, wkv_ab_zero),
                (vk_ia, vk_zero)) if not z]
    s_common = max(ia.scale for ia in nonzero) if nonzero else vk_ia.scale
    def lift(ia):
        d = ia.data.astype(np.int64)
        sh = s_common - ia.scale
        if sh <= 0:
            return d
        if sh > 30:
            return np.zeros_like(d)
        return d << np.int64(sh)
    total = lift(wkv_w_ia) + lift(wkv_ab_ia) + lift(vk_ia)

    new_wkv_ia = renorm_int64(total.reshape(H, N, N), s_common)

    # out = sum_j wkv[h,i,j] * r[h,j]  -> (H, N), scale = new_wkv.scale + r.scale
    out = np.einsum("hij,hj->hi", new_wkv_ia.data.astype(np.int64), rH)
    out_ia = renorm_int64(out.reshape(H * N), new_wkv_ia.scale + r.scale)
    _maybe_dump_wkv(
        _CTX_LAYER if _CTX_LAYER is not None else 0,
        _CTX_STEP if _CTX_STEP is not None else 0,
        wkv_in=wkv, w_in=w, kk_in=kk, a_in=a, k_in=k, v_in=v, r_in=r,
        s_vk=s_vk, s_ab_full=s_ab_full, s_wkv_w=s_wkv_w,
        sh_w=sh_w, sh_a=sh_a, s_wkv_ab=s_wkv_ab,
        wkv_w_scale=wkv_w_ia.scale, wkv_ab_scale=wkv_ab_ia.scale,
        vk_scale=vk_ia.scale,
        wkv_w_zero=wkv_w_zero, wkv_ab_zero=wkv_ab_zero, vk_zero=vk_zero,
        s_common=s_common,
        new_wkv=new_wkv_ia, out_tmix=out_ia, H=H, N=N,
    )
    return new_wkv_ia, out_ia


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------


def zero_state(cfg, n_layer: int):
    H, N, D = cfg["n_head"], cfg["head_size"], cfg["n_embd"]
    state = []
    for _ in range(n_layer):
        state.append([
            IntArr(np.zeros(D, dtype=np.int32), 24),                    # x_prev
            IntArr(np.zeros((H, N, N), dtype=np.int32), 24),            # wkv
            IntArr(np.zeros(D, dtype=np.int32), 24),                    # cmix prev
        ])
    return state


def bake_embedding_ln(emb: IntArr, ln_w: IntArr, ln_b: IntArr) -> IntArr:
    """Apply layer_norm row-by-row to the embedding table once at load."""
    V, D = emb.shape
    out = np.zeros_like(emb.data)
    s_out_all = []
    rows: list[IntArr] = []
    for i in range(V):
        row = IntArr(emb.data[i], emb.scale)
        rows.append(layernorm(row, ln_w, ln_b))
    s_common = max(r.scale for r in rows)
    big = np.zeros((V, D), dtype=np.int64)
    for i, r in enumerate(rows):
        sh = s_common - r.scale
        if sh <= 0:
            big[i] = r.data
        elif sh > 30:
            big[i] = 0
        else:
            big[i] = r.data.astype(np.int64) << np.int64(sh)
    out_ia = renorm_int64(big.reshape(V * D), s_common)
    return out_ia.data.reshape(V, D), out_ia.scale


def forward_step(idx: int, state, W: dict, cfg: dict, luts: dict,
                 emb_int: np.ndarray, emb_scale: int, step: int = 0) -> IntArr:
    """One token step, returns logits as IntArr."""
    H, N, D = cfg["n_head"], cfg["head_size"], cfg["n_embd"]
    L = cfg["n_layer"]
    eps = cfg["eps"]

    x = IntArr(emb_int[idx].copy(), emb_scale)
    if _TRACE_X:
        absum = int(np.abs(x.data.astype(np.int64)).sum())
        print(f"  [chk emb] x_scale={x.scale} sum|x|={absum} "
              f"x[0..3]={int(x.data[0])},{int(x.data[1])},{int(x.data[2])},{int(x.data[3])}",
              file=sys.stderr)
    v_first: Optional[IntArr] = None

    global _CTX_LAYER, _CTX_STEP
    _CTX_STEP = step
    for i in range(L):
        _CTX_LAYER = i
        ln1_w = W[f"blk_{i}_attn_norm_weight"]
        ln1_b = W[f"blk_{i}_attn_norm_bias"]
        ln2_w = W[f"blk_{i}_attn_norm_2_weight"]
        ln2_b = W[f"blk_{i}_attn_norm_2_bias"]

        xx = layernorm(x, ln1_w, ln1_b, eps_real=eps)
        _maybe_dump_layernorm(i, step, "attn1", x,
                              f"blk_{i}_attn_norm_weight",
                              f"blk_{i}_attn_norm_bias", xx, eps)

        # Unpack lerp_fused: shape [6, 1, 1, D] -> 6 vectors r,w,k,v,a,g.
        lerp = W[f"blk_{i}_time_mix_lerp_fused_weight"]
        lerp_arr = lerp.data.reshape(6, D)
        def lerp_vec(j):
            return IntArr(lerp_arr[j], lerp.scale)

        x_prev = state[i][0]
        d = sub(x_prev, xx)
        xr = add(xx, mul_elem(d, lerp_vec(0)))
        xw = add(xx, mul_elem(d, lerp_vec(1)))
        xk = add(xx, mul_elem(d, lerp_vec(2)))
        xv = add(xx, mul_elem(d, lerp_vec(3)))
        xa = add(xx, mul_elem(d, lerp_vec(4)))
        xg = add(xx, mul_elem(d, lerp_vec(5)))

        Wr = W[f"blk_{i}_time_mix_receptance_weight"]
        Wk = W[f"blk_{i}_time_mix_key_weight"]
        Wv = W[f"blk_{i}_time_mix_value_weight"]
        Wo = W[f"blk_{i}_time_mix_output_weight"]
        # GGUF stores (out, in); for x @ W we need (in, out) — transpose.
        r = matmul(xr, IntArr(Wr.data.T.copy(), Wr.scale))
        _maybe_dump_matmul(i, step, "r", xr,
                          f"blk_{i}_time_mix_receptance_weight", r)
        # w = tanh(xw @ w1) @ w2
        w1 = W[f"blk_{i}_time_mix_w1_weight"]
        w2 = W[f"blk_{i}_time_mix_w2_weight"]
        w0 = W[f"blk_{i}_time_mix_w0_weight"]
        a0 = W[f"blk_{i}_time_mix_a0_weight"]
        a1 = W[f"blk_{i}_time_mix_a1_weight"]
        a2 = W[f"blk_{i}_time_mix_a2_weight"]
        g1 = W[f"blk_{i}_time_mix_g1_weight"]
        g2 = W[f"blk_{i}_time_mix_g2_weight"]
        kk_v = W[f"blk_{i}_time_mix_k_k_weight"]
        ka_v = W[f"blk_{i}_time_mix_k_a_weight"]
        rk_v = W[f"blk_{i}_time_mix_r_k_weight"]
        ln_x_w = W[f"blk_{i}_time_mix_ln_weight"]
        ln_x_b = W[f"blk_{i}_time_mix_ln_bias"]

        w_pre = matmul(xw, IntArr(w1.data.T.copy(), w1.scale))
        _maybe_dump_matmul(i, step, "w1", xw, f"blk_{i}_time_mix_w1_weight", w_pre)
        w_tanh = luts["tanh"].lookup(w_pre)
        w_mat = matmul(w_tanh, IntArr(w2.data.T.copy(), w2.scale))
        _maybe_dump_matmul(i, step, "w2", w_tanh, f"blk_{i}_time_mix_w2_weight", w_mat)
        k = matmul(xk, IntArr(Wk.data.T.copy(), Wk.scale))
        _maybe_dump_matmul(i, step, "k", xk, f"blk_{i}_time_mix_key_weight", k)
        v = matmul(xv, IntArr(Wv.data.T.copy(), Wv.scale))
        _maybe_dump_matmul(i, step, "v", xv, f"blk_{i}_time_mix_value_weight", v)
        a_pre = matmul(xa, IntArr(a1.data.T.copy(), a1.scale))
        _maybe_dump_matmul(i, step, "a1", xa, f"blk_{i}_time_mix_a1_weight", a_pre)
        a_pre2 = matmul(a_pre, IntArr(a2.data.T.copy(), a2.scale))
        _maybe_dump_matmul(i, step, "a2", a_pre, f"blk_{i}_time_mix_a2_weight", a_pre2)
        a = luts["sigmoid"].lookup(add(a0, a_pre2))
        g_pre_raw = matmul(xg, IntArr(g1.data.T.copy(), g1.scale))
        _maybe_dump_matmul(i, step, "g1", xg, f"blk_{i}_time_mix_g1_weight", g_pre_raw)
        g_pre = luts["sigmoid"].lookup(g_pre_raw)
        g = matmul(g_pre, IntArr(g2.data.T.copy(), g2.scale))
        _maybe_dump_matmul(i, step, "g2", g_pre, f"blk_{i}_time_mix_g2_weight", g)

        # kk = normalize(k * k_k) per head
        kk = l2_normalize_per_head(mul_elem(k, kk_v), H)
        # k = k * (1 + (a-1) * k_a)
        one = IntArr(np.array([1 << 30], dtype=np.int32), 30)  # 1.0
        a_minus_1 = sub(a, IntArr(np.full_like(a.data, 1 << a.scale), a.scale))
        k = mul_elem(k, add(one, mul_elem(a_minus_1, ka_v)))

        if i == 0:
            v_first = v
        else:
            v0 = W[f"blk_{i}_time_mix_v0_weight"]
            v1 = W[f"blk_{i}_time_mix_v1_weight"]
            v2 = W[f"blk_{i}_time_mix_v2_weight"]
            v_pre = matmul(xv, IntArr(v1.data.T.copy(), v1.scale))
            v_pre2 = matmul(v_pre, IntArr(v2.data.T.copy(), v2.scale))
            gate = luts["sigmoid"].lookup(add(v0, v_pre2))
            # v = v + (v_first - v) * gate
            diff = sub(v_first, v)
            v = add(v, mul_elem(diff, gate))

        # w = exp(-0.606531 * sigmoid(w0 + w_mat))
        w = luts["wkv_w"].lookup(add(w0, w_mat))

        # WKV update.
        wkv_state = state[i][1]
        new_wkv, out_tmix = wkv_update(wkv_state, w, kk, a, k, v, r, H, N)

        # Group norm.
        out_tmix = group_norm(out_tmix, H, ln_x_w, ln_x_b)

        # bonus = ((r*k*r_k).reshape(H,N).sum(-1, keepdim) * v.view(H,N)).flat
        rk_prod = mul_elem(mul_elem(r, k), rk_v)
        rk_prod_h = rk_prod.data.reshape(H, N).astype(np.int64).sum(axis=1)
        s_rk = rk_prod.scale
        # bonus per head, broadcast over N
        bonus_per = rk_prod_h[:, None] * v.data.reshape(H, N).astype(np.int64)
        s_bonus = s_rk + v.scale
        bonus = renorm_int64(bonus_per.reshape(H * N), s_bonus)
        out_tmix = add(out_tmix, bonus)

        # tmix = (out_tmix * g) @ output.weight
        tmix = matmul(mul_elem(out_tmix, g), IntArr(Wo.data.T.copy(), Wo.scale))

        state[i][0] = xx
        state[i][1] = new_wkv
        x = add(x, tmix)

        # CMix.
        xx2 = layernorm(x, ln2_w, ln2_b, eps_real=eps)
        _maybe_dump_layernorm(i, step, "attn2", x,
                              f"blk_{i}_attn_norm_2_weight",
                              f"blk_{i}_attn_norm_2_bias", xx2, eps)
        cprev = state[i][2]
        d2 = sub(cprev, xx2)
        x_k_c = W[f"blk_{i}_channel_mix_lerp_k_weight"]
        ck = add(xx2, mul_elem(d2, x_k_c))
        Wkc = W[f"blk_{i}_channel_mix_key_weight"]
        Wvc = W[f"blk_{i}_channel_mix_value_weight"]
        ck = matmul(ck, IntArr(Wkc.data.T.copy(), Wkc.scale))
        ck = relu_sq(ck)
        cmix = matmul(ck, IntArr(Wvc.data.T.copy(), Wvc.scale))
        state[i][2] = xx2
        x = add(x, cmix)
        if _TRACE_X:
            xs = x.data
            absum = int(np.abs(xs.astype(np.int64)).sum())
            print(f"  [chk L{i}] x_scale={x.scale} sum|x|={absum} "
                  f"x[0..3]={int(xs[0])},{int(xs[1])},{int(xs[2])},{int(xs[3])}",
                  file=sys.stderr)

    # Final LN + LM head.
    out_norm_in = x
    x = layernorm(out_norm_in, W["output_norm_weight"], W["output_norm_bias"], eps_real=eps)
    _maybe_dump_layernorm(-1, step, "output", out_norm_in,
                          "output_norm_weight", "output_norm_bias", x, eps)
    head = W["output_weight"]
    logits = matmul(x, IntArr(head.data.T.copy(), head.scale))
    return logits, state


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------


def greedy(build_root: Path, prompt_ids: list[int], n_steps: int, verbose: bool = False):
    hp, tensors = load_meta(build_root)
    W = load_weights(build_root, tensors)

    n_embd = hp["n_embd"]
    cfg = {
        "n_embd": n_embd,
        "n_layer": hp["n_layer"],
        "n_head": hp["head_count"],
        "head_size": hp["head_size"],
        "eps": hp["eps"],
    }
    if verbose:
        print(f"cfg: {cfg}", file=sys.stderr)

    luts = build_luts()

    # Bake token_embd_norm into the embedding table once.
    emb = W["token_embd_weight"]  # shape (V, D)
    en_w = W["token_embd_norm_weight"]
    en_b = W["token_embd_norm_bias"]
    emb_int, emb_scale = bake_embedding_ln(emb, en_w, en_b)

    state = zero_state(cfg, cfg["n_layer"])
    logits = None
    step = 0
    for t in prompt_ids:
        logits, state = forward_step(int(t), state, W, cfg, luts, emb_int, emb_scale, step=step)
        if verbose:
            top = int(np.argmax(logits.data))
            print(f"  prompt step={step} idx={t} -> argmax {top}", file=sys.stderr)
        step += 1
    generated = []
    for s in range(n_steps):
        nxt = int(np.argmax(logits.data))
        generated.append(nxt)
        logits, state = forward_step(nxt, state, W, cfg, luts, emb_int, emb_scale, step=step)
        if verbose:
            print(f"  gen step={step} -> {nxt}", file=sys.stderr)
        step += 1
    return generated


# Read prompt_ids from prompt_tokens.cmake.
def read_prompt_ids(build_root: Path) -> list[int]:
    text = (build_root / "prompt_tokens.cmake").read_text()
    m = re.search(r'set\(PROMPT_IDS\s+"([^"]*)"\)', text)
    if not m:
        raise ValueError("could not parse prompt_tokens.cmake")
    return [int(x) for x in m.group(1).split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build_root", help="output dir from convert.py (e.g. build_real)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--compare", default=None, help="path to GGUF; also run reference.py and diff")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dump-op", choices=["matmul", "layernorm", "lut", "wkv"], default=None,
                    help="dump a single op's (x, weight-ref, y) for CMake parity harness")
    ap.add_argument("--dump-at", default="L0S0",
                    help="layer/step selector, e.g. L0S0 (default)")
    ap.add_argument("--trace-x", action="store_true",
                    help="print sum|x| and x[0..3] after each layer")
    ap.add_argument("--dump-which", default="w1",
                    help=("which op instance: matmul r,w1,w2,k,v,a1,a2,g1,g2; "
                          "layernorm attn1,attn2,output"))
    args = ap.parse_args()

    build_root = Path(args.build_root)
    global _TRACE_X
    _TRACE_X = bool(args.trace_x)

    if args.dump_op:
        if args.dump_op == "layernorm" and args.dump_which == "w1":
            args.dump_which = "attn1"
        if args.dump_op == "lut" and args.dump_which == "w1":
            args.dump_which = "sigmoid"
        m = re.match(r"^L(-?\d+)S(\d+)$", args.dump_at)
        if not m:
            ap.error(f"--dump-at must look like L0S0, got {args.dump_at!r}")
        global _DUMP_STATE
        _DUMP_STATE = {
            "op": args.dump_op,
            "layer": int(m.group(1)),
            "step": int(m.group(2)),
            "which": args.dump_which,
            "out_dir": build_root / "dumps",
        }
    prompt_ids = read_prompt_ids(build_root)
    print(f"prompt ids: {prompt_ids}", file=sys.stderr)

    sim_ids = greedy(build_root, prompt_ids, args.steps, verbose=args.verbose)
    print(f"sim ids: {sim_ids}")

    if args.compare:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from reference import load_state, greedy as ref_greedy, extract_vocab
        from convert import GGUFReader
        z, cfg = load_state(Path(args.compare))
        r = GGUFReader(Path(args.compare))
        vocab = extract_vocab(r.metadata)
        ref_ids = ref_greedy(prompt_ids, args.steps, z, cfg, vocab)
        print(f"ref ids: {ref_ids}")
        common = sum(1 for a, b in zip(sim_ids, ref_ids) if a == b)
        print(f"{common}/{len(sim_ids)} tokens agree")
        text_sim = b"".join(vocab[i] for i in sim_ids)
        text_ref = b"".join(vocab[i] for i in ref_ids)
        print(f"sim text: {text_sim!r}")
        print(f"ref text: {text_ref!r}")


if __name__ == "__main__":
    main()
