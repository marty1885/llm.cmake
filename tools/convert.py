#!/usr/bin/env python3
"""
convert.py — GGUF -> fixed-point .cmake emitter for llm.cmake.

Reads an RWKV-v7 GGUF (F16 weights), per-tensor power-of-two int32
quantizes every tensor, and emits:

  weights/weights.bin     packed int32 little-endian
  weights/meta.cmake      hyperparams + per-tensor offset/size/scale
  weights/vocab.cmake     World tokenizer detokenize table
  cmake/lut.cmake         placeholder LUT file (filled in later)
  prompt_tokens.cmake     tokenized prompt as set(PROMPT_IDS ...)

See agents/DESIGN.md before changing the output format.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# GGUF v3 constants
# ---------------------------------------------------------------------------

GGUF_MAGIC = 0x46554747  # 'GGUF' little-endian

# Metadata value types
GT_UINT8, GT_INT8 = 0, 1
GT_UINT16, GT_INT16 = 2, 3
GT_UINT32, GT_INT32 = 4, 5
GT_FLOAT32 = 6
GT_BOOL = 7
GT_STRING = 8
GT_ARRAY = 9
GT_UINT64, GT_INT64 = 10, 11
GT_FLOAT64 = 12

_SCALAR_FMT = {
    GT_UINT8: ("<B", 1),
    GT_INT8: ("<b", 1),
    GT_UINT16: ("<H", 2),
    GT_INT16: ("<h", 2),
    GT_UINT32: ("<I", 4),
    GT_INT32: ("<i", 4),
    GT_FLOAT32: ("<f", 4),
    GT_BOOL: ("<?", 1),
    GT_UINT64: ("<Q", 8),
    GT_INT64: ("<q", 8),
    GT_FLOAT64: ("<d", 8),
}

# ggml tensor types we handle
GGML_F32 = 0
GGML_F16 = 1


# ---------------------------------------------------------------------------
# GGUF reader
# ---------------------------------------------------------------------------


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int  # within the data region


class GGUFReader:
    """Minimal GGUF v3 reader. F16 and F32 tensors only."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._buf = self.path.read_bytes()
        self._pos = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self._parse_header()
        self._parse_metadata()
        self._parse_tensor_infos()
        self._align_to_data()
        self._data_start = self._pos

    # primitive readers
    def _read(self, n: int) -> bytes:
        b = self._buf[self._pos : self._pos + n]
        if len(b) != n:
            raise EOFError(f"unexpected EOF at {self._pos}")
        self._pos += n
        return b

    def _u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def _string(self) -> str:
        n = self._u64()
        return self._read(n).decode("utf-8", errors="replace")

    def _string_bytes(self) -> bytes:
        n = self._u64()
        return self._read(n)

    def _scalar(self, t: int) -> Any:
        fmt, size = _SCALAR_FMT[t]
        return struct.unpack(fmt, self._read(size))[0]

    def _value(self, t: int) -> Any:
        if t == GT_STRING:
            return self._string_bytes()  # keep as bytes for vocab
        if t == GT_ARRAY:
            elem_t = self._u32()
            count = self._u64()
            return [self._value(elem_t) for _ in range(count)]
        if t in _SCALAR_FMT:
            return self._scalar(t)
        raise ValueError(f"unknown gguf value type {t}")

    # header / metadata / tensor info
    def _parse_header(self) -> None:
        magic = self._u32()
        if magic != GGUF_MAGIC:
            raise ValueError(f"bad magic 0x{magic:08x}, not a GGUF file")
        self.version = self._u32()
        if self.version != 3:
            print(
                f"warning: GGUF version is {self.version}, parser tested on v3",
                file=sys.stderr,
            )
        self._tensor_count = self._u64()
        self._kv_count = self._u64()

    def _parse_metadata(self) -> None:
        for _ in range(self._kv_count):
            key = self._string()
            vtype = self._u32()
            self.metadata[key] = self._value(vtype)

    def _parse_tensor_infos(self) -> None:
        for _ in range(self._tensor_count):
            name = self._string()
            n_dim = self._u32()
            dims = tuple(self._u64() for _ in range(n_dim))
            ggml_type = self._u32()
            offset = self._u64()
            # GGUF stores shape in reverse of numpy convention
            shape = tuple(reversed(dims))
            self.tensors.append(TensorInfo(name, shape, ggml_type, offset))

    def _align_to_data(self) -> None:
        align = int(self.metadata.get("general.alignment", 32))
        pad = (-self._pos) % align
        self._pos += pad

    # tensor materialization
    def load_tensor(self, info: TensorInfo) -> np.ndarray:
        start = self._data_start + info.offset
        n_elem = int(np.prod(info.shape)) if info.shape else 1
        if info.ggml_type == GGML_F32:
            raw = self._buf[start : start + 4 * n_elem]
            arr = np.frombuffer(raw, dtype="<f4", count=n_elem)
        elif info.ggml_type == GGML_F16:
            raw = self._buf[start : start + 2 * n_elem]
            arr = np.frombuffer(raw, dtype="<f2", count=n_elem).astype(np.float32)
        else:
            raise NotImplementedError(
                f"tensor type {info.ggml_type} not supported (only F32/F16)"
            )
        return arr.reshape(info.shape)


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------

# Headroom: leave 2 bits below int32 max so that small accumulator sums in
# CMake's 64-bit math don't immediately threaten overflow. (CMake math is
# int64, so this is conservative.)
INT32_TARGET_MAX = 1 << 29


@dataclass
class QuantizedTensor:
    name: str
    shape: tuple[int, ...]
    data: np.ndarray  # int32
    scale: int       # power-of-two shift exponent; value = int / 2**scale
    saturated: int   # count of values clipped


def quantize_tensor(name: str, x: np.ndarray) -> QuantizedTensor:
    """Per-tensor power-of-two scale, symmetric, int32 mantissa.

    Picks scale s so that round(max(|x|) * 2**s) ~= INT32_TARGET_MAX.
    Returns int32 values; values that round outside int32 are clipped.
    """
    flat = x.astype(np.float64).ravel()
    max_abs = float(np.max(np.abs(flat))) if flat.size else 0.0
    if max_abs == 0.0:
        return QuantizedTensor(name, x.shape, np.zeros(x.shape, dtype=np.int32), 0, 0)
    # 2**s * max_abs ~= INT32_TARGET_MAX  =>  s = log2(INT32_TARGET_MAX / max_abs)
    s = int(np.floor(np.log2(INT32_TARGET_MAX / max_abs)))
    scaled = np.round(flat * (2.0 ** s))
    sat_mask = (scaled > (2**31 - 1)) | (scaled < -(2**31))
    scaled = np.clip(scaled, -(2**31), 2**31 - 1).astype(np.int32)
    return QuantizedTensor(
        name=name,
        shape=tuple(x.shape),
        data=scaled.reshape(x.shape),
        scale=s,
        saturated=int(sat_mask.sum()),
    )


# ---------------------------------------------------------------------------
# CMake identifier sanitization
# ---------------------------------------------------------------------------


def cmake_ident(name: str) -> str:
    """Turn a GGUF tensor name like 'blk.0.attn_norm.weight' into a CMake-safe
    identifier 'blk_0_attn_norm_weight'."""
    out = []
    for ch in name:
        if ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    # Avoid leading digit
    if s and s[0].isdigit():
        s = "_" + s
    return s


# ---------------------------------------------------------------------------
# Emitters
# ---------------------------------------------------------------------------


def emit_weights_bin(
    quantized: list[QuantizedTensor], out_path: Path
) -> dict[str, tuple[int, int]]:
    """Pack all int32 tensors into one little-endian binary blob.

    Returns {tensor_name: (byte_offset, n_elements)}.
    """
    layout: dict[str, tuple[int, int]] = {}
    byte_off = 0
    with open(out_path, "wb") as f:
        for q in quantized:
            n = int(np.prod(q.shape)) if q.shape else 1
            layout[q.name] = (byte_off, n)
            # Ensure little-endian int32
            arr = np.ascontiguousarray(q.data, dtype="<i4")
            f.write(arr.tobytes())
            byte_off += 4 * n
    return layout


def emit_meta(
    quantized: list[QuantizedTensor],
    layout: dict[str, tuple[int, int]],
    hparams: dict[str, Any],
    out_path: Path,
) -> None:
    lines: list[str] = []
    lines.append("# Generated by tools/convert.py. Do not edit.")
    lines.append("# See agents/DESIGN.md for format rationale.")
    lines.append("")
    lines.append("# --- hyperparameters ---")
    for k, v in hparams.items():
        lines.append(f'set(LLM_{k.upper()} "{v}")')
    lines.append("")
    lines.append("# --- per-tensor layout ---")
    lines.append("# For each tensor T we emit four cache variables:")
    lines.append("#   W_T_OFFSET     byte offset into weights.bin")
    lines.append("#   W_T_NELEM      number of int32 elements")
    lines.append("#   W_T_SCALE      power-of-two scale: real_value = int / 2^scale")
    lines.append('#   W_T_SHAPE      space-separated dims, slowest-varying first')
    lines.append("")
    for q in quantized:
        ident = cmake_ident(q.name)
        off, n = layout[q.name]
        shape_str = " ".join(str(d) for d in q.shape)
        lines.append(f"set(W_{ident}_OFFSET {off})")
        lines.append(f"set(W_{ident}_NELEM  {n})")
        lines.append(f"set(W_{ident}_SCALE  {q.scale})")
        lines.append(f'set(W_{ident}_SHAPE  "{shape_str}")')
    lines.append("")
    lines.append("# --- tensor name index ---")
    lines.append("# All known tensor identifiers, in emission order.")
    idents = " ".join(cmake_ident(q.name) for q in quantized)
    lines.append(f'set(W_ALL_TENSORS "{idents}")')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Vocab + tokenizer
# ---------------------------------------------------------------------------


def _cmake_escape_bytes(b: bytes) -> str:
    """Escape a byte string for a CMake double-quoted set() literal.

    We emit bytes that are CMake-safe (printable ASCII minus a few) as
    themselves, and everything else as a CMake escape sequence \\xNN. CMake
    accepts \\xNN inside quoted arguments (it does not interpret them; the
    backslash is preserved). We instead use a literal representation that
    survives include(): for non-printable / quote / backslash / dollar /
    semicolon, emit \\<char> where appropriate, otherwise \\xNN-style is not
    portable, so use a manual scheme.

    For the MVP we use bracket arguments: each token becomes
        set(VOCAB_${id} [==[<raw bytes>]==])
    Bracket arguments do NOT interpret escapes, so any byte sequence that
    does not contain the closing ]==] is preserved verbatim. We pick a
    bracket length that is guaranteed not to appear in the token.
    """
    return ""  # not used; see emit_vocab below


def emit_vocab(tokens: list[bytes], out_path: Path) -> None:
    """Emit one set(VOCAB_<id> ...) per token using CMake bracket args.

    Bracket arguments are literal; the only forbidden substring is the
    matching closing bracket. We pick the shortest equals-count that does
    not appear in any token.
    """
    # Find a safe bracket length.
    #
    # Stock CMake's bracket-arg scanner looks for the first occurrence of
    # the close marker `]<eq=>]` after the opener. So we must rule out:
    #   (a) the close marker appearing inside any token, AND
    #   (b) any token ENDING with `]<eq=>` — when concatenated with the
    #       trailing `]` from the close, that forms an early `]<eq=>]`.
    # Case (b) is what tripped stock cmake on VOCAB_1692 (token "]=" with
    # eq=1 produced "[=[]=]=]", where the first "]=]" closes early).
    eq = 0
    while True:
        marker = ("]" + ("=" * eq) + "]").encode()
        bad_suffix = ("]" + ("=" * eq)).encode()
        if all(marker not in t for t in tokens) and \
           all(not t.endswith(bad_suffix) for t in tokens):
            break
        eq += 1
    open_b = "[" + ("=" * eq) + "["
    close_b = "]" + ("=" * eq) + "]"
    lines: list[str] = []
    lines.append("# Generated by tools/convert.py. Do not edit.")
    lines.append(f"# World tokenizer detokenize table, {len(tokens)} entries.")
    lines.append(f"# Bracket arg: {open_b}<bytes>{close_b}")
    lines.append("")
    lines.append(f'set(VOCAB_SIZE {len(tokens)})')
    lines.append("")
    # CMake set() reserves these as keywords on the value position. A
    # plain set(VAR CACHE) or set(VAR PARENT_SCOPE) would be parsed as a
    # cache/scope directive rather than a string assignment. string(CONCAT)
    # has no such keyword positions, so we route these specific values
    # through it.
    cmake_set_keywords = {"CACHE", "PARENT_SCOPE", "ENV"}
    for i, tok in enumerate(tokens):
        text = tok.decode("utf-8", errors="replace")
        if text in cmake_set_keywords:
            lines.append(f"string(CONCAT VOCAB_{i} {open_b}{text}{close_b})")
        else:
            lines.append(f"set(VOCAB_{i} {open_b}{text}{close_b})")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tokenize_greedy(text: str, tokens: list[bytes]) -> list[int]:
    """Greedy-longest-match byte-level tokenizer against `tokens`.

    This is the World tokenizer's behaviour: scan the byte stream and at
    each position emit the longest vocab entry that matches. We build a
    trie keyed by byte to make this O(N * max_token_len).
    """
    # Build trie
    trie: dict = {}
    for i, tok in enumerate(tokens):
        node = trie
        for b in tok:
            node = node.setdefault(b, {})
        node[None] = i  # sentinel for "token id ends here"

    data = text.encode("utf-8")
    ids: list[int] = []
    i = 0
    while i < len(data):
        node = trie
        best_id = None
        best_j = i
        j = i
        while j < len(data) and data[j] in node:
            node = node[data[j]]
            j += 1
            if None in node:
                best_id = node[None]
                best_j = j
        if best_id is None:
            # No vocab match for this byte; emit raw-byte token if present
            # (World vocab includes single bytes 0..255), otherwise fall
            # back to the unknown-token id 0.
            raise ValueError(
                f"no vocab match at byte {i} (0x{data[i]:02x}); "
                "vocab missing single-byte tokens?"
            )
        ids.append(best_id)
        i = best_j
    return ids


def emit_prompt_tokens(ids: list[int], out_path: Path) -> None:
    s = " ".join(str(i) for i in ids)
    out_path.write_text(
        "# Generated by tools/convert.py. Do not edit.\n"
        f"# Prompt tokenized to {len(ids)} ids.\n"
        f'set(PROMPT_IDS "{s}")\n'
        f'set(PROMPT_LEN {len(ids)})\n',
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# LUT stub
# ---------------------------------------------------------------------------


def emit_lut_stub(out_path: Path) -> None:
    out_path.write_text(
        "# Generated by tools/convert.py.\n"
        "# Placeholder. Real LUTs are filled in at the simulator stage\n"
        "# once activation scales are pinned down. See agents/DESIGN.md.\n"
        "set(LUT_READY 0)\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Hyperparameter extraction
# ---------------------------------------------------------------------------


def extract_hparams(meta: dict[str, Any]) -> dict[str, Any]:
    """Pull architecture hyperparameters out of GGUF metadata.

    GGUF prefixes architecture-specific keys with the architecture name
    (e.g., "rwkv6.embedding_length"). We don't know the exact prefix for
    v7 ahead of time, so we discover it from "general.architecture" and
    fall back to scanning suffixes.
    """
    arch = meta.get("general.architecture")
    if isinstance(arch, bytes):
        arch = arch.decode("utf-8", errors="replace")
    out: dict[str, Any] = {"arch": arch or "unknown"}

    wanted_suffixes = [
        "context_length",
        "embedding_length",
        "block_count",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_size",
        "rescale_every_n_layers",
        # rwkv7-specific
        "wkv.head_size",
        "attention.layer_norm_epsilon",
        "attention.decay_lora_rank",
        "attention.iclr_lora_rank",
        "attention.value_residual_mix_lora_rank",
        "attention.gate_lora_rank",
    ]
    for suf in wanted_suffixes:
        key_prefixed = f"{arch}.{suf}" if arch else None
        v = None
        if key_prefixed and key_prefixed in meta:
            v = meta[key_prefixed]
        else:
            # fallback: any key ending in .suf
            for k, val in meta.items():
                if k.endswith("." + suf):
                    v = val
                    break
        if v is not None:
            out[suf.replace(".", "_")] = v

    # Canonicalize head_size / head_count. rwkv7 puts head_size under
    # `wkv.head_size`; `attention.head_count` is often 0 in the GGUF, so
    # derive it from embedding_length / head_size when missing.
    head_size = out.get("wkv_head_size") or out.get("attention_head_size")
    if head_size is not None:
        out["head_size"] = int(head_size)
    head_count = out.get("attention_head_count")
    emb = out.get("embedding_length")
    if (not head_count) and emb and head_size:
        head_count = int(emb) // int(head_size)
    if head_count:
        out["head_count"] = int(head_count)
    if "attention_layer_norm_epsilon" in out:
        out["layer_norm_eps"] = float(out["attention_layer_norm_epsilon"])
    return out


def extract_vocab(meta: dict[str, Any]) -> list[bytes]:
    tokens = meta.get("tokenizer.ggml.tokens")
    if tokens is None:
        raise ValueError(
            "GGUF has no tokenizer.ggml.tokens; cannot emit vocab"
        )
    # Tokens come through as a list of bytes (we kept GT_STRING as bytes).
    out: list[bytes] = []
    for t in tokens:
        if isinstance(t, bytes):
            out.append(t)
        elif isinstance(t, str):
            out.append(t.encode("utf-8"))
        else:
            raise TypeError(f"unexpected token type {type(t)}")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> int:
    r = GGUFReader(args.gguf)
    print(f"file:    {args.gguf}")
    print(f"version: {r.version}")
    print(f"tensors: {len(r.tensors)}")
    print(f"kv:      {len(r.metadata)}")
    print()
    print("--- metadata ---")
    for k in sorted(r.metadata.keys()):
        v = r.metadata[k]
        if isinstance(v, list):
            print(f"  {k}: [list, len={len(v)}]")
        elif isinstance(v, bytes):
            preview = v[:40].decode("utf-8", errors="replace")
            print(f"  {k}: bytes({len(v)}) {preview!r}")
        else:
            print(f"  {k}: {v!r}")
    print()
    print("--- tensors ---")
    type_name = {GGML_F32: "F32", GGML_F16: "F16"}
    for t in r.tensors:
        tn = type_name.get(t.ggml_type, f"type{t.ggml_type}")
        print(f"  {t.name:50s} {tn:>4s} {list(t.shape)}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir)
    (out_root / "weights").mkdir(parents=True, exist_ok=True)
    (out_root / "cmake").mkdir(parents=True, exist_ok=True)

    r = GGUFReader(args.gguf)

    hparams = extract_hparams(r.metadata)
    print(f"architecture: {hparams.get('arch')}", file=sys.stderr)
    for k, v in hparams.items():
        if k != "arch":
            print(f"  {k}: {v}", file=sys.stderr)

    # Quantize every tensor
    quantized: list[QuantizedTensor] = []
    total_saturated = 0
    for info in r.tensors:
        x = r.load_tensor(info)
        q = quantize_tensor(info.name, x)
        quantized.append(q)
        total_saturated += q.saturated
        if q.saturated:
            print(
                f"  saturation: {info.name} {q.saturated}/{q.data.size}",
                file=sys.stderr,
            )
    print(
        f"quantized {len(quantized)} tensors, "
        f"{total_saturated} saturated values total",
        file=sys.stderr,
    )

    layout = emit_weights_bin(quantized, out_root / "weights" / "weights.bin")
    emit_meta(quantized, layout, hparams, out_root / "weights" / "meta.cmake")

    tokens = extract_vocab(r.metadata)
    emit_vocab(tokens, out_root / "weights" / "vocab.cmake")
    print(f"vocab: {len(tokens)} tokens", file=sys.stderr)

    if args.prompt:
        ids = tokenize_greedy(args.prompt, tokens)
        emit_prompt_tokens(ids, out_root / "prompt_tokens.cmake")
        print(f"prompt tokenized to {len(ids)} ids", file=sys.stderr)

    emit_lut_stub(out_root / "cmake" / "lut.cmake")

    print(f"done. output in {out_root}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="print GGUF inventory and metadata")
    p_insp.add_argument("gguf", help="path to .gguf file")
    p_insp.set_defaults(func=cmd_inspect)

    p_conv = sub.add_parser("convert", help="emit .cmake files")
    p_conv.add_argument("gguf", help="path to .gguf file")
    p_conv.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent.parent),
        help="repo root (default: parent of tools/)",
    )
    p_conv.add_argument("--prompt", default="", help="prompt to pre-tokenize")
    p_conv.set_defaults(func=cmd_convert)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
