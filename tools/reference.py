"""Clean fp32 PyTorch reference for RWKV-v7 0.1B World.

Loads tensors directly from the GGUF file (no separate .pth needed) and runs a
greedy decode. The forward pass mirrors the upstream `rwkv` pip package's
`RWKV_x070` implementation, in pure-Python, fp32, single-token-step form.

Usage:
  python3 tools/reference.py weights/rwkv7-0.1B-world-F16.gguf \
      --prompt "The quick brown fox" --steps 20

Cross-check mode (requires the original .pth):
  python3 tools/reference.py weights/rwkv7-0.1B-world-F16.gguf \
      --prompt "The quick brown fox" --steps 20 \
      --oracle /path/to/RWKV-x070-World-0.1B-v2.8-20241210-ctx4096
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Reuse the GGUF reader from convert.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import GGUFReader, tokenize_greedy, extract_vocab


# --- tensor loading -----------------------------------------------------

# 2D weights that participate in `x @ W` and therefore need a transpose
# (GGUF stores them as (out, in); we want (in, out)).
_MATMUL_2D_SUFFIXES = (
    "time_mix_receptance.weight",
    "time_mix_key.weight",
    "time_mix_value.weight",
    "time_mix_output.weight",
    "time_mix_w1.weight", "time_mix_w2.weight",
    "time_mix_a1.weight", "time_mix_a2.weight",
    "time_mix_v1.weight", "time_mix_v2.weight",
    "time_mix_g1.weight", "time_mix_g2.weight",
    "channel_mix_key.weight",
    "channel_mix_value.weight",
)


def _needs_transpose(name: str) -> bool:
    if name in ("token_embd.weight", "output.weight"):
        return True  # used as x @ W (head) or indexed (emb); transpose for both is consistent — see below
    return any(name.endswith(s) for s in _MATMUL_2D_SUFFIXES)


def load_state(gguf_path: Path):
    r = GGUFReader(gguf_path)
    by_name = {t.name: t for t in r.tensors}

    def get(name):
        info = by_name[name]
        arr = r.load_tensor(info).astype(np.float32, copy=False)
        return torch.from_numpy(arr.copy())

    meta = r.metadata
    arch = meta["general.architecture"].decode() if isinstance(meta["general.architecture"], (bytes, bytearray)) else meta["general.architecture"]
    assert arch == "rwkv7", f"unexpected arch {arch!r}"
    n_layer = meta["rwkv7.block_count"]
    n_embd = meta["rwkv7.embedding_length"]
    head_size = meta["rwkv7.wkv.head_size"]
    n_head = n_embd // head_size
    eps = float(meta["rwkv7.attention.layer_norm_epsilon"])

    z = {}

    # Embedding. Indexed (emb[idx]) — we keep it as (vocab, n_embd).
    # GGUF token_embd is stored [vocab, n_embd] in numpy convention, same as
    # PyTorch — no transpose.
    z["emb.weight"] = get("token_embd.weight")
    # Pre-baked post-embedding LN (token_embd_norm). Bake into the embedding
    # the same way the pip package bakes ln0 into emb.
    pe_w = get("token_embd_norm.weight")
    pe_b = get("token_embd_norm.bias")
    z["emb.weight"] = F.layer_norm(z["emb.weight"], (n_embd,), weight=pe_w, bias=pe_b)

    # Final LN + LM head.
    z["ln_out.weight"] = get("output_norm.weight")
    z["ln_out.bias"] = get("output_norm.bias")
    # `x @ head.weight` — GGUF stores [vocab, n_embd], transpose -> [n_embd, vocab].
    z["head.weight"] = get("output.weight").t().contiguous()

    for i in range(n_layer):
        b = f"blk.{i}."
        att = f"blocks.{i}.att."
        ffn = f"blocks.{i}.ffn."
        bbb = f"blocks.{i}."

        z[bbb + "ln1.weight"] = get(b + "attn_norm.weight")
        z[bbb + "ln1.bias"] = get(b + "attn_norm.bias")
        z[bbb + "ln2.weight"] = get(b + "attn_norm_2.weight")
        z[bbb + "ln2.bias"] = get(b + "attn_norm_2.bias")

        # Lerp_fused [6,1,1,n_embd] -> 6 vectors in order r,w,k,v,a,g.
        lerp = get(b + "time_mix_lerp_fused.weight").reshape(6, n_embd)
        x_r, x_w, x_k, x_v, x_a, x_g = (lerp[j] for j in range(6))
        z[att + "x_r"], z[att + "x_w"] = x_r, x_w
        z[att + "x_k"], z[att + "x_v"] = x_k, x_v
        z[att + "x_a"], z[att + "x_g"] = x_a, x_g

        z[att + "w0"] = get(b + "time_mix_w0.weight")
        z[att + "w1"] = get(b + "time_mix_w1.weight").t().contiguous()
        z[att + "w2"] = get(b + "time_mix_w2.weight").t().contiguous()
        z[att + "a0"] = get(b + "time_mix_a0.weight")
        z[att + "a1"] = get(b + "time_mix_a1.weight").t().contiguous()
        z[att + "a2"] = get(b + "time_mix_a2.weight").t().contiguous()
        # v0/v1/v2 in layer 0 are dummies (the pip package zeros them).
        if i == 0:
            z[att + "v0"] = torch.empty(0)
            z[att + "v1"] = torch.empty(0)
            z[att + "v2"] = torch.empty(0)
        else:
            z[att + "v0"] = get(b + "time_mix_v0.weight")
            z[att + "v1"] = get(b + "time_mix_v1.weight").t().contiguous()
            z[att + "v2"] = get(b + "time_mix_v2.weight").t().contiguous()
        z[att + "g1"] = get(b + "time_mix_g1.weight").t().contiguous()
        z[att + "g2"] = get(b + "time_mix_g2.weight").t().contiguous()

        z[att + "k_k"] = get(b + "time_mix_k_k.weight")
        z[att + "k_a"] = get(b + "time_mix_k_a.weight")
        z[att + "r_k"] = get(b + "time_mix_r_k.weight").flatten()

        z[att + "receptance.weight"] = get(b + "time_mix_receptance.weight").t().contiguous()
        z[att + "key.weight"] = get(b + "time_mix_key.weight").t().contiguous()
        z[att + "value.weight"] = get(b + "time_mix_value.weight").t().contiguous()
        z[att + "output.weight"] = get(b + "time_mix_output.weight").t().contiguous()

        z[att + "ln_x.weight"] = get(b + "time_mix_ln.weight")
        z[att + "ln_x.bias"] = get(b + "time_mix_ln.bias")

        z[ffn + "x_k"] = get(b + "channel_mix_lerp_k.weight")
        z[ffn + "key.weight"] = get(b + "channel_mix_key.weight").t().contiguous()
        z[ffn + "value.weight"] = get(b + "channel_mix_value.weight").t().contiguous()

    cfg = {"n_layer": n_layer, "n_embd": n_embd, "n_head": n_head,
           "head_size": head_size, "eps": eps,
           "vocab_size": int(z["emb.weight"].shape[0])}
    return z, cfg


# --- forward pass -------------------------------------------------------

def zero_state(cfg):
    L, D, H, N = cfg["n_layer"], cfg["n_embd"], cfg["n_head"], cfg["head_size"]
    s = [None] * (3 * L)
    for i in range(L):
        s[3 * i + 0] = torch.zeros(D)
        s[3 * i + 1] = torch.zeros(H, N, N)
        s[3 * i + 2] = torch.zeros(D)
    return s


@torch.no_grad()
def step(idx: int, state, z, cfg):
    """One token step. Mirrors RWKV_x070 forward_one (no DE)."""
    H, N, D = cfg["n_head"], cfg["head_size"], cfg["n_embd"]
    L = cfg["n_layer"]

    x = z["emb.weight"][idx].clone()
    v_first = torch.zeros(D)

    for i in range(L):
        att = f"blocks.{i}.att."
        ffn = f"blocks.{i}.ffn."
        bbb = f"blocks.{i}."

        xx = F.layer_norm(x, (D,), weight=z[bbb + "ln1.weight"], bias=z[bbb + "ln1.bias"])

        # TMix.
        x_prev = state[3 * i + 0]
        wkv = state[3 * i + 1]
        d = x_prev - xx
        xr = xx + d * z[att + "x_r"]
        xw = xx + d * z[att + "x_w"]
        xk = xx + d * z[att + "x_k"]
        xv = xx + d * z[att + "x_v"]
        xa = xx + d * z[att + "x_a"]
        xg = xx + d * z[att + "x_g"]

        r = xr @ z[att + "receptance.weight"]
        w = torch.tanh(xw @ z[att + "w1"]) @ z[att + "w2"]
        k = xk @ z[att + "key.weight"]
        v = xv @ z[att + "value.weight"]
        a = torch.sigmoid(z[att + "a0"] + (xa @ z[att + "a1"]) @ z[att + "a2"])
        g = torch.sigmoid(xg @ z[att + "g1"]) @ z[att + "g2"]

        kk = F.normalize((k * z[att + "k_k"]).view(H, N), dim=-1, p=2.0).view(H * N)
        k = k * (1 + (a - 1) * z[att + "k_a"])
        if i == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(
                z[att + "v0"] + (xv @ z[att + "v1"]) @ z[att + "v2"]
            )
        w = torch.exp(-0.606531 * torch.sigmoid((z[att + "w0"] + w).float()))

        vk = v.view(H, N, 1) @ k.view(H, 1, N)
        ab = (-kk).view(H, N, 1) @ (kk * a).view(H, 1, N)
        wkv = wkv * w.view(H, 1, N) + wkv @ ab + vk
        out_tmix = (wkv @ r.view(H, N, 1)).view(H * N)

        out_tmix = F.group_norm(
            out_tmix.view(1, H * N), num_groups=H,
            weight=z[att + "ln_x.weight"], bias=z[att + "ln_x.bias"], eps=64e-5,
        ).view(H * N)
        bonus = ((r * k * z[att + "r_k"]).view(H, N).sum(dim=-1, keepdim=True)
                 * v.view(H, N)).view(H * N)
        out_tmix = out_tmix + bonus
        tmix = (out_tmix * g) @ z[att + "output.weight"]

        state[3 * i + 0] = xx
        state[3 * i + 1] = wkv
        x = x + tmix

        # CMix.
        xx2 = F.layer_norm(x, (D,), weight=z[bbb + "ln2.weight"], bias=z[bbb + "ln2.bias"])
        cprev = state[3 * i + 2]
        d2 = cprev - xx2
        ck = xx2 + d2 * z[ffn + "x_k"]
        ck = torch.relu(ck @ z[ffn + "key.weight"]) ** 2
        cmix = ck @ z[ffn + "value.weight"]
        state[3 * i + 2] = xx2
        x = x + cmix

    x = F.layer_norm(x, (D,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
    logits = x @ z["head.weight"]
    return logits, state


def greedy(prompt_ids, n_steps, z, cfg, vocab):
    state = zero_state(cfg)
    logits = None
    for t in prompt_ids:
        logits, state = step(int(t), state, z, cfg)
    generated = []
    for _ in range(n_steps):
        nxt = int(torch.argmax(logits).item())
        generated.append(nxt)
        logits, state = step(nxt, state, z, cfg)
    return generated


# --- oracle (pip package) -----------------------------------------------

def run_oracle(model_basename: str, prompt_ids, n_steps):
    os.environ.setdefault("RWKV_V7_ON", "1")
    os.environ.setdefault("RWKV_JIT_ON", "0")
    from rwkv.model import RWKV
    m = RWKV(model=model_basename, strategy="cpu fp32")
    state = None
    out, state = m.forward(prompt_ids, state)
    generated = []
    for _ in range(n_steps):
        nxt = int(torch.argmax(out).item())
        generated.append(nxt)
        out, state = m.forward([nxt], state)
    return generated


# --- main ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--prompt", default="The quick brown fox")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--oracle", default=None,
                    help="basename of original .pth (no extension) to cross-check")
    args = ap.parse_args()

    print(f"loading {args.gguf} ...")
    z, cfg = load_state(Path(args.gguf))
    print(f"cfg: {cfg}")

    r = GGUFReader(Path(args.gguf))
    vocab = extract_vocab(r.metadata)
    prompt_ids = tokenize_greedy(args.prompt, vocab)
    print(f"prompt {args.prompt!r} -> {prompt_ids}")

    out_ids = greedy(prompt_ids, args.steps, z, cfg, vocab)
    text = b"".join(vocab[i] for i in out_ids)
    print(f"ours ids:   {out_ids}")
    try:
        print(f"ours text:  {text.decode('utf-8')!r}")
    except UnicodeDecodeError:
        print(f"ours bytes: {text!r}")

    if args.oracle:
        oracle_ids = run_oracle(args.oracle, prompt_ids, args.steps)
        text_o = b"".join(vocab[i] for i in oracle_ids)
        print(f"oracle ids: {oracle_ids}")
        try:
            print(f"oracle txt: {text_o.decode('utf-8')!r}")
        except UnicodeDecodeError:
            print(f"oracle byt: {text_o!r}")
        if oracle_ids == out_ids:
            print("MATCH ✓")
        else:
            common = sum(1 for a, b in zip(oracle_ids, out_ids) if a == b)
            print(f"MISMATCH — {common}/{len(out_ids)} tokens agree")


if __name__ == "__main__":
    main()
