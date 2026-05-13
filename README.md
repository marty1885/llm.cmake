# llm.cmake

Run RWKVv7 0.1B in CMake of all languegs. Because the question is always not why, but why not.

Vibe coded.

## Quickstart

```sh
./setup                              # download GGUF, convert, bake (~5 min, 1.3 GB)
./llm "The Eiffel Tower is in" 10    # generate 10 tokens
```

You need `cmake` on `PATH` and Python 3 with `numpy`.

`./setup` is idempotent — re-run anytime, or `./setup --force` to redo
from scratch. To pre-tokenize a different prompt at convert time, pass
`--prompt="..."` (a baked prompt is only required if you want to run
without `-DPROMPT=`; runtime prompts also work).

## What `./setup` does

| Stage     | Output                              | Tool                          |
|-----------|-------------------------------------|-------------------------------|
| download  | `weights/rwkv7-0.1B-world-F16.gguf` | curl/wget from HuggingFace    |
| convert   | `build_real/weights/*.cmake`, `weights.bin` | `tools/convert.py`    |
| lut       | `build_real/lut.cmake`              | `tools/emit_lut.py`           |
| embedding | `build_real/embedding.bin`          | `tools/bake_embedding.py`     |
| tokenizer | `build_real/weights/tokenizer.cmake`| `tools/bake_tokenizer.py`     |

The GGUF source is
`https://huggingface.co/zhiyuan8/RWKV-v7-0.1B-World-v3-GGUF`.

## Running

```sh
./llm "<prompt>" [steps]
```

Env knobs:

- `STEPS=N` - generation steps (default 10).
- `LLM_QUIET=OFF` - verbose per-layer logging.
- `BUILD_ROOT=build_real` - point at an alternate baked directory.
- `CMAKE=/path/to/cmake` - use a specific cmake binary (default: `cmake` on `PATH`).

Expect this to be slow — the forward pass is a CMake script, after all.
That's the demo.

## Layout

```
cmake/         llm.cmake driver + ops.cmake + tokenize.cmake
tools/         convert.py, sim.py (oracle), bake_embedding.py,
               bake_tokenizer.py, emit_lut.py, reference.py
build_real/    setup output (gitignored)
weights/       GGUF + .pth (gitignored)
```

The Python simulator `tools/sim.py` is the bit-exact oracle the CMake
driver is validated against.
