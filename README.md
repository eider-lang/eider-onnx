# eider-onnx

**Run ONNX models from [Eider](https://github.com/eider-lang/eider-lang) programs, with [ONNX Runtime](https://onnxruntime.ai).**

[Changelog](CHANGELOG.md) · [A program that embeds and reranks text](examples/embed/main.ei)

> [!WARNING]
> **Alpha.** The API changes with Eider's minor versions. It has had no outside security audit. It runs on the CPU only, and has been
> tested only on Linux x64 with ONNX Runtime 1.30.0.

- **No ONNX Runtime at build time.** A program opens the shared library when it calls `onnx.load`, and one that never does runs without it.
- **One model, many tasks.** Tasks share the loaded model instead of copying it, and may run it at the same time. It is freed once, when the
  last of them is done.
- **Mistakes are errors.** Shapes, types and sizes are checked before ONNX Runtime sees them, and its own errors come back as a `Result`.
- **No usage data.** Official builds of ONNX Runtime report usage to Microsoft unless told not to. `load` turns that off.

## Get started

You need [Eider](https://github.com/eider-lang/eider-lang#get-started) 0.14, a C compiler, and ONNX Runtime 1.16 or later from
[its releases](https://github.com/microsoft/onnxruntime/releases).

Eider does not compile a package's C code, so build that first, in a checkout of this repository:

```sh
sh scripts/build.sh      # makes target/libeider_onnx.a
```

Then add the package to your project, and tell the linker where that file is:

```sh
eider add onnx --git https://github.com/eider-lang/eider-onnx.git --version 0.14.0
export EIDER_CFLAGS="-L/path/to/eider-onnx/target"
```

## Example

`add.onnx` is in [tests/data](tests/data).

```rust
import onnx

fn main() -> Result[(), String] uses io, fs, ffi {
    onnx.load("libonnxruntime.so.1")?
    let model = onnx.open("tests/data/add.onnx", 1)?          // 1 thread for each run
    let x = onnx.floats(List[1, 2], List[1.0f32, 2.0f32])     // a shape, and the numbers
    let y = onnx.floats(List[1, 2], List[10.0f32, 20.0f32])
    let out = model.run(List[("x", x), ("y", y)], List["sum"])?
    print("{out[0].shape} {out[0].to_floats()}")
    Ok(())
}
```

```text
[1, 2] [11.0, 22.0]
```

`model.ports()` lists a model's inputs and outputs. `model.copy()` is the same model, to give to another task.

[examples/embed](examples/embed/main.ei) does the whole job for text: it turns lines into vectors, or scores them against a question, with
[eider-tokenizer](https://github.com/eider-lang/eider-tokenizer) and models such as `all-MiniLM-L6-v2`.

## Limits

- Tensors of numbers and booleans, and not text, sequences or maps. `floats` and `ints` cover 32-bit floats and 64-bit integers; for other
  types you fill in the bytes yourself.
- No GPU or other execution providers, and no session options but the number of threads.
- ONNX Runtime's Linux builds need glibc, so a program that uses them cannot be a static musl executable.
- A run holds its thread until it is done. Start no more at once than there are cores to spare.

## Development

```sh
ONNXRUNTIME=/path/to/libonnxruntime.so.1 sh scripts/test.sh     # also under ASan, UBSan and TSan
```

## License

Copyright 2026 klxdev. Licensed under the [Apache License, Version 2.0](LICENSE).
The headers in [c/onnxruntime](c/onnxruntime) are ONNX Runtime's, under the [MIT License](c/onnxruntime/LICENSE).
