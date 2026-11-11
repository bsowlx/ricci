# Ricci

**Ricci** is a tensor language where shape bugs are compile errors, gradients are a compiler pass, and GPU kernels are emitted straight as NVIDIA PTX, with no LLVM and no nvcc.

It is named after Gregorio Ricci-Curbastro, who invented tensor calculus. Ricci programs end in `.ri`.

```rust
fn forward<B>(p: Params, x: f32[B, 784]) -> f32[B, 10] {
    let h = relu(x @ p.w1 + p.b1);   // shapes are checked at compile time
    h @ p.w2 + p.b2
}
```

## Status

Early development. This first release ships the CUDA driver runtime and one command:

```
pip install ricci
ricci doctor
```

`ricci doctor` finds the NVIDIA driver and lists your GPUs. It reports which PTX versions the driver accepts, then JIT-compiles and runs a small PTX kernel to check that your machine can run Ricci's output. It needs only the NVIDIA driver, not the CUDA toolkit. On machines without an NVIDIA GPU it says so; Ricci will use a CPU reference backend there.

The lexer, parser, shape checker, autodiff and PTX code generator are in progress at [github.com/bsowlx/ricci](https://github.com/bsowlx/ricci).
