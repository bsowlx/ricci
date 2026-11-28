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

The CLI checks and runs Ricci source, emits compiler stages, and probes the NVIDIA driver.

```sh
ricci check examples/softmax.ri
ricci run examples/softmax.ri
ricci build --emit=tac examples/softmax.ri
ricci build examples/softmax.ri -o softmax.ptx
ricci doctor
```

`run` uses the NumPy reference backend. `build` emits tokens, parse trees, the AST, symbols,
Tensor IR, Kernel IR, or NVIDIA PTX. Diagnostics go to standard error. Set `NO_COLOR` to
disable terminal colour.
