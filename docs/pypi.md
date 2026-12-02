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

The CLI runs the compiler up to a phase and prints that phase's output.

```sh
ricci --phase lex examples/softmax.ri     # tokens
ricci --phase parse examples/softmax.ri   # the AST
ricci --phase sema examples/softmax.ri    # the symbol table, with checked shapes
ricci --phase ir examples/softmax.ri      # three-address code
ricci --phase ptx examples/softmax.ri     # NVIDIA PTX
ricci --phase run examples/softmax.ri     # run main on the NumPy reference backend
ricci --phase gpu examples/softmax.ri     # the same, with tensor functions on our PTX kernels
ricci doctor
```

Errors go to standard error, one per line, and the exit code is 2.
