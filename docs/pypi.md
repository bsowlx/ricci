# Ricci

**A tensor language where shape bugs are compile errors, and kernels go straight to NVIDIA PTX.**
No LLVM, no nvcc: the compiler writes GPU assembly itself and loads it through the CUDA driver.

```sh
pip install ricci
```

Save this as `model.ri`:

```rust
fn softmax_rows<N, D>(x: f32[N, D]) -> f32[N, D] {
    let e = exp(x - max(x, axis: 1, keep: true));
    e / sum(e, axis: 1, keep: true)
}

fn main() {
    let x = randn(4, 10);
    print(softmax_rows(x));
}
```

Then run the compiler up to any phase:

```sh
ricci --phase lex model.ri     # tokens
ricci --phase parse model.ri   # the parse tree, then the AST
ricci --phase sema model.ri    # the symbol table, with checked shapes
ricci --phase ir model.ri      # three-address code, one copy per shape: softmax_rows[N=4, D=10]
ricci --phase ptx model.ri     # the NVIDIA PTX the program needs
ricci --phase run model.ri     # run it on NumPy
ricci --phase gpu model.ri     # run it with every tensor step on Ricci's own kernels
ricci doctor                   # check the NVIDIA driver and GPU
```

Get a dimension wrong and the program never starts:

```
bad.ri:2:13: error[E0403]: matmul inner dimensions differ: 784 vs 10
```

Errors print one per line and exit with code 2. Every error code is listed in
[docs/errors.md](https://github.com/bsowlx/ricci/blob/main/docs/errors.md).

The front end and both IRs need only Python 3.10+. Running programs needs NumPy, which installs
with the package, and `gpu` needs an NVIDIA GPU.

Source, spec and design: [github.com/bsowlx/ricci](https://github.com/bsowlx/ricci).

Named after Gregorio Ricci-Curbastro, who created tensor calculus.
