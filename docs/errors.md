# Errors

Every error is printed on one line, and the compiler exits with code 2:

```
bad.ri:1:9: error[E0101]: unknown character '$'
```

Each phase reports every error it finds before stopping. Each code below is triggered by the
program `tests/diag/<code>.ri`, and `tests/diag/<code>.txt` holds the exact output.

## Lexer

| Code | Error | Example |
|---|---|---|
| E0101 | Unknown character | `let x = 3 $ 4;` |
| E0102 | Unterminated string | `load_mnist_images("data/train);` |
| E0103 | Unterminated block comment | `/* never closed` |
| E0104 | Malformed number | `1.2.3`, `1e`, `3abc` |
| E0105 | The file has no code | an empty file, or one with only comments |
