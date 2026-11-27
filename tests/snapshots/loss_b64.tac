fn loss[B=64](p.w1: f32[784, 128], p.b1: f32[128], p.w2: f32[128, 10], p.b2: f32[10], x: f32[64, 784], y: i32[64]) -> f32 {
  t1 = matmul x, p.w1 : f32[64, 128]
  t2 = add t1, p.b1 : f32[64, 128]
  t3 = const 0.0 : f32
  t4 = maximum t2, t3 : f32[64, 128]
  t5 = matmul t4, p.w2 : f32[64, 10]
  t6 = add t5, p.b2 : f32[64, 10]
  t7 = max t6, axis 1 : f32[64]
  t8 = reshape t7 : f32[64, 1]
  t9 = sub t6, t8 : f32[64, 10]
  t10 = exp t9 : f32[64, 10]
  t11 = sum t10, axis 1 : f32[64]
  t12 = reshape t11 : f32[64, 1]
  t13 = log t12 : f32[64, 1]
  t14 = sub t9, t13 : f32[64, 10]
  t15 = one_hot y, 10 : f32[64, 10]
  t16 = mul t14, t15 : f32[64, 10]
  t17 = sum t16, axis 1 : f32[64]
  t18 = sum t17 : f32
  t19 = const 64.0 : f32
  t20 = div t18, t19 : f32
  t21 = neg t20 : f32
  return t21
}
