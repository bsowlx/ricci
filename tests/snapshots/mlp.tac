const H: i32 = 128
const BATCH: i32 = 64
const N_TRAIN: i32 = 60000

fn main() {
  xs = call load_mnist_images "data/train", 60000
  ys = call load_mnist_labels "data/train", 60000
  t1 = call randn 784, 128
  t2 = t1 * 0.05
  t3 = call zeros 128
  t4 = call randn 128, 10
  t5 = t4 * 0.05
  t6 = call zeros 10
  p = Params { w1: t2, b1: t3, w2: t5, b2: t6 }
  step = 0
L1:
  t7 = step < 5000
  if_false t7 goto L2
  t8 = step * 64
  i = t8 % 59936
  t10 = i + 64
  x = xs[i .. t10]
  t11 = i + 64
  y = ys[i .. t11]
  g = grad loss[B=64] p, x, y wrt p
  t12 = p.w1
  t13 = g.w1
  t14 = 0.1 * t13
  t15 = t12 - t14
  p.w1 = t15
  t16 = p.b1
  t17 = g.b1
  t18 = 0.1 * t17
  t19 = t16 - t18
  p.b1 = t19
  t20 = p.w2
  t21 = g.w2
  t22 = 0.1 * t21
  t23 = t20 - t22
  p.w2 = t23
  t24 = p.b2
  t25 = g.b2
  t26 = 0.1 * t25
  t27 = t24 - t26
  p.b2 = t27
  t28 = step % 500
  t29 = t28 == 0
  if_false t29 goto L3
  t30 = call loss[B=64] p, x, y
  call print step, t30
L3:
  step = step + 1
  goto L1
L2:
  return
}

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

fn forward[B=64](p.w1: f32[784, 128], p.b1: f32[128], p.w2: f32[128, 10], p.b2: f32[10], x: f32[64, 784]) -> f32[64, 10] {
  t1 = matmul x, p.w1 : f32[64, 128]
  t2 = add t1, p.b1 : f32[64, 128]
  t3 = const 0.0 : f32
  t4 = maximum t2, t3 : f32[64, 128]
  t5 = matmul t4, p.w2 : f32[64, 10]
  t6 = add t5, p.b2 : f32[64, 10]
  return t6
}
