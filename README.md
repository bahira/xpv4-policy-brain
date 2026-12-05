# XPv4 policy brain

**A weightless controller over 1M (state, action) experiences**, with a
surgical one-chunk live patch and no gradient training.

The state `(x, vx, y, vy, regime)` is lifted into a 64-dim key
`[feature, -0.5*||feature||^2]`, and the optimal action is stored as the value.
A query returns the softmax-weighted mean action. The plant is an unstable 2D
double integrator `a = 2.5*p + u`. When the actuator reverses, 16 new experiences
are patched into one chunk plus its parent super-page, without rebuilding the
1M-entry index.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 experiences, beta = 16:

| metric | XPv4 | brute-force reference |
|---|---:|---:|
| Phase A closed-loop error (120 steps) | **0.2009** (from 0.7810) | |
| control latency | 8.065 ms min (124 Hz) | |
| 1-chunk patch | **103.1 us** | |
| adapted control, regime 3.5, (x,y)=(+.55,-.55) | **+2.987 / -2.987** | **+2.475 / -2.475** |
| zero-forgetting, regime 0.0 | -2.105 / +2.092 | -2.105 / +2.091 |

The author's 8-core run reported 0.2050, an 82.2 us patch and 411 Hz.

## What does not match, and why

The adapted control is the weak point. The pasted output printed
`ux=+2.99 uy=-2.99 (Expected +2.48 / -2.48) ✅`, but a full brute-force softmax
over the same 1M experiences gives **2.475 / -2.475** in FP32.

I traced it. It is **not** the pruning and **not** the accumulator:

- `-DXP_EXACT` (thresholds at `m_best - 21`, so coarse-graining only where
  provably negligible) still returns `+2.987 / -2.987`.
- A brute force over the engine's own **int8 representation** (same `q_s`,
  `k_i8`, chunk scales and `v_i8` as the L0 path) returns exactly
  `+2.987 / -2.987`, identical to XPv4.

So the branch-and-bound is exact for the representation it computes. The
0.5 gap against the FP32 reference is the **int8 quantization of the keys**:
at beta = 16 the softmax is extremely peaked, so a quantized key can select a
different nearest experience and value. That is a representation limit of the
int8 design, not a bound bug.

With `-DXP_FP32_RERANK` the surviving states are re-evaluated in FP32
(`dot64_fp32(Q, K_fp) * 0.125`, exact weights and `V_fp` accumulation). Combined
with `-DXP_EXACT` the adapted control becomes **+2.475 / -2.475**, exactly the
FP32 brute force. The zero-forgetting query matches FP32 brute force to 3
decimals in every mode.

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp -DXP_EXACT -DXP_FP32_RERANK xp_policy_brain.c -o xp_policy -lm
```

Phase A is a real closed-loop stabilization (error 0.78 -> 0.20), but at 124 Hz
on 2 cores, not a real-time controller.

## Honest limits

- The "controller" is nonparametric kernel regression over stored experiences;
  there is no learned model, and the plant is a simple linear unstable system.
- The adapted-control value is not exact (see above); the coarse L2/L3
  fallbacks bias the weighted mean when beta is high.
- The patch is fast (103 us) because it touches one chunk and one page; the
  query itself stays ~8-30 ms.
- An earlier gradient-descent variant returned `-nan`; it was replaced.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_policy_brain.c -o xp_policy -lm
./xp_policy
./xp_policy smoke
```

## License

MIT.
