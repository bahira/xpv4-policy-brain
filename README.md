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

## What does not match

The adapted control is the weak point. The pasted output printed
`ux=+2.99 uy=-2.99 (Expected +2.48 / -2.48) ✅`, but a full brute-force softmax
over the same 1M experiences gives **2.475 / -2.475**, not 2.99. So the check
mark was wrong: XPv4 overestimates the adapted action by ~0.5 here. The
zero-forgetting query, by contrast, matches brute force to 3 decimals.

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
