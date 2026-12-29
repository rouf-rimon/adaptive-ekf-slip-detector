# Adaptive EKF Wheel-Slip Detector

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-only-013243)
![Tests](https://img.shields.io/badge/tests-6%2F6%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-simulation-orange)

**Estimating true vehicle velocity and wheel-slip ratio when the wheel
itself is lying.** An Extended Kalman Filter fuses IMU acceleration, wheel
encoder speed and ground speed — and adapts its own measurement-noise
covariance when the sensors stop agreeing with each other, which is exactly
what happens on ice.

> **Status:** simulation study with a runnable, tested reference
> implementation (`ekf.py`, NumPy only). No vehicle data yet; numbers below
> are simulated and labelled as such. *(An earlier version of this README
> linked a hosted demo that no longer exists — the link has been removed
> rather than left to rot; everything here runs locally.)*

## The problem

Traction control, ABS and odometry all need the slip ratio
`s = (ω·r − v) / v`. The encoder measures `ω·r` precisely — but during slip
that is precisely the wrong quantity. Ground speed (GPS / optical flow) is
unbiased but noisy and slow. The estimator's job is to combine a fast,
sometimes-lying sensor with a slow, honest one, and to *notice* when the
lying starts.

## Approach

```
State        x = [v, s]        true velocity, slip ratio
Predict      v += a_imu · dt   slip as random walk
Measure      z = [v·(1+s), v]  encoder surface speed, ground speed
Jacobian     H = [[1+s, v], [1, 0]]     (analytic — no autodiff)
Adaptation   innovation-based: normalised innovation squared (NIS) is
             monitored; persistently large NIS inflates R (trust the
             measurements less), bounded at 25×, relaxing back to nominal
```

Why adapt R instead of Q? On a low-μ patch two things happen at once: slip
jumps *and* the encoder signal gets rough (wheel hop, vibration). A fixed-R
filter keeps trusting the rough encoder at full weight and chases its noise.
Inflating R is the filter saying "the sensors disagree with physics right
now — lean on the model until they calm down."

## Results (simulated)

30 s scenario at 100 Hz: accelerate, cruise, a 0.40-peak slip event on an
ice patch with degraded encoder noise, a smaller wet-leaves event, brake.

| Filter | Velocity RMSE | Slip RMSE | Peak slip (true 0.40) |
|---|---|---|---|
| Fixed R | 0.142 m/s | 0.0284 | 0.543 |
| **Adaptive R** | **0.140 m/s** | **0.0271** | **0.522** |

The improvement is deliberately reported as what it is: **small**. With a
healthy ground-speed measurement anchoring velocity, R-adaptation is a
refinement, not a rescue. Its value grows when ground speed degrades or
drops out (tunnels, urban canyon) — that scenario is the next experiment,
not a claim made here. Peak-slip overshoot (~0.52 vs 0.40) comes from
encoder noise during the event and is the first thing a slip-rate limiter
or Huber-ised update would address.

## Run it

```bash
python ekf.py                              # benchmark table above
python -m unittest discover -s tests -v    # 6 concept tests
```

The tests assert the behaviours this README claims: convergence, covariance
sanity, R inflation under inconsistent measurements, fixed-R invariance, and
adaptive-not-worse-than-fixed on the benchmark.

## Limitations

- Longitudinal only; no lateral dynamics, load transfer or tyre model
  (Pacejka would be the next fidelity step).
- Slip is a random walk — no μ-estimation or road-surface classification.
- Ground speed assumed always available; dropout handling is future work.
- Gaussian noise throughout; real encoder dropouts are not Gaussian.

## Roadmap

1. Ground-speed dropout scenario — where adaptation should matter most.
2. Huber / innovation-gating update for encoder outliers.
3. Two-wheel (driven + non-driven axle) state extension.
4. Replay against a public vehicle dataset before any hardware claim.

*Part of a flagship electrical-engineering portfolio: embedded systems,
power electronics, automation, robotics and edge AI — simulation first,
measured hardware next, honest numbers throughout.*
