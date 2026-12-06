# Long-rollout stability probe

- Start states: `2020-01-01T00:00:00.000000000`, `2020-04-01T00:00:00.000000000`, `2020-07-01T00:00:00.000000000`, `2020-10-01T00:00:00.000000000`
- Length: 30 days (120 × 6 h steps), four seasons
- Finite values: **True**
- Physically plausible: **False**
- Global t2m range: **-174.1–797.2 K**
- Verdict: finite but physically implausible rollout; the one-step model diverges
- This is a stability diagnostic, not a climate simulation. The model
  has no external forcing, no ocean coupling and no conservation scheme.

## RMSE by variable and lead

| Variable | 1 d U-Net | 1 d persistence | 5 d U-Net | 5 d persistence | 10 d U-Net | 10 d persistence | 30 d U-Net | 30 d persistence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t2m (K) | 1.72 | 1.7 | 5.36 | 2.79 | 13.2 | 3.18 | 73.6 | 4.13 |
| msl (Pa) | 292 | 573 | 1129 | 925 | 2048 | 1004 | 10082 | 1008 |
| u10 (m s-1) | 1.77 | 3.26 | 5.45 | 4.47 | 9.95 | 4.82 | 44.5 | 4.73 |
| v10 (m s-1) | 1.8 | 4.06 | 5.6 | 4.95 | 10 | 5.21 | 48.5 | 5.19 |
| z500 (m2 s-2) | 319 | 578 | 1109 | 1024 | 2015 | 1132 | 12185 | 1163 |
| t850 (K) | 1.83 | 2.67 | 5 | 4.32 | 11.5 | 4.75 | 73.8 | 4.95 |
| tp6 (mm/6h) | 1.06 | 1.65 | 3.21 | 1.75 | 6.84 | 1.8 | 30.7 | 1.88 |

## Global-mean t2m drift

Mean bias (model − ERA5) over the final week, by start:

| Start | t2m bias (K) |
| --- | ---: |
| 2020-01-01T00:00:00.000000000 | +14.66 |
| 2020-04-01T00:00:00.000000000 | +17.19 |
| 2020-07-01T00:00:00.000000000 | +18.41 |
| 2020-10-01T00:00:00.000000000 | +23.72 |

## Reading the result

- finite but physically implausible rollout; the one-step model diverges. A finite 30-day rollout is not evidence of a stable
  climate model. Persistent large biases or growing RMSE after the first week
  are the expected failure modes and are reported rather than hidden.
- The U-Net was trained for one-step prediction; autoregressive error growth
  is not corrected by this diagnostic.
- No claim about El Niño, seasonal forecasts, future warming or extreme
  events is made here.

> Do not use these outputs for alerts, safety decisions or climate policy.
