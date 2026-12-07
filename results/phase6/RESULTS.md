# Phase 6 results

3 maps x 20 start-goal pairs per configuration (full benchmark).

Reference (trot policy, 0.5 m/s, safe A* paths): **100% success** (95% CI 94-100%), median mean cross-track 3.1 cm, worst minimum clearance 0.11 m.

| config | runs | success [%] | 95% CI | falls | runs with contact | time per metre [s/m] | mean cross-track [cm] | min clearance (worst) [m] |
|---|---|---|---|---|---|---|---|---|
| trot 0.5 safe | 60 | 100 | 94-100% | 0 | 0 | 3.11 | 3.13 | 0.11 |
| baseline 0.5 safe | 60 | 100 | 94-100% | 0 | 0 | 3.32 | 2.48 | 0.162 |
| trot 0.3 safe | 60 | 100 | 94-100% | 0 | 0 | 5.38 | 3.2 | 0.149 |
| trot 0.8 safe | 60 | 100 | 94-100% | 0 | 0 | 1.99 | 3.51 | 0.097 |
| trot 0.5 shortest | 60 | 100 | 94-100% | 0 | 0 | 3.13 | 3.21 | 0.02 |
| trot 0.5 safe no-lateral | 60 | 100 | 94-100% | 0 | 0 | 3.11 | 4.1 | 0.082 |
