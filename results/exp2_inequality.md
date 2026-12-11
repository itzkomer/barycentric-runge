**Experiment 2b: Lebesgue's inequality with two-sided bracketing of E_n(f)**

| N | nodes | ||f-I_n f|| | Lambda_n | E_n lower = err/(1+Lambda) | E_n upper = Chebyshev error | (1+Lambda)*E_n upper | inequality holds | err / E_n upper |
|---|---|---|---|---|---|---|---|---|
| 5 | equispaced | 0.4384 | 2.208 | 0.1367 | 0.402 | 1.29 | True | 1.09 |
| 5 | chebyshev | 0.402 | 1.989 | 0.1345 | 0.402 | 1.202 | True | 1 |
| 10 | equispaced | 0.3003 | 17.85 | 0.01593 | 0.2692 | 5.074 | True | 1.116 |
| 10 | chebyshev | 0.2692 | 2.429 | 0.0785 | 0.2692 | 0.923 | True | 1 |
| 20 | equispaced | 8.579 | 5890 | 1.456e-03 | 0.03759 | 221.4 | True | 228.2 |
| 20 | chebyshev | 0.03759 | 2.87 | 9.714e-03 | 0.03759 | 0.1455 | True | 1 |
| 40 | equispaced | 1.447e+04 | 2.422e+09 | 5.973e-06 | 7.070e-04 | 1.712e+06 | True | 2.046e+07 |
| 40 | chebyshev | 7.070e-04 | 3.311 | 1.640e-04 | 7.070e-04 | 3.048e-03 | True | 1 |
