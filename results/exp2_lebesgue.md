**Experiment 2: Lebesgue constants. 'lecture formula' = 2^(n+1)/(e n log n) (equispaced, asymptotic) or (2/pi)log(n+1)+1 (Chebyshev, upper bound)**

| N | degree n | nodes | Lambda_n | |argmax x| | lecture formula | ||f-I_n f||_inf | lower bound on E_n(f) = err/(1+Lambda) |
|---|---|---|---|---|---|---|---|
| 5 | 4 | equispaced | 2.208 | 0.7919 | 2.123 | 0.4384 | 0.1367 |
| 5 | 4 | chebyshev | 1.989 | 1 | 2.025 | 0.402 | 0.1345 |
| 10 | 9 | equispaced | 17.85 | 0.9293 | 19.05 | 0.3003 | 0.01593 |
| 10 | 9 | chebyshev | 2.429 | 1 | 2.466 | 0.2692 | 0.0785 |
| 20 | 19 | equispaced | 5890 | 0.9732 | 6895 | 8.579 | 1.456e-03 |
| 20 | 19 | chebyshev | 2.87 | 1 | 2.907 | 0.03759 | 9.714e-03 |
| 40 | 39 | equispaced | 2.422e+09 | 0.9889 | 2.831e+09 | 1.447e+04 | 5.973e-06 |
| 40 | 39 | chebyshev | 3.311 | 1 | 3.348 | 7.070e-04 | 1.640e-04 |
