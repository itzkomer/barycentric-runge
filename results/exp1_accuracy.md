**Experiment 1: interpolation errors on a uniform grid of 10001 points**

| N | degree | nodes | max_error | RMSE | argmax_x | max_err_|x|<=0.5 | max_err_|x|>0.5 |
|---|---|---|---|---|---|---|---|
| 5 | 4 | equispaced | 0.4384 | 0.2792 | -0.7948 | 0.3554 | 0.4384 |
| 5 | 4 | chebyshev | 0.402 | 0.2258 | -0.2698 | 0.402 | 0.2017 |
| 10 | 9 | equispaced | 0.3003 | 0.1096 | 0.9274 | 0.1385 | 0.3003 |
| 10 | 9 | chebyshev | 0.2692 | 0.07873 | 0 | 0.2692 | 0.02883 |
| 20 | 19 | equispaced | 8.579 | 1.778 | 0.9728 | 7.465e-03 | 8.579 |
| 20 | 19 | chebyshev | 0.03759 | 0.01053 | 0 | 0.03759 | 3.931e-03 |
| 40 | 39 | equispaced | 1.447e+04 | 1964 | 0.9888 | 2.829e-04 | 1.447e+04 |
| 40 | 39 | chebyshev | 7.070e-04 | 1.978e-04 | 0 | 7.070e-04 | 9.058e-05 |
