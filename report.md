# Numerical Stability and Sensitivity to Noise in Polynomial Interpolation

### Assignment 3 — Barycentric Lagrange Interpolation

## 1. Introduction

In this assignment, we study polynomial interpolation of Runge's function

\[
f(x)=\frac{1}{1+25x^2}, \qquad x\in[-1,1].
\]

We compare two choices of interpolation nodes: equally spaced nodes and Chebyshev roots. We use \(N=5,10,20,40\) nodes.

The goal is to see how the choice of nodes affects the interpolation error and how sensitive the interpolation is to noise in the data.

## 2. Background

The Lagrange interpolating polynomial is

\[
p_n(x)=\sum_{j=0}^{n} f(x_j)l_j(x),
\]

where \(l_j(x)\) are the Lagrange basis polynomials.

We use the barycentric formula to calculate the interpolant:

\[
p_n(x)=
\frac{\sum_{j=0}^{n}\frac{w_j}{x-x_j}f(x_j)}
{\sum_{j=0}^{n}\frac{w_j}{x-x_j}},
\]

where

\[
w_j=\frac{1}{\prod_{k\ne j}(x_j-x_k)}.
\]

The Lebesgue function and Lebesgue constant are

\[
\lambda_n(x)=\sum_{j=0}^{n}|l_j(x)|,
\qquad
\Lambda_n=\max_{x\in[-1,1]}\lambda_n(x).
\]

The Lebesgue constant tells us how sensitive interpolation is to changes in the data. In particular,

\[
\|I_n\varepsilon\|_\infty
\leq \Lambda_n\|\varepsilon\|_\infty.
\]

This means that a large Lebesgue constant can lead to a large error when the data contains noise.

## 3. Method

The experiments were implemented in Python using NumPy, SciPy and Matplotlib.

For each value of \(N\), we created both equally spaced nodes and Chebyshev roots. We calculated the barycentric weights and used them to interpolate Runge's function.

We measured the maximum error and RMSE on a uniform grid of 10,001 points in \([-1,1]\).

For the noise experiment, we added independent Gaussian noise to the function values:

\[
\tilde f(x_j)=f(x_j)+\varepsilon_j,
\qquad
\varepsilon_j\sim\mathcal N(0,\sigma^2).
\]

We tested \(\sigma=0,10^{-4},10^{-3},10^{-2}\), with 1000 realizations for each case. We then compared the noisy interpolant with the original function.

The barycentric weights are calculated in logarithmic form to avoid numerical overflow and underflow.

## 4. Results

### 4.1 Interpolation accuracy

The table shows the maximum error for each number of nodes.

| Number of nodes | Equally spaced | Chebyshev |
|---|---:|---:|
| 5 | 0.4384 | 0.4020 |
| 10 | 0.3003 | 0.2692 |
| 20 | 8.579 | 0.03759 |
| 40 | 1.447 × 10⁴ | 0.000707 |

For a small number of nodes, both methods give similar results. When the number of equally spaced nodes increases, the error becomes very large, especially near the endpoints. This is the Runge phenomenon.

With Chebyshev nodes, the error decreases as we add more nodes. For \(N=40\), the maximum error is about \(0.0007\).

![Interpolants](figures/fig1_interpolants.png)

*Figure 1. Runge's function and its interpolants.*

### 4.2 Lebesgue constants

The calculated Lebesgue constants are:

| Number of nodes | Equally spaced | Chebyshev |
|---|---:|---:|
| 5 | 2.208 | 1.989 |
| 10 | 17.85 | 2.429 |
| 20 | 5890 | 2.870 |
| 40 | 2.42 × 10⁹ | 3.311 |

The results show a big difference between the two node types. For equally spaced nodes, the Lebesgue constant grows very quickly. For Chebyshev nodes, it grows slowly and remains small.

This explains the difference in the interpolation errors. Chebyshev nodes give a more stable interpolation, especially when the number of nodes is large.

![Lebesgue](figures/fig4_lebesgue.png)

*Figure 2. Lebesgue functions and constants for both node types.*

### 4.3 Sensitivity to noise

We added Gaussian noise to the sampled values and repeated each experiment 1000 times.

The results show that Chebyshev interpolation is much less sensitive to noise. Its typical noise amplification stays close to 1, even when the number of nodes increases.

For equally spaced nodes, the noise can be strongly amplified. At \(N=40\), the Lebesgue constant is about \(2.42\cdot10^9\), and the average maximum noise amplification is about \(6.29\cdot10^8\).

For example, with \(N=40\) and \(\sigma=10^{-4}\), the average maximum error for equally spaced nodes increases from about \(1.45\cdot10^4\) to \(7.10\cdot10^4\).

For Chebyshev nodes, the error also increases when the noise becomes larger, but the effect is much smaller.

![Noise](figures/fig5_noise.png)

*Figure 3. Maximum error for different noise levels.*

## 5. Discussion

The experiments show that the choice of interpolation nodes is very important.

Equally spaced nodes work reasonably well for small \(N\), but the error grows quickly when more nodes are added. Chebyshev nodes give much better results for larger \(N\).

The Lebesgue constant helps explain this behavior. A large value means that small errors in the data can become much larger in the interpolated polynomial. This is exactly what we see with equally spaced nodes.

The noise experiments confirm the same result: Chebyshev nodes are much more stable, while equally spaced nodes can amplify noise significantly.

We also tested the implementation by comparing it with SciPy's barycentric interpolation and checking that the interpolant reproduces the given values at the nodes. The results were consistent for the cases studied.

## 6. Conclusion

In this assignment, we compared barycentric interpolation using equally spaced nodes and Chebyshev nodes.

The main conclusions are:

- Equally spaced nodes can produce very large errors when the number of nodes increases.
- Chebyshev nodes give much smaller errors and more stable results.
- The Lebesgue constant explains the sensitivity of interpolation to errors in the data.
- Noise is amplified much more with equally spaced nodes than with Chebyshev nodes.

Overall, Chebyshev nodes are a much better choice for this interpolation problem, especially when using a larger number of nodes.

## Appendix: Running the code

The experiments can be reproduced by running:

```bash
python3 barycentric_runge.py
```

The script creates the result tables and figures in the `results/` and `figures/` folders.

## Verification of AI-Assisted Code

AI was used to help write parts of the code. To verify the results, I performed several independent checks:

- Compared the calculated barycentric weights with their known theoretical formulas.
- Compared the interpolation results with SciPy's independent implementation.
- Checked that the interpolant reproduces the original data at the interpolation nodes.
- Verified that the noise experiments satisfy the theoretical Lebesgue bound.
- Compared the simulation results with the theoretical predictions.

These checks helped confirm that the implementation and numerical results are correct.