# ISLP Chapter 7 (Supp): Kernel Functions in Smoothing and Local Regression

**Summary.** A kernel is a weight function: when estimating $f(x_0)$, it gives each observation a weight that is largest for $x_i$ near $x_0$ and decreases with distance. Kernel smoothing (local averaging), local linear regression (ISLP Algorithm 7.1, loess) and kernel density estimation all use one. The **bandwidth** $h$ (or span $s$) sets how far the kernel reaches and controls the bias–variance trade-off; the **shape** of the kernel matters much less.

## 1. Definition

A (smoothing) **kernel** is a function $K(u) \ge 0$ that is

- **symmetric:** $K(-u) = K(u)$,
- **peaked at 0** and non-increasing in $|u|$,
- **normalized:** $\int K(u)\,du = 1$ (needed for density estimation; for regression only the relative weights matter).

Usually also $\int u^2 K(u)\,du = \mu_2(K) \lt \infty$.

The weight of observation $i$ at the target point $x_0$ uses the scaled distance $u = (x_i - x_0)/h$:

$$
K_{i0} = K\!\left(\frac{x_i - x_0}{h}\right),
\qquad\text{or}\qquad
K_h(x_i - x_0) = \frac{1}{h} K\!\left(\frac{x_i - x_0}{h}\right).
$$

- $h \gt 0$ is the **bandwidth**: points farther than $h$ from $x_0$ get weight 0 (for kernels on $[-1, 1]$).
- In ISLP's notation $K_{i0} = K(x_i, x_0)$ is the "weighting function" of local regression.

## 2. Common kernels

All are defined for $|u| \le 1$ and are 0 outside, except the Gaussian.

| Kernel | $K(u)$ | Support | Efficiency |
|---|---|---|---|
| Uniform (box) | $\tfrac12$ | $[-1, 1]$ | 92.9% |
| Triangular | $1 - \lvert u\rvert$ | $[-1, 1]$ | 98.6% |
| **Epanechnikov** | $\tfrac34 (1 - u^2)$ | $[-1, 1]$ | **100%** |
| Biweight (quartic) | $\tfrac{15}{16} (1 - u^2)^2$ | $[-1, 1]$ | 99.4% |
| **Tricube** | $\tfrac{70}{81} (1 - \lvert u\rvert^3)^3$ | $[-1, 1]$ | 99.8% |
| Gaussian | $\tfrac{1}{\sqrt{2\pi}}\, e^{-u^2/2}$ | $(-\infty, \infty)$ | 95.1% |

![The six kernels on the same scale](kernel_shapes.png)

- **Efficiency** compares the best achievable mean integrated squared error with that of the Epanechnikov kernel, which is optimal. All common kernels are within about 7% of it: **the choice of kernel hardly matters**.
- **Tricube** is the default in loess (`lowess`, `loess`), used by ISLP's local regression. It is smooth (flat at 0, reaching 0 smoothly at $|u| = 1$), which gives a smoother fit than the uniform or triangular kernels.
- **Uniform** gives every point in the window the same weight: with a local constant fit it is a moving average, essentially **KNN regression**.
- **Gaussian** never reaches 0, so every point gets some weight; convenient analytically, slightly less efficient, and slower to compute.

## 3. Where kernels are used

### 3.1. Kernel regression (local constant, Nadaraya–Watson)

Estimate $f(x_0)$ by a **weighted average** of the responses:

$$
\hat f(x_0) = \frac{\sum_{i=1}^n K\big((x_i - x_0)/h\big)\, y_i}{\sum_{i=1}^n K\big((x_i - x_0)/h\big)} .
$$

This is the minimizer of $\sum_i K_{i0}\,(y_i - \beta_0)^2$: a weighted least squares fit of a **constant**.

### 3.2. Local linear regression (ISLP Algorithm 7.1, loess)

Fit a weighted least squares **line** around $x_0$ and take its value at $x_0$:

$$
(\hat\beta_0, \hat\beta_1) = \arg\min_{\beta_0, \beta_1} \sum_{i=1}^n K_{i0}\,\big(y_i - \beta_0 - \beta_1 (x_i - x_0)\big)^2,
\qquad \hat f(x_0) = \hat\beta_0 .
$$

- Local quadratic fits are also used (better at peaks and valleys, more variance).
- **Nearest-neighbour bandwidth** (loess): instead of a fixed $h$, take $h(x_0)$ = the distance from $x_0$ to its $k$-th nearest $x_i$, with $k = s \cdot n$ set by the **span** $s$. The window then adapts to the density of the data: narrow where data are dense, wide where they are sparse.

### 3.3. Kernel density estimation

$$
\hat p(x_0) = \frac{1}{n h} \sum_{i=1}^n K\!\left(\frac{x_i - x_0}{h}\right),
$$

a smooth version of the histogram; here $\int K = 1$ makes $\hat p$ integrate to 1.

### 3.4. All are linear smoothers

In each case $\hat f(x_0) = \sum_i \ell_i(x_0)\, y_i$ with weights $\ell_i(x_0)$ that depend on the $x$'s, $K$ and $h$ but not on $y$. At the observed points, $\hat y = S_h y$ for an $n \times n$ smoother matrix $S_h$, so, as for smoothing splines,

- **effective degrees of freedom:** $\mathrm{df} = \mathrm{tr}(S_h)$, which decreases as $h$ grows;
- **LOOCV** from a single fit: $\sum_i \big[(y_i - \hat f(x_i))/(1 - \{S_h\}_{ii})\big]^2$.

## 4. Geometric meaning

A kernel is a **bump-shaped window** placed at the target point $x_0$. Its width is the bandwidth $h$; its height above each $x_i$ is the weight of that observation.

![Geometric meaning of a kernel: (a) the window at x0; (b) sliding the window; (c) local linear fit in the window; (d) density estimation as a sum of bumps; (e) kernel shape as weight decay; (f) equivalent weights at the boundary](kernel_geometry.png)

(Epanechnikov kernel, simulated data.)

- **(a) The window.** The red bump is centred at $x_0$. Points inside it get weight equal to the bump's height (blue lines); points outside get weight 0 (grey). Dot size shows the weight. The local constant estimate $\hat f(x_0)$ is the **weighted mean**: the balance point of the dots, each with mass equal to its weight.
- **(b) Sliding the window.** Moving the bump along the $x$-axis and computing one estimate at each position traces out the fitted curve $\hat f(x)$. A narrow bump follows the data closely; a wide one averages over more points and gives a flatter curve.
- **(c) Local linear.** Instead of a weighted mean, fit a weighted least squares **line** inside the window and keep its height at $x_0$. On a slope the line follows the trend, while the flat weighted mean lags behind it.
- **(d) Density estimation.** Put one bump on every data point and add them up: the sum (divided by $nh$) is the density estimate, high where points cluster and zero far from the data.
- **(e) Kernel shape.** The shape only decides **how fast the weights fall off with distance**: flat for the uniform kernel, smooth for Epanechnikov, never exactly 0 for the Gaussian. The three estimates here are 0.89, 0.92 and 0.93: the shape matters much less than the width.
- **(f) Boundary.** At $x_0 = 0$ the window only contains data on its right. The local constant weights $\ell_i(x_0)$ are all positive, so the estimate is pulled toward the mean of those points (0.67, while the true value is 0). The **equivalent weights** of the local linear fit include **negative weights on the farther points**, which tilt the fit back toward the edge (0.29): this is the geometric reason local linear fitting reduces boundary bias (see the worked example below and Section 7).

In short: **the bandwidth is the width of the bump, the kernel is its shape**, and the width controls how smooth the fit is.

## 5. Worked example

Data $x = (0, 1, 2, 3, 4)$, $y = (1, 3, 2, 5, 4)$, Epanechnikov kernel, $h = 2$.

**At $x_0 = 2$:** $u = (x_i - 2)/2 = (-1, -0.5, 0, 0.5, 1)$, so

$$
K_{i0} = \tfrac34 (1 - u^2) = (0,\ 0.5625,\ 0.75,\ 0.5625,\ 0),
\qquad
\hat f(2) = \frac{0.5625 \cdot 3 + 0.75 \cdot 2 + 0.5625 \cdot 5}{0.5625 + 0.75 + 0.5625} = \frac{6}{1.875} = 3.2 .
$$

The local linear fit gives the same value, $\hat\beta_0 = 3.2$ (slope $\hat\beta_1 = 1$): when the weights are symmetric around $x_0$, $\sum_i K_{i0}(x_i - x_0) = 0$, so the slope does not change the intercept.

**At the boundary $x_0 = 0$:** $u = (0, 0.5, 1, 1.5, 2)$, so $K_{i0} = (0.75,\ 0.5625,\ 0,\ 0,\ 0)$: only the points to the **right** of $x_0$ get weight.

- Local constant: $\hat f(0) = (0.75 \cdot 1 + 0.5625 \cdot 3)/(0.75 + 0.5625) = 1.857$, pulled up toward $y_2 = 3$.
- Local linear: the weighted line through $(0, 1)$ and $(1, 3)$ gives $\hat f(0) = \hat\beta_0 = 1$ (slope 2).

This is the **boundary bias** of the local constant fit, shown in panel (b) of the figure in Section 6.

![Worked example: (a) weights and fits at x0 = 2; (b) weights and fits at the boundary x0 = 0; (c) the fitted curves over all x0](kernel_worked_example.png)

- **(a) $x_0 = 2$.** The yellow bump is the kernel centred at $x_0$; the red bars are the weights $K_{i0} = (0, 0.5625, 0.75, 0.5625, 0)$, and dot size shows the weight. The points at $x = 0$ and $x = 4$ are at distance $h$ and get weight 0 (grey). The weighted mean (orange) and the value of the weighted line at $x_0$ (green) coincide at $3.2$, because the weights are symmetric around $x_0$.
- **(b) $x_0 = 0$.** Half of the window is empty, so only $x = 0$ and $x = 1$ get weight. The weighted mean (orange) is pulled up to $1.857$; the local line through $(0, 1)$ and $(1, 3)$ gives $\hat f(0) = 1$, the value of the data at the boundary.
- **(c) All $x_0$.** Repeating the calculation at every $x_0 \in [0, 4]$ and joining the values gives the two fitted curves. They agree in the interior, but separate near the ends, where the local constant fit is flattened toward the inside. (With only five points and $h = 2$, the local linear curve also bends near $x_0 = 4$, where again only two points get weight.)

## 6. Bandwidth: the bias–variance trade-off

![(a) Nadaraya–Watson fits with three bandwidths; (b) local constant vs local linear near the boundaries](kernel_smoothing.png)

- **Small $h$:** few points in each window, so a **wiggly** fit with high variance (blue in (a)).
- **Large $h$:** many points, far from $x_0$, so a **flat** fit with high bias (green in (a)); as $h \to \infty$ the local constant fit becomes $\bar y$ and the local linear fit the least squares line.
- For an interior point and a smooth $f$, with $n$ points of density $p(x)$ and noise variance $\sigma^2$, the local linear estimator has approximately

$$
\mathrm{Bias}\big(\hat f(x_0)\big) \approx \frac{h^2}{2}\, \mu_2(K)\, f''(x_0),
\qquad
\mathrm{Var}\big(\hat f(x_0)\big) \approx \frac{\sigma^2 \int K(u)^2\,du}{n\, h\, p(x_0)} .
$$

  Bias grows like $h^2$ and variance shrinks like $1/(nh)$; balancing them gives the optimal $h \propto n^{-1/5}$.
- **Choose $h$ (or the span $s$) by cross-validation**; the kernel's shape changes the result far less than $h$ does.

## 7. Local constant vs local linear

| | Local constant (Nadaraya–Watson) | Local linear |
|---|---|---|
| Fits locally | a constant | a line |
| Interior bias | $\frac{h^2}{2}\mu_2(K)\Big(f''(x_0) + 2\dfrac{f'(x_0)\,p'(x_0)}{p(x_0)}\Big)$ | $\frac{h^2}{2}\mu_2(K)\, f''(x_0)$ |
| At the boundary | **biased**: only points on one side, so the fit is pulled toward their mean | bias of the same order as in the interior |
| Variance | similar | similar (slightly larger at the boundary) |

The local linear fit corrects for the slope automatically, so it is preferred in practice (it is the default in loess and in ISLP's local regression). In panel (b) of the figure in Section 6, the local constant fit (orange) is pulled toward the inside at both ends, while the local linear fit (blue) follows the true curve.

## 8. Practical notes

- **Kernel:** tricube or Epanechnikov are standard; the result is rarely sensitive to the choice.
- **Bandwidth:** the main tuning parameter; choose by cross-validation (or GCV / plug-in rules); a nearest-neighbour span handles uneven $x$ densities.
- **Local degree:** local linear by default; local quadratic for sharp peaks.
- **Dimension:** with $p$ predictors the window must contain points that are close in all $p$ coordinates; for $p \gt 3$–$4$ few points are near any $x_0$ (curse of dimensionality), and additive models (GAMs) are better.
- **Different meaning in SVMs:** in ISLP Chapter 9, a "kernel" $K(x_i, x_{i'})$ is a similarity measure that replaces the inner product (polynomial or radial kernels) to produce nonlinear decision boundaries. The radial kernel $\exp(-\gamma \lVert x_i - x_{i'} \rVert^2)$ has the Gaussian shape, but its role is different: it defines a feature space rather than local weights.
