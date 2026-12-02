# ISLP Chapter 7: Moving Beyond Linearity

**Summary.** Linear models are simple and interpretable, but the true relationship is rarely linear. This chapter extends linear regression to nonlinear relationships while keeping most of its simplicity. Polynomials, step functions and regression splines are all **linear models in a set of basis functions** $b_1(X), \dots, b_K(X)$, so they are fitted by least squares. Smoothing splines and local regression control flexibility with a penalty or a local window, and generalized additive models (GAMs) combine such fits for several predictors.

![Five ways to fit a nonlinear relationship to the same simulated wage–age data](ch7_methods.png)

## 1. Polynomial regression

$$
y_i = \beta_0 + \beta_1 x_i + \beta_2 x_i^2 + \cdots + \beta_d x_i^d + \varepsilon_i .
$$

- Still a linear model in $(1, x, x^2, \dots, x^d)$: least squares, standard errors and tests all apply.
- Usually $d \le 3$ or $4$; larger $d$ makes the curve too flexible, with strange shapes especially **near the boundaries** (related to Runge's phenomenon).
- The interest is usually in the **fitted function** $\hat f(x_0)$, not in the coefficients. Its pointwise variance is $\mathrm{Var}(\hat f(x_0)) = \ell_0^\top \hat C \ell_0$ with $\ell_0 = (1, x_0, \dots, x_0^d)^\top$ and $\hat C$ the estimated covariance of $\hat\beta$; $\hat f(x_0) \pm 2\,\mathrm{SE}$ gives a pointwise confidence band.
- **Logistic version:** $\Pr(y_i = 1 \mid x_i) = \dfrac{\exp(\beta_0 + \beta_1 x_i + \cdots + \beta_d x_i^d)}{1 + \exp(\cdots)}$, e.g. $\Pr(\text{wage} \gt 250 \mid \text{age})$; bands are computed on the logit scale and transformed.
- Choose $d$ by cross-validation or by nested $F$-tests (ANOVA) of $d$ vs $d + 1$. Orthogonal polynomials (`poly()`) give the same fit with better numerical stability.

## 2. Step functions

Cut the range of $X$ at $c_1 \lt c_2 \lt \cdots \lt c_K$ and use indicator variables:

$$
C_0(X) = I(X \lt c_1),\quad C_1(X) = I(c_1 \le X \lt c_2),\quad \dots,\quad C_K(X) = I(c_K \le X),
$$

$$
y_i = \beta_0 + \beta_1 C_1(x_i) + \cdots + \beta_K C_K(x_i) + \varepsilon_i .
$$

- This turns a continuous variable into an **ordered categorical** one; $\hat\beta_0$ is the mean of $Y$ for $X \lt c_1$, and $\beta_j$ the difference in mean for bin $j$.
- Simple and local (no global shape is imposed), but the fit is **piecewise constant** and can miss trends inside bins unless the breakpoints are natural ones (e.g. age groups in epidemiology).

## 3. Basis functions

Polynomials and step functions are special cases of

$$
y_i = \beta_0 + \beta_1 b_1(x_i) + \beta_2 b_2(x_i) + \cdots + \beta_K b_K(x_i) + \varepsilon_i ,
$$

with fixed, known functions $b_k$: $b_j(x) = x^j$ for polynomials, $b_j(x) = I(c_j \le x \lt c_{j+1})$ for step functions. Since the model is linear in the $\beta$'s, all least squares tools apply. Other choices: wavelets, Fourier series, and **regression splines**.

## 4. Regression splines

### 4.1. Piecewise polynomials

Fit a separate low-degree polynomial on each region defined by **knots** $\xi_1 \lt \cdots \lt \xi_K$. With one knot at $\xi$ and cubics:

$$
y_i =
\begin{cases}
\beta_{01} + \beta_{11}x_i + \beta_{21}x_i^2 + \beta_{31}x_i^3 + \varepsilon_i & x_i \lt \xi, \\
\beta_{02} + \beta_{12}x_i + \beta_{22}x_i^2 + \beta_{32}x_i^3 + \varepsilon_i & x_i \ge \xi .
\end{cases}
$$

Flexibility comes from **more knots**, not a higher degree. Unconstrained, however, the fit can jump at the knots.

### 4.2. Constraints and splines

Impose continuity at each knot. Each condition removes one degree of freedom:

| One knot | Conditions at $\xi$ | Parameters |
|---|---|---|
| Piecewise cubic | none | 8 |
| Continuous piecewise cubic | $f$ continuous | 7 |
| **Cubic spline** | $f$, $f'$, $f''$ continuous | **5** |
| Linear spline | $f$ continuous (degree 1) | 3 |

![Fits with one knot: piecewise cubic, continuous piecewise cubic, cubic spline, linear spline](spline_constraints.png)

- A **degree-$d$ spline** is a piecewise degree-$d$ polynomial with continuous derivatives up to order $d - 1$ at each knot.
- A cubic spline with $K$ knots has $4(K + 1) - 3K = K + 4$ degrees of freedom (including the intercept). Cubic is the usual choice: the joins are invisible to the eye.

### 4.3. The spline basis representation

A cubic spline with $K$ knots can be written with the **truncated power basis**

$$
y_i = \beta_0 + \beta_1 x_i + \beta_2 x_i^2 + \beta_3 x_i^3 + \beta_4 h(x_i, \xi_1) + \cdots + \beta_{K+3} h(x_i, \xi_K) + \varepsilon_i,
\qquad
h(x, \xi) = (x - \xi)_+^3 =
\begin{cases} (x - \xi)^3 & x \gt \xi, \\ 0 & \text{otherwise.} \end{cases}
$$

- $h(x, \xi)$ has continuous value, first and second derivative at $\xi$, so the sum is always a cubic spline (Exercise 1). Fit by least squares on these $K + 4$ columns.
- Software uses the equivalent but numerically stable **B-spline** basis (`bs()`).
- **Natural spline:** a regression spline that is additionally **linear beyond the boundary knots**. This reduces the high variance of splines at the edges; a natural cubic spline with $K$ knots has $K$ degrees of freedom (`ns()`).

![(a) truncated power basis functions; (b) cubic spline vs natural cubic spline near and beyond the boundaries](spline_basis_natural.png)

### 4.4. Choosing the number and locations of the knots

- **Location:** place knots where the function may change quickly, or, more usually, at **uniform quantiles** of $X$ (software does this when you specify the degrees of freedom).
- **Number** (equivalently, degrees of freedom): try several values and choose by **cross-validation**.

### 4.5. Comparison with polynomial regression

- A regression spline gains flexibility by adding knots while keeping the degree fixed, so it gives **more stable** fits than a high-degree polynomial, especially at the boundaries.
- Knots can be concentrated where $f$ varies quickly and spread out where it is smooth.

## 5. Smoothing splines

### 5.1. Overview

Instead of choosing knots, find the function $g$ that minimizes

$$
\sum_{i=1}^n \big(y_i - g(x_i)\big)^2 + \lambda \int g''(t)^2\,dt .
$$

- "Loss + penalty": the first term fits the data, the second penalizes **roughness** (total curvature).
- $\lambda = 0$: $g$ interpolates the data (very wiggly). $\lambda \to \infty$: $g'' = 0$, so $g$ is the least squares **line**. $\lambda$ controls the bias–variance trade-off.
- The minimizer is a **natural cubic spline with knots at every unique $x_i$**, but a shrunken one: it is not the same as the least squares natural spline with those knots.

### 5.2. Choosing $\lambda$

- The fit is linear in $y$: $\hat g_\lambda = S_\lambda y$ for an $n \times n$ smoother matrix $S_\lambda$.
- **Effective degrees of freedom:** $\mathrm{df}_\lambda = \sum_{i=1}^n \{S_\lambda\}_{ii} = \mathrm{tr}(S_\lambda)$, decreasing from $n$ ($\lambda = 0$) to 2 ($\lambda = \infty$). It measures flexibility even though there are $n$ parameters.
- **LOOCV** can be computed from a single fit:

$$
\mathrm{RSS}_{cv}(\lambda) = \sum_{i=1}^n \big(y_i - \hat g_\lambda^{(-i)}(x_i)\big)^2
= \sum_{i=1}^n \left[\frac{y_i - \hat g_\lambda(x_i)}{1 - \{S_\lambda\}_{ii}}\right]^2 ,
$$

  the same shortcut as for least squares with leverages $h_i$ (Chapter 5).
- In practice one specifies either $\lambda$ or the desired $\mathrm{df}_\lambda$, or lets CV / GCV choose.

## 6. Local regression

Fit a weighted least squares regression **locally** around each target point $x_0$, using only nearby observations.

**Algorithm 7.1 (local regression at $X = x_0$)**

1. Take the fraction $s = k/n$ of training points whose $x_i$ are closest to $x_0$.
2. Give each a weight $K_{i0} = K(x_i, x_0)$: zero for the farthest of these, largest for the nearest; all other points get weight 0.
3. Fit a weighted least squares regression, e.g. linear:
   $\displaystyle \min_{\beta_0, \beta_1} \sum_{i=1}^n K_{i0}\,(y_i - \beta_0 - \beta_1 x_i)^2 .$
4. The fitted value at $x_0$ is $\hat f(x_0) = \hat\beta_0 + \hat\beta_1 x_0$.

- Repeated for every $x_0$: a **memory-based** method (like KNN), since the training data are needed for each prediction.
- **Span $s$** plays the role of $\lambda$: small $s$ gives a wiggly, local fit; large $s$ a global, smooth one. Choose by CV.
- Choices: weight function (e.g. tricube), local constant / linear / quadratic fit.
- Extends to varying-coefficient models (global in some variables, local in one, e.g. time) and to two variables (2-D neighbourhoods), but performs poorly for $p \gt 3$ or $4$ (few nearby points: the curse of dimensionality).

## 7. Generalized additive models (GAMs)

### 7.1. GAMs for regression

Replace each linear term $\beta_j x_{ij}$ by a smooth nonlinear function:

$$
y_i = \beta_0 + f_1(x_{i1}) + f_2(x_{i2}) + \cdots + f_p(x_{ip}) + \varepsilon_i .
$$

- "Additive": a separate $f_j$ for each predictor, then added. Each $f_j$ can be any of the methods above (natural spline, smoothing spline, local regression, step function, polynomial, or linear), and qualitative predictors enter through dummy variables.
- With natural splines the whole model is one big least squares fit on the combined basis. With smoothing splines or local regression it is fitted by **backfitting**: repeatedly update each $f_j$ by smoothing the partial residual $y - \beta_0 - \sum_{k \ne j} f_k(x_k)$ on $x_j$, holding the others fixed.
- **Interpretation:** plot each $\hat f_j$; it shows the effect of $X_j$ with the other predictors held fixed, as in linear regression.

**Pros**

- Automatically model nonlinear relationships that a linear model would miss; no need to try transformations one variable at a time.
- Potentially more accurate predictions.
- Additivity keeps the effect of each $X_j$ interpretable; the smoothness of each $f_j$ is summarized by its degrees of freedom.

**Cons**

- **Additivity:** interactions are missed unless added explicitly, e.g. $X_j \times X_k$ terms or a two-dimensional smoother $f_{jk}(X_j, X_k)$.
- Fully general models (random forests, boosting; Chapter 8) capture interactions automatically but are less interpretable. GAMs are a compromise between linear and fully nonparametric models.

### 7.2. GAMs for classification

For a binary response, model the logit additively:

$$
\log\left(\frac{p(X)}{1 - p(X)}\right) = \beta_0 + f_1(X_1) + f_2(X_2) + \cdots + f_p(X_p),
\qquad p(X) = \Pr(Y = 1 \mid X) .
$$

E.g. $\Pr(\text{wage} \gt 250)$ with a linear term in year, a smoothing spline in age and a step function in education. Watch out for categories with no events (very wide intervals); dropping or merging them helps.

## 8. Summary of the methods

| Method | Model / criterion | Flexibility controlled by | Fitting | Notes |
|---|---|---|---|---|
| Polynomial | $\sum_{j \le d} \beta_j x^j$ | degree $d$ | least squares | Global; erratic at the boundaries for large $d$ |
| Step function | indicators of $K + 1$ bins | number and position of cutpoints | least squares | Piecewise constant; natural for known groups |
| Regression spline | piecewise cubic, $C^2$ at $K$ knots | number of knots ($K + 4$ df) | least squares on a spline basis | Local flexibility, stable |
| Natural spline | + linear beyond boundary knots | number of knots ($K$ df) | least squares | Lower variance at the edges |
| Smoothing spline | $\mathrm{RSS} + \lambda \int g''^2$ | $\lambda$, or $\mathrm{df}_\lambda = \mathrm{tr}(S_\lambda)$ | closed form (natural spline, knots at all $x_i$) | No knot choice; LOOCV shortcut |
| Local regression | weighted LS around each $x_0$ | span $s$ | one WLS fit per target point | Memory-based; poor in high dimensions |
| GAM | $\beta_0 + \sum_j f_j(X_j)$ | the smoothness of each $f_j$ | least squares or backfitting | Interpretable; misses interactions unless added |

**Common threads**

- Polynomials, step functions and regression splines are **linear in the coefficients**: least squares, standard errors, confidence bands and $F$-tests carry over directly.
- Every method has a **tuning parameter** ($d$, $K$, number of knots, $\lambda$, $s$) that trades bias for variance; choose it by **cross-validation**.
- **Boundaries** are the weak spot: high-degree polynomials and unconstrained splines vary most there; natural splines and local linear fits behave better.
