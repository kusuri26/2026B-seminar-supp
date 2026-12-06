# Out-of-Bag (OOB) Error Estimation

*Supplement to ISLP Chapter 8, Section 8.2.1 (bagging) and Section 8.2.2 (random forests).*

## 1. Setting

Bagging grows $B$ trees, each on a **bootstrap sample** ($n$ draws with replacement from the $n$ training observations), and averages them:

$$
\hat f_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^B \hat f^{*b}(x).
$$

For classification, the $B$ trees take a majority vote. Because every tree leaves some observations out, the test error can be estimated **without a separate test set and without cross-validation**.

## 2. Why about one-third of the observations is left out

In one draw, observation $i$ is missed with probability $1 - 1/n$. The $n$ draws are independent, so

$$
P(i \text{ is not in bootstrap sample } b) = \left(1 - \frac{1}{n}\right)^n \longrightarrow e^{-1} \approx 0.368 \quad (n \to \infty).
$$

| $n$ | 5 | 10 | 100 | $\infty$ |
|---|---|---|---|---|
| $(1 - 1/n)^n$ | 0.328 | 0.349 | 0.366 | 0.368 |

So each tree is grown on about **63.2 %** of the distinct observations; some of them appear twice or more. The remaining **36.8 %** are that tree's **out-of-bag (OOB)** observations.

## 3. The OOB set of an observation

Fix observation $i$ and collect the trees that never saw it:

$$
O_i = \lbrace b : \text{observation } i \text{ is not in bootstrap sample } b \rbrace,
\qquad \lvert O_i \rvert \approx 0.368\,B.
$$

For example, with $B = 500$ about 184 trees are available to predict observation $i$.

## 4. OOB prediction and OOB error

**Regression.** Average the trees in $O_i$:

$$
\hat y_i^{\text{OOB}} = \frac{1}{\lvert O_i \rvert} \sum_{b \in O_i} \hat f^{*b}(x_i),
\qquad
\text{OOB MSE} = \frac{1}{n} \sum_{i=1}^n \left(y_i - \hat y_i^{\text{OOB}}\right)^2.
$$

**Classification.** Let $\hat y_i^{\text{OOB}}$ be the majority vote of $\hat f^{*b}(x_i)$ over $b \in O_i$. Then

$$
\text{OOB error rate} = \frac{1}{n} \sum_{i=1}^n I\left(y_i \ne \hat y_i^{\text{OOB}}\right).
$$

**Algorithm.**

1. For $b = 1, \dots, B$: draw bootstrap sample $b$, grow tree $\hat f^{*b}$, and record which observations were left out.
2. For each $i = 1, \dots, n$: predict $y_i$ using only the trees in $O_i$.
3. Compare the $n$ OOB predictions with $y_1, \dots, y_n$ to get the OOB MSE or the OOB error rate.

## 5. Toy example ($n = 5$, $B = 4$)

"in" means that the observation is in that tree's bootstrap sample (the number in brackets counts how many times it was drawn); "OOB" means it was not drawn.

| Tree | Bootstrap sample | Obs 1 | Obs 2 | Obs 3 | Obs 4 | Obs 5 |
|---|---|---|---|---|---|---|
| 1 | 1, 1, 3, 4, 4 | in (2) | **OOB** | in | in (2) | **OOB** |
| 2 | 2, 3, 3, 5, 5 | **OOB** | in | in (2) | **OOB** | in (2) |
| 3 | 1, 2, 2, 4, 5 | in | in (2) | **OOB** | in | in |
| 4 | 1, 3, 4, 5, 5 | in | **OOB** | in | in | in (2) |
| $O_i$ | | $\lbrace 2 \rbrace$ | $\lbrace 1, 4 \rbrace$ | $\lbrace 3 \rbrace$ | $\lbrace 2 \rbrace$ | $\lbrace 1 \rbrace$ |

The OOB predictions are:

- $\hat y_1^{\text{OOB}} = \hat f^{*2}(x_1)$;
- $\hat y_2^{\text{OOB}} = \tfrac12\left[\hat f^{*1}(x_2) + \hat f^{*4}(x_2)\right]$;
- $\hat y_3^{\text{OOB}} = \hat f^{*3}(x_3)$;
- $\hat y_4^{\text{OOB}} = \hat f^{*2}(x_4)$;
- $\hat y_5^{\text{OOB}} = \hat f^{*1}(x_5)$.

The OOB MSE is the average of the squared differences between these and $y_1, \dots, y_5$. In practice $B$ is in the hundreds, so each $O_i$ holds many trees.

## 6. Why it is a valid estimate of the test error

Every $\hat y_i^{\text{OOB}}$ is built only from trees that **never saw** $(x_i, y_i)$, so $y_i$ is a genuine held-out point for that prediction, just as a test observation would be.

| | LOOCV | OOB |
|---|---|---|
| Observation $i$ is predicted by | a model fitted without $i$ | the trees fitted without $i$ |
| Extra fitting needed | refit the ensemble $n$ times | none: reuse the $B$ trees |
| Cost | $n \times$ (cost of the ensemble) | essentially free |

So the OOB error is "LOOCV for bagging, for free". With $B$ large enough, the OOB error is virtually equivalent to the LOOCV error.

## 7. Caveats

- **Fewer trees per prediction.** Each OOB prediction averages only $\approx 0.37\,B$ trees, not $B$. With small $B$ the OOB error is noisier and slightly **pessimistic** (too high). For large $B$ the gap vanishes.
- **Observations with no OOB tree.** An observation has no OOB prediction if it was drawn into every bootstrap sample. The probability is $0.632^B$: $0.01$ for $B = 10$, and negligible for $B \ge 50$.
- **Choosing $B$.** The OOB error can be recorded as trees are added. A plot of OOB error against $B$ shows when it has settled (ISLP Figure 8.8).
- **Scope.** The same procedure applies to **random forests**. It does **not** apply directly to boosting, whose trees are grown sequentially on the full data.

## 8. One-line summary

> Each tree leaves out about $e^{-1} \approx 37\%$ of the data. Predict every observation using only the trees that left it out, and the resulting error is an honest, LOOCV-like estimate of the test error that costs nothing extra to compute.
