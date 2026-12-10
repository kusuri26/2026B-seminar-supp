# REML beyond meta-analysis: the linear mixed-effects model

REML (restricted, or residual, maximum likelihood) is a general method for estimating **variance components** in any linear model with a normal error structure, i.e. the linear mixed-effects model (LMM). It goes back to Patterson & Thompson (1971) for block designs and Harville (1977) in general.

The random-effects meta-analysis model is one special case (Section 5).

---

## 1. The simplest case: a sample variance

Let $y_1, \dots, y_n \sim N(\mu, \sigma^2)$ be independent.

- **ML** maximises $L(\mu, \sigma^2)$ jointly, which gives $\hat\sigma^2_{ML} = \frac{1}{n} \sum_i (y_i - \bar y)^2$. This is biased downwards, because $\mu$ is replaced by $\bar y$ as if it were known.
- **REML** first removes $\mu$. Write $\sum_i (y_i - \mu)^2 = \sum_i (y_i - \bar y)^2 + n(\bar y - \mu)^2$ and integrate $\mu$ out:

$$
L_R(\sigma^2) = \int L(\mu, \sigma^2)\, d\mu \;\propto\; (\sigma^2)^{-(n-1)/2} \exp\Big\{ -\frac{\sum_i (y_i - \bar y)^2}{2\sigma^2} \Big\}.
$$

Maximising this gives $\hat\sigma^2_{REML} = \frac{1}{n-1} \sum_i (y_i - \bar y)^2$, the usual unbiased sample variance.

So REML is the likelihood version of using $n - 1$ instead of $n$: it subtracts the degrees of freedom spent on the fixed effects.

---

## 2. The linear mixed-effects model

$$
y = X\beta + Zb + \varepsilon, \qquad b \sim N(0, G(\theta)), \qquad \varepsilon \sim N(0, R(\theta)),
$$

where $y$ is $n \times 1$, $X$ ($n \times p$, full rank) holds the fixed effects $\beta$, $Z$ holds the random effects $b$, and $\theta$ collects the variance components. Marginally,

$$
y \sim N\big(X\beta,\; V(\theta)\big), \qquad V(\theta) = Z G Z^\top + R .
$$

**Fixed effects for a given $\theta$** (generalised least squares):

$$
\hat\beta(\theta) = (X^\top V^{-1} X)^{-1} X^\top V^{-1} y, \qquad
\operatorname{Var}\{\hat\beta(\theta)\} = (X^\top V^{-1} X)^{-1}.
$$

**Random effects (BLUP):** $\hat b = G Z^\top V^{-1} (y - X\hat\beta)$.

---

## 3. ML and REML criteria

Let $P = V^{-1} - V^{-1} X (X^\top V^{-1} X)^{-1} X^\top V^{-1}$. Then $Py = V^{-1}(y - X\hat\beta)$ and $y^\top P y = (y - X\hat\beta)^\top V^{-1} (y - X\hat\beta)$.

**ML**, with $\beta$ profiled out:

$$
\ell_{ML}(\theta) = -\tfrac{1}{2} \Big[ \log|V| + y^\top P y \Big] - \tfrac{n}{2}\log 2\pi .
$$

**REML:**

$$
\ell_{R}(\theta) = -\tfrac{1}{2} \Big[ \log|V| + \log|X^\top V^{-1} X| + y^\top P y \Big] - \tfrac{n-p}{2}\log 2\pi .
$$

The only difference is the term $\log|X^\top V^{-1} X| = -\log|\operatorname{Var}(\hat\beta)|$.

**Two equivalent derivations of $\ell_R$:**

1. **Integrate out $\beta$** with a flat prior. As in Section 1, $(y - X\beta)^\top V^{-1} (y - X\beta) = y^\top P y + (\beta - \hat\beta)^\top X^\top V^{-1} X (\beta - \hat\beta)$. The Gaussian integral over $\beta$ contributes $(2\pi)^{p/2} |X^\top V^{-1} X|^{-1/2}$.
2. **Error contrasts.** Take any full-rank $n \times (n-p)$ matrix $K$ with $K^\top X = 0$. Then $K^\top y \sim N(0, K^\top V K)$ does not depend on $\beta$, and its log-likelihood equals $\ell_R$ up to a constant that does not depend on $\theta$ or on the choice of $K$ (Harville 1974).

**Score equations.** Write $V_j = \partial V / \partial \theta_j$.

$$
\text{ML:}\quad \frac{\partial \ell_{ML}}{\partial \theta_j} = -\tfrac{1}{2} \Big[ \operatorname{tr}(V^{-1} V_j) - y^\top P V_j P y \Big] = 0,
$$
$$
\text{REML:}\quad \frac{\partial \ell_{R}}{\partial \theta_j} = -\tfrac{1}{2} \Big[ \operatorname{tr}(P V_j) - y^\top P V_j P y \Big] = 0.
$$

REML replaces $V^{-1}$ by $P$ in the trace term. That is where the correction for the $p$ estimated fixed effects enters. The equations are solved with Newton–Raphson, Fisher scoring (information $\tfrac{1}{2}\operatorname{tr}(P V_j P V_k)$), average information or EM.

---

## 4. Worked case: balanced one-way random-effects model

$$
y_{ij} = \mu + a_i + e_{ij}, \qquad a_i \sim N(0, \sigma_a^2), \qquad e_{ij} \sim N(0, \sigma^2),
$$

with $i = 1, \dots, a$ groups and $j = 1, \dots, n$ observations per group. With the usual ANOVA mean squares, $MSA$ (**mean square among (between) groups**, the treatment or factor-A mean square, $a-1$ degrees of freedom) and $MSE$ (**mean square error**, the within-group or residual mean square, $a(n-1)$ degrees of freedom),

$$
MSA = \frac{n \sum_i (\bar y_{i\cdot} - \bar y_{\cdot\cdot})^2}{a - 1}, \qquad
MSE = \frac{\sum_{i,j} (y_{ij} - \bar y_{i\cdot})^2}{a(n-1)},
$$

with $E[MSA] = \sigma^2 + n\sigma_a^2$ and $E[MSE] = \sigma^2$, the estimates have closed forms when they are positive (Searle, Casella & McCulloch 1992):

| | $\hat\sigma^2$ | $\hat\sigma_a^2$ |
|---|---|---|
| ANOVA (moments) | $MSE$ | $(MSA - MSE)/n$ |
| **REML** | $MSE$ | $(MSA - MSE)/n$ — identical to ANOVA |
| ML | $MSE$ | $\big[(1 - 1/a)\,MSA - MSE\big]/n$ — smaller |

ML shrinks the group-level variance by the factor $(1 - 1/a)$ on $MSA$ because it ignores the degree of freedom used for $\mu$. With few groups (small $a$) the bias is large. REML reproduces the unbiased ANOVA estimator. This mirrors the meta-analysis case, where REML adds $1/\sum_i w_i$ to the ML estimate of $\tau^2$.

**Numerical check** (`sleepstudy` data from lme4: reaction times of $a = 18$ subjects on $n = 10$ days, fitted with `nlme`):

Intercept-only model, `Reaction ~ 1 + (1 | Subject)`; here the between-subject mean square is $MSA = 14742.2$ (17 df) and the within-subject (error) mean square is $MSE = 1958.9$ (162 df):

| | Subject variance $\hat\sigma_a^2$ | Residual variance $\hat\sigma^2$ |
|---|---|---|
| ANOVA | 1278.3 | 1958.9 |
| REML | 1278.3 | 1958.9 |
| ML | 1196.4 | 1958.9 |
| ML formula $[(1 - 1/18)\,MSA - MSE]/10$ | 1196.4 | — |

With a fixed slope for `Days`, `Reaction ~ Days + (1 | Subject)` ($p = 2$), there is no closed form, but the same pattern holds:

| | $\hat\sigma_a^2$ | $\hat\sigma^2$ | $\hat\beta_0$ | $\hat\beta_{Days}$ |
|---|---|---|---|---|
| REML | 1378.2 | 960.5 | 251.41 | 10.467 |
| ML | 1296.9 | 954.5 | 251.41 | 10.467 |

The variance components differ, ML being smaller, while $\hat\beta$ is the same here. In balanced designs the GLS estimate of $\beta$ does not depend on the variance components; in general it changes slightly through $V(\hat\theta)$.

---

## 5. Random-effects meta-analysis as a special case

Set $Z = I_k$, $b = u$ with $G = \tau^2 I_k$, and $R = \operatorname{diag}(v_1, \dots, v_k)$ known. With $X = \mathbf{1}$ (or a meta-regression design), $V = \operatorname{diag}(v_i + \tau^2)$, and the general formulas of Section 3 reduce to those of the meta-analysis note:

- $|X^\top V^{-1} X| = \sum_i w_i$ with $w_i = 1/(v_i + \tau^2)$, the extra REML term;
- the REML fixed-point equation is the ML one plus the correction $1/\sum_i w_i = \operatorname{Var}(\hat\mu)$.

The difference from a usual LMM is that the residual variances $v_i$ are known, so only $\tau^2$ is estimated.

---

## 6. Properties and practice

- **Bias.** REML variance estimates are unbiased in balanced ANOVA-type designs and much less biased than ML in general, especially when $p$ is large relative to $n$ or there are few groups.
- **Fixed-effect inference.** REML-based standard errors for $\hat\beta$ are less over-optimistic. Small-sample corrections such as Kenward–Roger or Satterthwaite are built on REML fits.
- **Model comparison.**
  - Models with **different fixed effects** ($X$): compare with likelihood-ratio tests, AIC or BIC from **ML** fits. REML likelihoods use different error contrasts when $X$ changes, so they are not comparable.
  - Models with the **same $X$** and different random-effect structures: REML comparisons are valid. A test of a variance component on the boundary, e.g. $\sigma_a^2 = 0$, has a mixture null distribution, $\tfrac12\chi^2_0 + \tfrac12\chi^2_1$.
- **Common practice.** Select fixed effects with ML, then refit the final model with REML to report variance components.
- **Defaults.** `lme4::lmer()` (`REML = TRUE`), `nlme::lme()` (`method = "REML"`), `metafor::rma()`, SAS `PROC MIXED`; `glmmTMB` uses ML by default.

---

## 7. In R

```r
library(lme4)   # or nlme
data(sleepstudy)

fit_reml <- lmer(Reaction ~ Days + (1 | Subject), data = sleepstudy)               # REML (default)
fit_ml   <- lmer(Reaction ~ Days + (1 | Subject), data = sleepstudy, REML = FALSE)  # ML

VarCorr(fit_reml); VarCorr(fit_ml)

## comparing fixed effects: use ML fits (anova() refits REML models with ML automatically)
fit0 <- lmer(Reaction ~ 1 + (1 | Subject), data = sleepstudy, REML = FALSE)
anova(fit0, fit_ml)

## nlme equivalent
# nlme::lme(Reaction ~ Days, random = ~ 1 | Subject, data = sleepstudy, method = "REML")
```

---

## 8. Key references

- Patterson HD, Thompson R. Recovery of inter-block information when block sizes are unequal. *Biometrika* 1971;58:545–554.
- Harville DA. Bayesian inference for variance components using only error contrasts. *Biometrika* 1974;61:383–385.
- Harville DA. Maximum likelihood approaches to variance component estimation and to related problems. *J Am Stat Assoc* 1977;72:320–338.
- Searle SR, Casella G, McCulloch CE. *Variance Components*. Wiley, 1992.
- Pinheiro JC, Bates DM. *Mixed-Effects Models in S and S-PLUS*. Springer, 2000.
- Kenward MG, Roger JH. Small sample inference for fixed effects from restricted maximum likelihood. *Biometrics* 1997;53:983–997.
