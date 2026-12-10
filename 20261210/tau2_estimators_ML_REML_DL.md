# Estimating the between-study variance in random-effects meta-analysis: DL, ML and REML

## 1. The fixed-effect (common-effect) model

For studies $i = 1, \dots, k$, each study reports an estimate $y_i$ (e.g. a log HR or a mean difference) with a within-study variance $v_i$, which is treated as known. The fixed-effect model assumes that all studies estimate one common true effect $\mu$:

$$
y_i = \mu + \varepsilon_i, \qquad \varepsilon_i \sim N(0, v_i),
$$

so $y_i \sim N(\mu, v_i)$, independently across studies. The only source of variation is within-study sampling error.

**Inverse-variance estimate.** With weights $w_i = 1/v_i$,

$$
\hat\mu_{FE} = \frac{\sum_i w_i y_i}{\sum_i w_i}, \qquad
\operatorname{Var}(\hat\mu_{FE}) = \frac{1}{\sum_i w_i}.
$$

**Why this weighted mean is "best".** Take any linear estimator $\tilde\mu = \sum_i a_i y_i$. It is unbiased if and only if $\sum_i a_i = 1$, because $E[y_i] = \mu$. Its variance is $\sum_i a_i^2 v_i$, since the $y_i$ are independent. Minimising this variance subject to $\sum_i a_i = 1$, for example with a Lagrange multiplier $\lambda$, gives

$$
2 a_i v_i = \lambda \;\;\Rightarrow\;\; a_i \propto \frac{1}{v_i} = w_i,
$$

so $a_i = w_i / \sum_j w_j$, and the minimum variance is $1/\sum_i w_i$. This is the Gauss–Markov (Aitken) result: generalised least squares is the best linear unbiased estimator (BLUE). Under normality, $\hat\mu_{FE}$ is also the maximum-likelihood estimate of $\mu$, and the minimum-variance unbiased estimator among all estimators, not only linear ones. Intuitively, each study is weighted by its precision: a study counts more when its variance is smaller.

**Testing homogeneity: Cochran's $Q$.**

$$
Q = \sum_i w_i (y_i - \hat\mu_{FE})^2 \;\sim\; \chi^2_{k-1} \quad \text{if all studies share the same } \mu.
$$

A large $Q$ relative to its degrees of freedom $k - 1$ indicates heterogeneity: the studies vary more than sampling error alone explains. The excess is often summarised by

$$
I^2 = \max\left\{0,\; \frac{Q - (k - 1)}{Q}\right\},
$$

the share of the total variation due to between-study differences.

When the true effects differ, the fixed-effect model understates the uncertainty in $\hat\mu$, and its confidence interval is too narrow. That leads to the random-effects model.

---

## 2. The random-effects model

The random-effects model lets the true effect vary between studies around a mean $\mu$:

$$
y_i = \theta_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, v_i),
$$
$$
\theta_i = \mu + u_i, \qquad u_i \sim N(0, \tau^2).
$$

Marginally, $y_i \sim N(\mu, v_i + \tau^2)$, independently across studies.

- $\mu$ is the overall (mean) effect.
- $\tau^2$ is the between-study variance (heterogeneity). With $\tau^2 = 0$ the model reduces to the fixed-effect model of Section 1.

For a given $\tau^2$, the weights are $w_i(\tau^2) = 1/(v_i + \tau^2)$, and the best (minimum-variance unbiased) estimate of $\mu$ is the weighted mean

$$
\hat\mu(\tau^2) = \frac{\sum_i w_i(\tau^2)\, y_i}{\sum_i w_i(\tau^2)}, \qquad
\operatorname{Var}\{\hat\mu(\tau^2)\} = \frac{1}{\sum_i w_i(\tau^2)}.
$$

The argument of Section 1 applies with $v_i$ replaced by the total variance $v_i + \tau^2$. Compared with the fixed-effect weights, these weights are more even across studies: a large study gains less from its small $v_i$, because every study shares the same between-study variance $\tau^2$.

This optimality holds only when $\tau^2$ is known. Once $\hat\tau^2$ is plugged in, $\hat\mu$ is no longer exactly BLUE and its variance is underestimated (Section 7).

So everything depends on how $\tau^2$ is estimated. DL, ML and REML are three ways to do it.

Common notation (from Section 1):

- $w_i = 1/v_i$ are the fixed-effect (common-effect) weights.
- $\hat\mu_{FE} = \sum_i w_i y_i / \sum_i w_i$ is the fixed-effect estimate.
- $Q = \sum_i w_i (y_i - \hat\mu_{FE})^2$ is Cochran's $Q$ statistic.

---

## 3. DerSimonian–Laird (DL): method of moments

**Idea.** Match the observed $Q$ to its expected value under the random-effects model, and solve for $\tau^2$.

**Expectation of $Q$.** With the fixed-effect weights $w_i = 1/v_i$,

$$
E[Q] = (k - 1) + \tau^2 \left( \sum_i w_i - \frac{\sum_i w_i^2}{\sum_i w_i} \right).
$$

**Estimator.** Setting $Q = E[Q]$ and truncating at zero gives

$$
\hat\tau^2_{DL} = \max\left\{0,\; \frac{Q - (k - 1)}{\sum_i w_i - \sum_i w_i^2 / \sum_i w_i} \right\}.
$$

**Properties**

- **Closed form.** It needs no iteration and no distributional assumption beyond the first two moments.
- **Bias.** It is unbiased before truncation. Truncation at 0 makes it positively biased when the true $\tau^2$ is small.
- **Underestimation.** It tends to underestimate $\tau^2$ when $\tau^2$ is large, particularly when $k$ is small or the study sizes vary a lot. The reason is that it uses fixed-effect weights, which are not optimal when $\tau^2 > 0$.
- **Use.** It is the historical default in many programs (e.g. RevMan, and the default of `netmeta`). Many current guidelines prefer REML or Paule–Mandel.

**Generalised moment form.** Using arbitrary weights $a_i$ gives a family of method-of-moments estimators:

$$
\hat\tau^2_{a} = \frac{\sum a_i (y_i - \hat\mu_a)^2 - \left( \sum a_i v_i - \sum a_i^2 v_i / \sum a_i \right)}{\sum a_i - \sum a_i^2 / \sum a_i}.
$$

DL is the case $a_i = 1/v_i$. Hedges' estimator (HE) is the case $a_i = 1$.

---

## 4. Maximum likelihood (ML)

**Likelihood.** Under normality, $y_i \sim N(\mu, v_i + \tau^2)$, so the log-likelihood is

$$
\ell(\mu, \tau^2) = -\frac{1}{2} \sum_i \left[ \log(2\pi) + \log(v_i + \tau^2) + \frac{(y_i - \mu)^2}{v_i + \tau^2} \right].
$$

**Score equations.** Write $w_i = w_i(\tau^2) = 1/(v_i + \tau^2)$.

$$
\frac{\partial \ell}{\partial \mu} = \sum_i w_i (y_i - \mu) = 0
\;\;\Rightarrow\;\; \hat\mu = \frac{\sum_i w_i y_i}{\sum_i w_i},
$$
$$
\frac{\partial \ell}{\partial \tau^2} = \frac{1}{2} \sum_i \left[ w_i^2 (y_i - \mu)^2 - w_i \right] = 0.
$$

Substituting $\hat\mu$ into the second equation gives the fixed-point form

$$
\hat\tau^2_{ML} = \frac{\sum_i w_i^2 \left[ (y_i - \hat\mu)^2 - v_i \right]}{\sum_i w_i^2},
$$

in which $w_i$ and $\hat\mu$ themselves depend on $\hat\tau^2$.

**Computation.** The equation has no closed form, so it is solved iteratively:

1. Start from a value such as $\hat\tau^2_{DL}$.
2. Update $\hat\mu$, then update $\tau^2$, using Fisher scoring or the fixed-point formula above.
3. Repeat until convergence. If an update is negative, set $\tau^2 = 0$, because the maximum must lie in the parameter space $\tau^2 \ge 0$.

The Fisher information for $\tau^2$ is $I(\tau^2) = \tfrac{1}{2} \sum_i w_i^2$, so the Fisher scoring step is

$$
\tau^2_{(t+1)} = \tau^2_{(t)} + \frac{\sum_i \left[ w_i^2 (y_i - \hat\mu)^2 - w_i \right]}{\sum_i w_i^2}.
$$

**Properties**

- **Efficiency.** It is asymptotically efficient as $k \to \infty$.
- **Downward bias.** It is biased downwards for $\tau^2$ in small samples. The likelihood does not account for the degree of freedom used to estimate $\mu$, in the same way that the ML variance in a normal sample divides by $n$ instead of $n - 1$.
- **Consequence.** It gives standard errors of $\hat\mu$ that are too small, so confidence intervals are too narrow when $k$ is small.

---

## 5. Restricted maximum likelihood (REML)

**Idea.** Maximise the likelihood of error contrasts, that is, of linear combinations of $y$ whose distribution does not depend on $\mu$. Equivalently, integrate $\mu$ out of the likelihood with a flat prior. This removes the bias caused by estimating $\mu$.

**Restricted log-likelihood**

$$
\ell_R(\tau^2) = -\frac{1}{2} \left[ \sum_i \log(v_i + \tau^2) + \log \sum_i w_i + \sum_i w_i (y_i - \hat\mu)^2 \right] + \text{const},
$$

where $\hat\mu = \hat\mu(\tau^2)$ is the weighted mean from Section 2. The extra term $\log \sum_i w_i$ (that is, $\log|X^\top W X|$) is what separates REML from ML.

**Where $\log \sum_i w_i$ comes from.** Integrate $\mu$ out of the full likelihood. Write $W = \sum_i w_i$ with $w_i = 1/(v_i + \tau^2)$. The full likelihood is

$$
L(\mu, \tau^2) \propto \prod_i (v_i + \tau^2)^{-1/2} \exp\Big\{ -\tfrac{1}{2} \sum_i w_i (y_i - \mu)^2 \Big\}.
$$

*Step 1: split the sum of squares around $\hat\mu$.* The cross term vanishes because $\sum_i w_i (y_i - \hat\mu) = 0$, so

$$
\sum_i w_i (y_i - \mu)^2 = \sum_i w_i (y_i - \hat\mu)^2 + W (\hat\mu - \mu)^2 .
$$

*Step 2: integrate over $\mu$ with a flat prior.* Only the second part depends on $\mu$, and it is a normal kernel with variance $1/W$:

$$
\int_{-\infty}^{\infty} \exp\Big\{ -\tfrac{1}{2} W (\mu - \hat\mu)^2 \Big\}\, d\mu = \sqrt{2\pi / W}.
$$

*Step 3: collect the terms.*

$$
L_R(\tau^2) = \int L(\mu, \tau^2)\, d\mu \;\propto\; \prod_i (v_i + \tau^2)^{-1/2} \; W^{-1/2} \; \exp\Big\{ -\tfrac{1}{2} \sum_i w_i (y_i - \hat\mu)^2 \Big\}.
$$

Taking logs gives $\ell_R$ above. The factor $W^{-1/2}$ becomes $-\tfrac{1}{2} \log \sum_i w_i$. The same result, up to a constant, follows from the likelihood of the error contrasts $K^\top y$ with $K^\top X = 0$ (Harville 1977). In general it is $-\tfrac{1}{2}\log|X^\top V^{-1} X|$.

**What it does.** ML plugs in $\hat\mu$ as if $\mu$ were known. The term $-\tfrac{1}{2}\log W = \tfrac{1}{2}\log \operatorname{Var}(\hat\mu)$ accounts for the uncertainty in $\hat\mu$, that is, for the one degree of freedom used to estimate it. In the score it adds

$$
\frac{\partial}{\partial \tau^2}\Big( -\tfrac{1}{2}\log W \Big) = \frac{1}{2} \frac{\sum_i w_i^2}{\sum_i w_i},
$$

which is the extra term in the REML score equation below. This term produces the correction $+1/\sum_i w_i$ in $\hat\tau^2_{REML}$. It is the meta-analysis version of dividing by $n - 1$ instead of $n$ when estimating a sample variance.

**Score equation**

$$
\frac{\partial \ell_R}{\partial \tau^2} = \frac{1}{2} \left[ \sum_i w_i^2 (y_i - \hat\mu)^2 - \sum_i w_i + \frac{\sum_i w_i^2}{\sum_i w_i} \right] = 0.
$$

This gives the fixed-point form

$$
\hat\tau^2_{REML} = \frac{\sum_i w_i^2 \left[ (y_i - \hat\mu)^2 - v_i \right]}{\sum_i w_i^2} + \frac{1}{\sum_i w_i},
$$

solved iteratively and truncated at 0. Compared with ML, it adds the correction term $1 / \sum_i w_i = \operatorname{Var}(\hat\mu)$, which accounts for the uncertainty in $\hat\mu$.

**Matrix form** (general meta-regression with design matrix $X$ and $V = \operatorname{diag}(v_i + \tau^2)$). Define

$$
P = V^{-1} - V^{-1} X (X^\top V^{-1} X)^{-1} X^\top V^{-1}.
$$

Then

$$
\ell_R(\tau^2) = -\tfrac{1}{2} \left[ \log|V| + \log|X^\top V^{-1} X| + y^\top P y \right],
$$
$$
\frac{\partial \ell_R}{\partial \tau^2} = \tfrac{1}{2} \left[ y^\top P P y - \operatorname{tr}(P) \right],
\qquad
I_R(\tau^2) = \tfrac{1}{2} \operatorname{tr}(PP).
$$

The Fisher scoring update is $\tau^2 \leftarrow \tau^2 + \left[ y^\top P P y - \operatorname{tr}(P) \right] / \operatorname{tr}(PP)$.

**Properties**

- **Bias.** It is approximately unbiased for $\tau^2$, much less biased than ML when $k$ is small.
- **Recommendation.** It is recommended by many methodological reviews (e.g. Veroniki et al. 2016; Langan et al. 2019) as a default for continuous and dichotomous outcomes, often together with the Paule–Mandel estimator. It is the default in `metafor::rma()`.
- **Model comparison.** It is not suitable for likelihood-ratio tests (or AIC/BIC) between models with different fixed effects, i.e. different design matrices $X$. Use ML for those. The reason: REML is the likelihood of the error contrasts $K^\top y$, where $K$ is any full-rank matrix with $K^\top X = 0$. These contrasts remove $\mu$, or the meta-regression coefficients, from the data, but which contrasts they are depends on $X$. A model with a moderator has a different $X$, so its REML likelihood describes a different transformed dataset with fewer contrasts ($k - p$ instead of $k - 1$). Two such likelihoods are not on a common scale, and their ratio is not a valid test. Comparing models with the same $X$ and different variance structures, e.g. testing $\tau^2 = 0$, is fine with REML.

---

## 6. Side-by-side comparison

| | DL | ML | REML |
|---|---|---|---|
| Principle | Method of moments (matches $Q$ to $E[Q]$) | Maximises the full likelihood of $(\mu, \tau^2)$ | Maximises the likelihood of error contrasts ($\mu$ integrated out) |
| Distributional assumption | First two moments only | Normal random effects | Normal random effects |
| Weights used to estimate $\tau^2$ | Fixed-effect weights $1/v_i$ | $1/(v_i + \tau^2)$, iterated | $1/(v_i + \tau^2)$, iterated |
| Closed form | Yes | No (iterative) | No (iterative) |
| Small-$k$ bias | Positive near 0 (truncation); negative when $\tau^2$ is large | Negative (ignores df for $\mu$) | Approximately unbiased |
| Use for model comparison (LRT/AIC with different $X$) | — | Yes | No (only with the same $X$) |
| Software defaults | `meta`, `netmeta`, RevMan (historically) | — | `metafor::rma()`, `meta` (recent versions) |

Relations worth remembering:

- **ML vs REML:** $\hat\tau^2_{REML}$ is roughly $\hat\tau^2_{ML}$ plus $\operatorname{Var}(\hat\mu)$; the correction matters most when $k$ is small.
- **DL vs iterative estimators:** DL is the first step of the Paule–Mandel iteration started at $\tau^2 = 0$ (DerSimonian & Kacker 2007). It is usually close to REML when heterogeneity is small, and tends to fall below it when heterogeneity is large and study sizes differ.
- **All three are truncated at 0.** They agree exactly when $Q \le k - 1$ and all give $\hat\tau^2 = 0$. The ML and REML estimates are 0 when their score at 0 is negative.

---

## 7. Inference on $\mu$ after estimating $\tau^2$

Plugging $\hat\tau^2$ into the weights gives

$$
\hat\mu = \frac{\sum_i \hat w_i y_i}{\sum_i \hat w_i}, \qquad
\widehat{SE}(\hat\mu) = \Big( \sum_i \hat w_i \Big)^{-1/2}, \qquad
\hat w_i = \frac{1}{v_i + \hat\tau^2}.
$$

The Wald CI $\hat\mu \pm 1.96\, \widehat{SE}$ ignores the uncertainty in $\hat\tau^2$, so its coverage is below 95% when $k$ is small. The Hartung–Knapp–Sidik–Jonkman (HKSJ) adjustment rescales the SE and uses a $t_{k-1}$ quantile; it is often recommended with REML or Paule–Mandel.

The uncertainty in $\tau^2$ itself can be expressed by:

- the Q-profile or generalised Q method (Viechtbauer 2007);
- profile-likelihood intervals (for ML or REML).

---

## 8. In R

```r
library(metafor)

## yi = effect estimates, vi = within-study variances
fit_dl   <- rma(yi, vi, method = "DL")
fit_ml   <- rma(yi, vi, method = "ML")
fit_reml <- rma(yi, vi, method = "REML")          # default
fit_hksj <- rma(yi, vi, method = "REML", test = "knha")

c(DL = fit_dl$tau2, ML = fit_ml$tau2, REML = fit_reml$tau2)
confint(fit_reml)                                  # Q-profile CI for tau^2

## meta / netmeta
# meta::metagen(TE, seTE, method.tau = "REML")    # "DL", "ML", "REML", "PM", ...
# netmeta::netmeta(..., method.tau = "REML")      # default "DL"; "ML" and "REML" also available
```

---

## 9. Key references

- DerSimonian R, Laird N. Meta-analysis in clinical trials. *Control Clin Trials* 1986;7:177–188.
- DerSimonian R, Kacker R. Random-effects model for meta-analysis of clinical trials: an update. *Contemp Clin Trials* 2007;28:105–114.
- Harville DA. Maximum likelihood approaches to variance component estimation and to related problems. *J Am Stat Assoc* 1977;72:320–338.
- Hardy RJ, Thompson SG. A likelihood approach to meta-analysis with random effects. *Stat Med* 1996;15:619–629.
- Viechtbauer W. Bias and efficiency of meta-analytic variance estimators in the random-effects model. *J Educ Behav Stat* 2005;30:261–293.
- Viechtbauer W. Confidence intervals for the amount of heterogeneity in meta-analysis. *Stat Med* 2007;26:37–52.
- Veroniki AA, et al. Methods to estimate the between-study variance and its uncertainty in meta-analysis. *Res Synth Methods* 2016;7:55–79.
- Langan D, et al. A comparison of heterogeneity variance estimators in simulated random-effects meta-analyses. *Res Synth Methods* 2019;10:83–98.
