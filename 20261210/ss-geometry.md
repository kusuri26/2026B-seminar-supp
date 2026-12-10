# Geometry of Total SS = Within SS + Between SS

ANOVA and linear regression share one picture. The data form a vector in $\mathbb{R}^n$, and fitting the model is an **orthogonal projection** onto a subspace. Because the residual is perpendicular to the fitted part, their squared lengths add up exactly. This is Pythagoras' theorem, and it is the reason sums of *squares* are used.

---

## 1. Data as a vector

In both models, stack all $n$ responses into one vector $\mathbf y\in\mathbb R^n$ and let $\mathbf 1=(1,\dots,1)^\top\in\mathbb R^n$. Each sum of squares is then a **squared length**, $\|\mathbf v\|^2=\sum_i v_i^2$. What differs between the two models is how the observations are indexed and what the fitted vector $\hat{\mathbf y}$ looks like.

### 1.1 Linear regression

**Data.** $(x_{i1},\dots,x_{ip},y_i)$ for $i=1,\dots,n$.

$$
\mathbf y=(y_1,\dots,y_n)^\top,\qquad
\bar y=\frac1n\sum_{i=1}^n y_i,\qquad
\bar y\,\mathbf 1=(\bar y,\dots,\bar y)^\top .
$$

**Fitted vector.** Each fitted value is different and comes from the least-squares line (or plane):

$$
\hat{\mathbf y}=(\hat y_1,\dots,\hat y_n)^\top,\qquad
\hat y_i=b_0+b_1x_{i1}+\dots+b_px_{ip}.
$$

**Sums of squares as squared lengths.**

| Quantity | Vector | Squared length |
|---|---|---|
| Total | $\mathbf y-\bar y\mathbf 1$ | $\displaystyle\sum_{i=1}^n (y_i-\bar y)^2$ = Total SS |
| Regression | $\hat{\mathbf y}-\bar y\mathbf 1$ | $\displaystyle\sum_{i=1}^n (\hat y_i-\bar y)^2$ = Reg SS |
| Residual | $\mathbf y-\hat{\mathbf y}=\mathbf e$ | $\displaystyle\sum_{i=1}^n (y_i-\hat y_i)^2$ = Res SS |

**Simple regression** ($p=1$). Since $\hat y_i-\bar y=b(x_i-\bar x)$,

$$
\hat{\mathbf y}-\bar y\mathbf 1=b\,(\mathbf x-\bar x\mathbf 1),\qquad
\text{Reg SS}=b^2\|\mathbf x-\bar x\mathbf 1\|^2=b^2S_{xx}=\frac{S_{xy}^2}{S_{xx}} .
$$

So the regression vector always points along the centered $\mathbf x$, and only its length $|b|\sqrt{S_{xx}}$ depends on $\mathbf y$.

### 1.2 One-way ANOVA with $k$ groups

**Data.** $y_{ij}$ is observation $j$ in group $i$, for $i=1,\dots,k$ and $j=1,\dots,n_i$, with $n=n_1+\dots+n_k$. Stack the groups one after another:

$$
\mathbf y=(\underbrace{y_{11},\dots,y_{1n_1}}_{\text{group }1},\ \underbrace{y_{21},\dots,y_{2n_2}}_{\text{group }2},\ \dots,\ \underbrace{y_{k1},\dots,y_{kn_k}}_{\text{group }k})^\top\in\mathbb R^n .
$$

There are two kinds of mean:

$$
\bar y_i=\frac1{n_i}\sum_{j=1}^{n_i}y_{ij}\quad(\text{group mean}),\qquad
\bar y=\frac1n\sum_{i=1}^k\sum_{j=1}^{n_i}y_{ij}=\sum_{i=1}^k\frac{n_i}{n}\bar y_i\quad(\text{grand mean}).
$$

**Fitted vector.** Every observation is fitted by its own group mean, so $\hat{\mathbf y}$ is constant within each block:

$$
\hat{\mathbf y}=(\underbrace{\bar y_1,\dots,\bar y_1}_{n_1},\ \underbrace{\bar y_2,\dots,\bar y_2}_{n_2},\ \dots,\ \underbrace{\bar y_k,\dots,\bar y_k}_{n_k})^\top
=\sum_{i=1}^k\bar y_i\,\mathbf d_i ,
$$

where $\mathbf d_i$ is the indicator vector of group $i$ (1 for members of group $i$, 0 otherwise).

**Sums of squares as squared lengths.**

| Quantity | Vector | Entry for $(i,j)$ | Squared length |
|---|---|---|---|
| Total | $\mathbf y-\bar y\mathbf 1$ | $y_{ij}-\bar y$ | $\displaystyle\sum_{i=1}^k\sum_{j=1}^{n_i}(y_{ij}-\bar y)^2$ = Total SS |
| Between | $\hat{\mathbf y}-\bar y\mathbf 1$ | $\bar y_i-\bar y$ | $\displaystyle\sum_{i=1}^k n_i(\bar y_i-\bar y)^2$ = Between SS |
| Within | $\mathbf y-\hat{\mathbf y}$ | $y_{ij}-\bar y_i$ | $\displaystyle\sum_{i=1}^k\sum_{j=1}^{n_i}(y_{ij}-\bar y_i)^2$ = Within SS |

The between vector repeats $\bar y_i-\bar y$ exactly $n_i$ times. That is why the factor $n_i$ appears in Between SS.

**Example** ($k=2$, $n_1=n_2=2$): groups $\{1,3\}$ and $\{5,7\}$.

$$
\mathbf y=(1,3,5,7)^\top,\quad \bar y_1=2,\ \bar y_2=6,\ \bar y=4,\quad
\hat{\mathbf y}=(2,2,6,6)^\top,\quad \bar y\mathbf 1=(4,4,4,4)^\top .
$$

### 1.3 Consistency: one-way ANOVA is linear regression with $k-1$ dummy variables

The two settings are not merely analogous: ANOVA **is** a linear regression with a particular choice of covariates.

**Dummy coding.** Take group 1 as the reference group and define $p=k-1$ covariates

$$
x_{ij,2}=\mathbb 1\{i=2\},\quad x_{ij,3}=\mathbb 1\{i=3\},\quad\dots,\quad x_{ij,k}=\mathbb 1\{i=k\}.
$$

The regression model and the ANOVA model then describe the same group means:

$$
\underbrace{y_{ij}=\beta_0+\beta_2x_{ij,2}+\dots+\beta_kx_{ij,k}+\varepsilon_{ij}}_{\text{regression}}
\qquad\Longleftrightarrow\qquad
\underbrace{y_{ij}=\mu+\alpha_i+\varepsilon_{ij}}_{\text{ANOVA}},
$$

| Group | $x_2,\dots,x_k$ | Mean in regression | Mean in ANOVA |
|---|---|---|---|
| 1 | $0,\dots,0$ | $\beta_0$ | $\mu_1=\mu+\alpha_1$ |
| $i\ge2$ | $1$ in position $i$, $0$ elsewhere | $\beta_0+\beta_i$ | $\mu_i=\mu+\alpha_i$ |

so $\beta_0=\mu_1$ and $\beta_i=\mu_i-\mu_1$ (the difference from the reference group).

**Same column space, hence same projection.** The regression design matrix is $X_{\rm R}=[\mathbf 1,\mathbf d_2,\dots,\mathbf d_k]$, and the ANOVA design matrix is $X_{\rm A}=[\mathbf d_1,\dots,\mathbf d_k]$. Because $\mathbf 1=\mathbf d_1+\dots+\mathbf d_k$, each set of columns can be written using the other, so

$$
\mathcal C(X_{\rm R})=\mathcal C(X_{\rm A})=\{\text{vectors that are constant within each group}\},\qquad \dim=k .
$$

Least squares projects $\mathbf y$ onto the same subspace in both cases, so it gives the same fitted vector:

$$
\hat{\mathbf y}_{\rm R}=\hat{\mathbf y}_{\rm A}=(\bar y_1,\dots,\bar y_1,\ \dots,\ \bar y_k,\dots,\bar y_k)^\top,
\qquad b_0=\bar y_1,\quad b_i=\bar y_i-\bar y_1 .
$$

**Everything in the decomposition therefore coincides.**

| Linear regression ($p=k-1$ dummies) | | One-way ANOVA ($k$ groups) |
|---|---|---|
| Total SS $=\sum(y_i-\bar y)^2$ | $=$ | Total SS |
| Reg SS $=\sum(\hat y_i-\bar y)^2$ | $=$ | Between SS $=\sum_i n_i(\bar y_i-\bar y)^2$ |
| Res SS $=\sum(y_i-\hat y_i)^2$ | $=$ | Within SS $=\sum_i\sum_j(y_{ij}-\bar y_i)^2$ |
| df: $p$, $\ n-p-1$ | $=$ | df: $k-1$, $\ n-k$ |
| $R^2=$ Reg SS / Total SS | $=$ | Between SS / Total SS ($=\eta^2$) |
| overall $F$ test of $H_0:\beta_2=\dots=\beta_k=0$ | $=$ | $F$ test of $H_0:\mu_1=\dots=\mu_k$ |

Geometrically there is only **one** right triangle: the same $\mathbf y$, the same model space, the same foot of the perpendicular.

**Example** ($k=3$): groups $\{1,3\}$, $\{5,7\}$, $\{2,4\}$, so $\bar y_1=2$, $\bar y_2=6$, $\bar y_3=3$, $\bar y=11/3$.

- Regression on the dummies $x_2,x_3$: $b_0=2$, $b_2=4$, $b_3=1$, so $\hat{\mathbf y}=(2,2,6,6,3,3)^\top$, exactly the group means.
- Reg SS $=2\big[(2-\tfrac{11}3)^2+(6-\tfrac{11}3)^2+(3-\tfrac{11}3)^2\big]=\tfrac{52}{3}\approx17.33=$ Between SS.
- Res SS $=6=$ Within SS, and Total SS $=\tfrac{70}{3}\approx23.33=17.33+6$.
- $F=\dfrac{(52/3)/2}{6/3}=4.33$ in both analyses.

For $k=2$ this reduces to simple regression on a single 0/1 variable: $b=\bar y_2-\bar y_1$, and the $t$ test of $b=0$ is the two-sample $t$ test ($t^2=F$).

**Caution: dummies, not a numeric group code.** If the groups are coded as one numeric variable $g=1,2,3$ and $y$ is regressed on $g$, the model space becomes $\operatorname{span}\{\mathbf 1,\mathbf g\}$ ($\dim 2<k$). That forces the group means onto a straight line, so it is a different projection. In the example it gives $\hat{\mathbf y}=(3.17,3.17,3.67,3.67,4.17,4.17)^\top$ and Reg SS $=1\neq17.33$. The two analyses agree only when the model space contains every vector that is constant within groups, that is, when $k-1$ dummies (or any equivalent coding) are used.

### 1.4 The common decomposition

In both models the vectors add up, because the middle term cancels:

$$
\underbrace{\mathbf y-\bar y\mathbf 1}_{\text{Total}}
=\underbrace{(\hat{\mathbf y}-\bar y\mathbf 1)}_{\text{Between / Reg}}
+\underbrace{(\mathbf y-\hat{\mathbf y})}_{\text{Within / Res}} .
$$

Elementwise this reads $y_i-\bar y=(\hat y_i-\bar y)+(y_i-\hat y_i)$ in regression and $y_{ij}-\bar y=(\bar y_i-\bar y)+(y_{ij}-\bar y_i)$ in ANOVA.

Adding the vectors is automatic. Their **squared lengths** add up only because the two pieces on the right are **perpendicular**, which Sections 2 and 3 explain.

---

## 2. The model subspace and projections

Let $X$ be the design matrix. The model says $\mathrm E(\mathbf y)\in\mathcal C(X)$, the column space of $X$.

| | ANOVA ($k$ groups) | Linear regression ($p$ covariates) |
|---|---|---|
| Columns of $X$ | group indicators $\mathbf d_1,\dots,\mathbf d_k$ | $\mathbf 1,\mathbf x_1,\dots,\mathbf x_p$ |
| $\dim\mathcal C(X)$ | $k$ | $p+1$ |
| Fitted value $\hat y_{ij}$ or $\hat y_i$ | group mean $\bar y_i$ | $b_0+b_1x_{i1}+\dots+b_px_{ip}$ |

In both cases $\mathbf 1\in\mathcal C(X)$: in ANOVA $\mathbf 1=\sum_i\mathbf d_i$, and in regression $\mathbf 1$ is a column of $X$.

Least squares picks the point of $\mathcal C(X)$ **closest** to $\mathbf y$, which is the orthogonal projection:

$$
\hat{\mathbf y}=H\mathbf y,\qquad H=X(X^\top X)^{-1}X^\top \quad(\text{hat matrix}),
$$

$$
\bar y\,\mathbf 1=P_1\mathbf y,\qquad P_1=\tfrac1n\mathbf 1\mathbf 1^\top .
$$

The two subspaces are nested, $\operatorname{span}\{\mathbf 1\}\subset\mathcal C(X)\subset\mathbb R^n$, so $\mathbb R^n$ splits into three mutually orthogonal pieces:

$$
\mathbb R^n=\underbrace{\operatorname{span}\{\mathbf 1\}}_{\dim 1}
\;\oplus\;\underbrace{\mathcal C(X)\ominus\operatorname{span}\{\mathbf 1\}}_{\text{Between / Reg}}
\;\oplus\;\underbrace{\mathcal C(X)^\perp}_{\text{Within / Res}} .
$$

- $\hat{\mathbf y}-\bar y\mathbf 1=(H-P_1)\mathbf y$ lies in $\mathcal C(X)$ and is orthogonal to $\mathbf 1$.
- $\mathbf y-\hat{\mathbf y}=(I-H)\mathbf y$ lies in $\mathcal C(X)^\perp$.

The two vectors live in orthogonal subspaces, so they are perpendicular.

---

## 3. The picture: a right triangle

Put the origin at $\bar y\mathbf 1$ and look at the plane spanned by the data vector and its projection:

![Right-triangle geometry of Total SS = Between SS + Within SS](ss-geometry.png)

*Figure. The fit $\hat{\mathbf y}$ is the perpendicular foot of $\mathbf y$ on the model space; the three vectors form a right triangle.*

The right angle at $\hat{\mathbf y}$ gives

$$
\boxed{\;\|\mathbf y-\bar y\mathbf 1\|^2=\|\hat{\mathbf y}-\bar y\mathbf 1\|^2+\|\mathbf y-\hat{\mathbf y}\|^2\;}
\quad\Longleftrightarrow\quad
\text{Total SS}=\text{Between SS}+\text{Within SS}.
$$

### Why the angle is $90^\circ$: the cross term

$$
(\hat{\mathbf y}-\bar y\mathbf 1)^\top(\mathbf y-\hat{\mathbf y})=0 .
$$

- **In general:** the normal equations $X^\top(\mathbf y-\hat{\mathbf y})=\mathbf 0$ say the residual is orthogonal to every column of $X$, and so to every vector in $\mathcal C(X)$, including $\hat{\mathbf y}-\bar y\mathbf 1$.
- **ANOVA:** residuals sum to zero within each group, and $\bar y_i-\bar y$ is constant within each group:
$$\sum_i(\bar y_i-\bar y)\underbrace{\sum_j(y_{ij}-\bar y_i)}_{=0}=0.$$
- **Simple regression:** $\sum_i e_i=0$ and $\sum_i x_ie_i=0$, so $\sum_i(\hat y_i-\bar y)e_i=b\sum_i(x_i-\bar x)e_i=0$.

---

## 4. Angles: $R^2$ and the $F$ statistic

Let $\theta$ be the angle between the total vector $\mathbf y-\bar y\mathbf 1$ and the fitted vector $\hat{\mathbf y}-\bar y\mathbf 1$. Then

$$
\text{Between SS}=\text{Total SS}\cdot\cos^2\theta,\qquad
\text{Within SS}=\text{Total SS}\cdot\sin^2\theta .
$$

**Coefficient of determination**

$$
R^2=\frac{\text{Between SS}}{\text{Total SS}}=\cos^2\theta .
$$

In simple regression, $\hat{\mathbf y}-\bar y\mathbf 1=b(\mathbf x-\bar x\mathbf 1)$, so $\theta$ is also the angle between the centered $\mathbf x$ and the centered $\mathbf y$:

$$
r=\cos\theta=\frac{(\mathbf x-\bar x\mathbf 1)^\top(\mathbf y-\bar y\mathbf 1)}{\|\mathbf x-\bar x\mathbf 1\|\,\|\mathbf y-\bar y\mathbf 1\|},\qquad R^2=r^2 .
$$

A correlation coefficient is the cosine of an angle, which is why $|r|\le1$ (Cauchy–Schwarz).

**$F$ statistic**

$$
F=\frac{\text{Between SS}/(k-1)}{\text{Within SS}/(n-k)}=\frac{n-k}{k-1}\cot^2\theta .
$$

A small angle means the data point lies close to the model space, which gives a large $F$.

### Why the $F$ test uses a one-tailed p-value

The $F$ test looks only at the upper tail because any departure from $H_0$ makes $F$ larger, never smaller. One-tailed in $F$ does **not** mean one-sided in the means: the test detects differences in any direction.

**1. What $F$ measures.**

$$
\mathrm E(\text{Within MS})=\sigma^2,\qquad
\mathrm E(\text{Between MS})=\sigma^2+\frac{\sum_i n_i(\mu_i-\bar\mu)^2}{k-1}.
$$

The extra term is a sum of squares, so it is $\ge0$ and equals $0$ only when all $\mu_i$ are equal. Whatever the pattern of differences, it pushes Between MS up: under $H_0$, $F\approx1$; under $H_1$, in any direction, $F$ tends to be $>1$. The rejection region is therefore $\{F>F_{k-1,\,n-k,\,1-\alpha}\}$, and

$$
p=P\big(F_{k-1,\,n-k}\ge F_{\text{obs}}\big).
$$

**Proof of the two expectations.**

*Model.* $y_{ij}=\mu_i+\varepsilon_{ij}$ with $\varepsilon_{ij}$ independent, $\mathrm E(\varepsilon_{ij})=0$, $\mathrm{Var}(\varepsilon_{ij})=\sigma^2$ (normality is not needed here). Write

$$
\bar\varepsilon_i=\frac1{n_i}\sum_{j}\varepsilon_{ij},\qquad
\bar\varepsilon=\frac1n\sum_{i}\sum_j\varepsilon_{ij}=\sum_i\frac{n_i}{n}\bar\varepsilon_i,\qquad
\bar\mu=\sum_i\frac{n_i}{n}\mu_i ,
$$

so that $\bar y_i=\mu_i+\bar\varepsilon_i$ and $\bar y=\bar\mu+\bar\varepsilon$. Two facts are used repeatedly:

$$
\mathrm E(\bar\varepsilon_i^2)=\mathrm{Var}(\bar\varepsilon_i)=\frac{\sigma^2}{n_i},\qquad
\mathrm E(\bar\varepsilon^2)=\mathrm{Var}(\bar\varepsilon)=\frac{\sigma^2}{n}.
$$

*Within MS.* Within group $i$ the means $\mu_i$ cancel: $y_{ij}-\bar y_i=\varepsilon_{ij}-\bar\varepsilon_i$. Expanding the square and using $\sum_j\varepsilon_{ij}=n_i\bar\varepsilon_i$,

$$
\sum_{j=1}^{n_i}(y_{ij}-\bar y_i)^2=\sum_j\varepsilon_{ij}^2-2\bar\varepsilon_i\sum_j\varepsilon_{ij}+n_i\bar\varepsilon_i^2
=\sum_j\varepsilon_{ij}^2-n_i\bar\varepsilon_i^2 .
$$

Taking expectations,

$$
\mathrm E\Big[\sum_j(y_{ij}-\bar y_i)^2\Big]=n_i\sigma^2-n_i\cdot\frac{\sigma^2}{n_i}=(n_i-1)\sigma^2 .
$$

Summing over the $k$ groups gives $\mathrm E(\text{Within SS})=(n-k)\sigma^2$, hence

$$
\mathrm E(\text{Within MS})=\mathrm E\Big(\frac{\text{Within SS}}{n-k}\Big)=\sigma^2 .
$$

This holds whether or not $H_0$ is true, because the $\mu_i$ cancel.

*Between MS.* Now the means do not cancel:

$$
\bar y_i-\bar y=\underbrace{(\mu_i-\bar\mu)}_{\text{fixed}}+\underbrace{(\bar\varepsilon_i-\bar\varepsilon)}_{\text{random}} .
$$

Squaring, weighting by $n_i$ and summing,

$$
\text{Between SS}=\sum_i n_i(\mu_i-\bar\mu)^2
+2\sum_i n_i(\mu_i-\bar\mu)(\bar\varepsilon_i-\bar\varepsilon)
+\sum_i n_i(\bar\varepsilon_i-\bar\varepsilon)^2 .
$$

- The first term is a constant.
- The cross term has expectation $0$, since $\mathrm E(\bar\varepsilon_i-\bar\varepsilon)=0$.
- For the last term, use $\sum_i n_i\bar\varepsilon_i=n\bar\varepsilon$ (the same algebra as in the within step):
$$
\sum_i n_i(\bar\varepsilon_i-\bar\varepsilon)^2=\sum_i n_i\bar\varepsilon_i^2-n\bar\varepsilon^2,
\qquad
\mathrm E\Big[\sum_i n_i\bar\varepsilon_i^2-n\bar\varepsilon^2\Big]=\sum_i n_i\frac{\sigma^2}{n_i}-n\frac{\sigma^2}{n}=(k-1)\sigma^2 .
$$

Therefore

$$
\mathrm E(\text{Between SS})=(k-1)\sigma^2+\sum_i n_i(\mu_i-\bar\mu)^2,
\qquad
\mathrm E(\text{Between MS})=\sigma^2+\frac{\sum_i n_i(\mu_i-\bar\mu)^2}{k-1}. \qquad\blacksquare
$$

*Remarks.*

- The pattern "$(\text{number of terms})-1$" in both steps is the degrees-of-freedom count: one mean is estimated each time ($\bar y_i$ within a group, $\bar y$ across groups), and each estimated mean removes one $\sigma^2$.
- The expectations compare numerator and denominator *on average*; they do not give $\mathrm E(F)$ exactly. Under normality the exact statement is $F\sim F_{k-1,\,n-k}(\lambda)$, a noncentral $F$ with noncentrality $\lambda=\sum_i n_i(\mu_i-\bar\mu)^2/\sigma^2$. Its distribution is stochastically increasing in $\lambda$, and $\lambda=0$ exactly under $H_0$. This is the precise form of "any departure from $H_0$ makes $F$ larger", and it is why only the upper tail is used.

**2. Squaring has already absorbed the signs.** A two-sided $t$ test checks both $\bar y_1-\bar y_2>0$ and $<0$. ANOVA squares the deviations $\bar y_i-\bar y$, so both directions become positive contributions. With $k=2$ the two tests agree exactly:

$$
F=t^2,\qquad P\big(F_{1,\,n-2}\ge t_{\text{obs}}^2\big)=P\big(|T_{n-2}|\ge|t_{\text{obs}}|\big).
$$

The one-tailed $F$ p-value is the two-sided $t$ p-value. The $\chi^2$ test for a contingency table is upper-tail only for the same reason.

**3. What a small $F$ means.** $F$ close to $0$ means the group means agree more closely than chance would allow. That is not evidence that the means differ; if anything it suggests a problem:

- the data are "too good to be true" (Fisher used the lower tail this way to question Mendel's pea data);
- the within-group variance is inflated, for example by outliers or a missing covariate;
- the observations are not independent.

A lower-tail check can be a diagnostic, but it is not part of the test of $H_0:\mu_1=\dots=\mu_k$.

**4. In the geometry.** Since $F=\dfrac{n-k}{k-1}\cot^2\theta$, group differences in any direction tilt $\mathbf y-\bar y\mathbf 1$ toward the model space, which makes $\theta$ smaller and $F$ larger. Only "close to the model space" is evidence against $H_0$, so only one tail matters.

> **For the board:** ANOVA squares the deviations of the group means, so a difference in any direction makes $F$ larger. The upper tail of $F$ already covers every alternative: the $F$ test is one-tailed, but it tests an any-direction hypothesis.

---

## 5. Degrees of freedom are dimensions

Each sum of squares is the squared length of a projection onto a subspace, and its degrees of freedom are that subspace's dimension:

| | Subspace | ANOVA | Regression |
|---|---|---|---|
| Total | $\mathbf 1^\perp$ | $n-1$ | $n-1$ |
| Between / Reg | $\mathcal C(X)\ominus\operatorname{span}\{\mathbf 1\}$ | $k-1$ | $p$ |
| Within / Res | $\mathcal C(X)^\perp$ | $n-k$ | $n-p-1$ |

The dimensions add up: $n-1=(k-1)+(n-k)$, or $n-1=p+(n-p-1)$.

**Link to the distributions.** Suppose $\boldsymbol\varepsilon\sim N(\mathbf 0,\sigma^2I_n)$. Its distribution is spherically symmetric, so its projections onto orthogonal subspaces are independent, and the squared length of a projection onto a $d$-dimensional subspace is $\sigma^2\chi^2_d$. This is Cochran's theorem seen geometrically:

$$
\frac{\text{Within SS}}{\sigma^2}\sim\chi^2_{n-k},\qquad
\frac{\text{Between SS}}{\sigma^2}\overset{H_0}{\sim}\chi^2_{k-1},\qquad\text{independent}.
$$

Under $H_0$ the direction of $\mathbf y-\bar y\mathbf 1$ is uniformly distributed in the $(n-1)$-dimensional space. The distribution of $\theta$, and therefore of $F$, does not depend on $\sigma$.

---

## 6. Numerical check

### ANOVA: groups $\{1,3\}$ and $\{5,7\}$

$\mathbf y=(1,3,5,7)^\top$, $\bar y=4$, and the group means are $2$ and $6$.

| Vector | Entries | Squared length |
|---|---|---|
| $\mathbf y-\bar y\mathbf 1$ | $(-3,-1,\;1,\;3)$ | $20$ |
| $\hat{\mathbf y}-\bar y\mathbf 1$ | $(-2,-2,\;2,\;2)$ | $16$ |
| $\mathbf y-\hat{\mathbf y}$ | $(-1,\;1,-1,\;1)$ | $4$ |

- Inner product: $(-2)(-1)+(-2)(1)+(2)(-1)+(2)(1)=0$, so the angle is $90^\circ$.
- $20=16+4$.
- $R^2=\cos^2\theta=0.8$.
- $F=\dfrac{16/1}{4/2}=8=\dfrac{2}{1}\cdot\dfrac{0.8}{0.2}$.

### Simple regression: $\mathbf x=(1,2,3,4)$, $\mathbf y=(1,3,2,6)$

$\bar x=2.5$, $\bar y=3$, $S_{xx}=5$, $S_{xy}=7$, so $b=1.4$.

| Vector | Entries | Squared length |
|---|---|---|
| $\mathbf y-\bar y\mathbf 1$ | $(-2,\;0,-1,\;3)$ | $14$ |
| $\hat{\mathbf y}-\bar y\mathbf 1=b(\mathbf x-\bar x\mathbf 1)$ | $(-2.1,-0.7,\;0.7,\;2.1)$ | $9.8=b^2S_{xx}$ |
| $\mathbf y-\hat{\mathbf y}$ | $(0.1,\;0.7,-1.7,\;0.9)$ | $4.2$ |

- Inner product: $-0.21-0.49-1.19+1.89=0$.
- $14=9.8+4.2$.
- $R^2=r^2=0.7$.

---

## 7. Why squares and not absolute values

$\sum_i|v_i|$ is the $L_1$ length of a vector. Pythagoras holds only for the Euclidean ($L_2$) length, so with absolute values the right triangle no longer splits exactly. In the ANOVA example above:

$$
\underbrace{3+1+1+3}_{=8}\;\neq\;\underbrace{(1+1+1+1)}_{4}+\underbrace{(2+2+2+2)}_{8}.
$$

Choosing squares means choosing Euclidean geometry, and only Euclidean geometry gives the right triangle that ANOVA and regression are built on.

---

## 8. Summary for the board

**For the board:** "Fitting the model means dropping a perpendicular from the data onto the model space. The total, between and within vectors form a right triangle, so Total SS = Between SS + Within SS, and $R^2=\cos^2\theta$."
