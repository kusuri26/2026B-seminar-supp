# Type I, II and III Sums of Squares

## 1. The puzzle: one dataset, three ANOVA tables

A small made-up dataset ($n = 11$). There are two factors, A and B, each with two levels:

| | B1 | B2 |
|---|---|---|
| **A1** | 10, 12 (mean 11.0) | 14, 16, 15 (mean 15.0) |
| **A2** | 18, 20, 19, 21 (mean 19.5) | 17, 19 (mean 18.0) |

The cell sizes are unequal (2, 3, 4, 2): the design is **unbalanced**.

We fit the two-way ANOVA model with interaction, $y = \mu + A + B + A{\times}B + e$. Statistical software can print three different ANOVA tables for this one model.

**Type I ANOVA table** (terms entered in the order A → B → A×B)

| Source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| A | 1 | 85.527 | 85.527 | 54.43 | .0002 |
| B | 1 | 3.095 | 3.095 | 1.97 | .203 |
| A×B | 1 | 19.105 | 19.105 | 12.16 | .010 |
| Residual | 7 | 11.000 | 1.571 | | |
| Total | 10 | 118.727 | | | |

**Type II ANOVA table**

| Source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| A | 1 | 88.028 | 88.028 | 56.02 | .0001 |
| B | 1 | 3.095 | 3.095 | 1.97 | .203 |
| A×B | 1 | 19.105 | 19.105 | 12.16 | .010 |
| Residual | 7 | 11.000 | 1.571 | | |

**Type III ANOVA table**

| Source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| A | 1 | 83.526 | 83.526 | 53.15 | .0002 |
| B | 1 | 3.947 | 3.947 | 2.51 | .157 |
| A×B | 1 | 19.105 | 19.105 | 12.16 | .010 |
| Residual | 7 | 11.000 | 1.571 | | |

In every table, MS = SS/df and F = MS / MS(Residual), with $F \sim F_{1,7}$.

**Things to notice**
- The SS for A and for B change from table to table. The SS for A×B and the Residual line do not.
- Only the Type I table has a Total line, because only the Type I SS add up to the total: 85.527 + 3.095 + 19.105 + 11.000 = 118.727.

Why do the numbers differ? Each type answers a different question about A and B. The rest of this note explains what each question is and how each number is calculated.

## 2. The key idea: how much does a term reduce the residual SS?

Let **RSS(model)** be the residual sum of squares of a fitted model, $\sum_i (y_i-\hat y_i)^2$. It measures how much variation the model leaves unexplained. RSS(1) is the intercept-only model, so RSS(1) is the total SS.

Adding a term to a model can only lower the RSS. The **extra sum of squares** for A after B is how much the RSS drops when A is added to a model that already contains B:

$$
SS(A \mid B) = \mathrm{RSS}(B) - \mathrm{RSS}(A, B)
$$

Read $SS(A \mid B)$ as "the SS for A, adjusted for B": the part of the variation that A explains beyond what B already explains.

When A and B are related, which happens whenever the design is unbalanced, the answer depends on what A is adjusted for. Here $SS(A) = 85.527$, but $SS(A \mid B) = 88.028$.

## 3. The three types

Type I, II and III SS are all extra sums of squares. They differ only in **which other terms each term is adjusted for**.

| Type | Adjusts each term for | Also called |
|---|---|---|
| I | the terms entered **before** it | sequential |
| II | all other terms that **do not contain** it | hierarchical |
| III | **all** other terms | partial |

Type II follows the **marginality principle**: a main effect is never adjusted for an interaction that contains it.

For the two-factor model (entry order A → B → A×B), this gives:

| Term | Type I | Type II | Type III |
|---|---|---|---|
| A | $SS(A) = \mathrm{RSS}(1) - \mathrm{RSS}(A)$ | $SS(A\mid B) = \mathrm{RSS}(B) - \mathrm{RSS}(A,B)$ | $SS(A\mid B,AB) = \mathrm{RSS}(B,AB) - \mathrm{RSS}(A,B,AB)$ |
| B | $SS(B\mid A) = \mathrm{RSS}(A) - \mathrm{RSS}(A,B)$ | $SS(B\mid A) = \mathrm{RSS}(A) - \mathrm{RSS}(A,B)$ | $SS(B\mid A,AB) = \mathrm{RSS}(A,AB) - \mathrm{RSS}(A,B,AB)$ |
| A×B | $SS(AB\mid A,B)$ | same | same |

where $SS(AB\mid A,B) = \mathrm{RSS}(A,B) - \mathrm{RSS}(A,B,AB)$.

The Type III models RSS(B, AB) and RSS(A, AB) leave out a main effect but keep its interaction. They can only be fit with **sum-to-zero (effect) coding**, which is why Type III depends on how the factors are coded. In this note, A and B are coded ±1.

## 4. How the ANOVA tables in §1 were calculated

There are three steps:
1. Fit each model needed and record its RSS.
2. Subtract: the RSS of the smaller model minus the RSS of the larger model.
3. Divide by the full model's mean square error: $F = \dfrac{SS/\mathrm{df}}{\mathrm{RSS}_{\text{full}}/(n-p)} \sim F_{\mathrm{df},\,n-p}$, where $p$ is the number of parameters in the full model.

### Step 1: the RSS of each model

| Model | RSS |
|---|---|
| 1 (intercept only) | 118.727 |
| A | 33.200 |
| B | 118.133 |
| A, B | 30.105 |
| A, AB | 14.947 |
| B, AB | 94.526 |
| A, B, AB (full) | 11.000 |

§5 shows how to get these numbers by hand.

### Step 2: differences of RSS (each term has df = 1)

| Term | Type I (A → B → AB) | Type II | Type III |
|---|---|---|---|
| A | 118.727 − 33.200 = **85.527** | 118.133 − 30.105 = **88.028** | 94.526 − 11.000 = **83.526** |
| B | 33.200 − 30.105 = **3.095** | 33.200 − 30.105 = **3.095** | 14.947 − 11.000 = **3.947** |
| A×B | 30.105 − 11.000 = **19.105** | 19.105 | 19.105 |
| Sum | 107.727 (= regression SS) | 110.228 | 106.579 |

### Step 3: F tests

The full model has $p = 4$ parameters, so MS(Residual) = $11.000/(11-4) = 1.571$, and each $F = \dfrac{SS/1}{1.571}$. For example, for A under Type I, $F = 85.527/1.571 = 54.43$. These are the F values in the ANOVA tables of §1.

## 5. Calculating the RSS by hand

Step 2 and Step 3 are only subtraction and division. The work is in Step 1: getting the RSS of each model. There are two cases.

### (a) Models whose fitted values are group means: 1, A, B and the full model

The RSS is the sum of squared deviations from the group means.

- $\mathrm{RSS}(1)$: one group, the grand mean $\bar y = 181/11 = 16.455$.
  $$\mathrm{RSS}(1) = \sum y^2 - \frac{(\sum y)^2}{n} = 3097 - \frac{181^2}{11} = 3097 - 2978.273 = 118.727$$
- $\mathrm{RSS}(A)$: deviations from each A-level mean.
  - A1 = {10, 12, 14, 16, 15}, mean 13.4, SS = 23.2
  - A2 = {18, 20, 19, 21, 17, 19}, mean 19.0, SS = 10.0
  - $\mathrm{RSS}(A) = 23.2 + 10.0 = 33.2$
- $\mathrm{RSS}(B)$: deviations from each B-level mean.
  - B1 = {10, 12, 18, 20, 19, 21}, mean 16.667, SS = 103.333
  - B2 = {14, 16, 15, 17, 19}, mean 16.2, SS = 14.8
  - $\mathrm{RSS}(B) = 103.333 + 14.8 = 118.133$
- $\mathrm{RSS}(A,B,AB)$: the full model fits each cell mean, so its RSS is the within-cell SS.
  - (A1, B1) = {10, 12}, mean 11, SS = 2
  - (A1, B2) = {14, 16, 15}, mean 15, SS = 2
  - (A2, B1) = {18, 20, 19, 21}, mean 19.5, SS = 5
  - (A2, B2) = {17, 19}, mean 18, SS = 2
  - $\mathrm{RSS}(A,B,AB) = 2 + 2 + 5 + 2 = 11$

### (b) Models whose fitted values are not group means: (A, B), (A, AB) and (B, AB)

Because the design is unbalanced, these models must be fit by least squares. Solve the normal equations $X^\top X\,\hat\beta = X^\top y$, then use

$$
\mathrm{RSS} = \sum y^2 - \hat\beta^\top X^\top y .
$$

With ±1 coding ($a = \pm1$ for A, $b = \pm1$ for B, $ab = a \times b$), every entry of $X^\top X$ comes from a few sums, because $a^2 = b^2 = 1$, $a\cdot ab = b$ and $b\cdot ab = a$:

| Sum | Value | | Sum | Value |
|---|---|---|---|---|
| $n$ | 11 | | $\sum y$ | 181 |
| $\sum a$ | −1 | | $\sum a y$ | −47 |
| $\sum b$ | 1 | | $\sum b y$ | 19 |
| $\sum ab$ | −3 | | $\sum ab\, y$ | −65 |
| | | | $\sum y^2$ | 3097 |

*Example: model (A, B)*, $y = \mu + \alpha a + \beta b + e$. The normal equations are

$$
\begin{aligned}
11\mu - \alpha + \beta &= 181\\
-\mu + 11\alpha - 3\beta &= -47\\
\mu - 3\alpha + 11\beta &= 19
\end{aligned}
$$

with solution $\hat\mu = 617/38$, $\hat\alpha = -56/19$, $\hat\beta = -21/38$. Then

$$
\hat\beta^\top X^\top y = \tfrac{617}{38}(181) + \left(-\tfrac{56}{19}\right)(-47) + \left(-\tfrac{21}{38}\right)(19) = 3066.895,
$$

$$
\mathrm{RSS}(A,B) = 3097 - 3066.895 = 30.105 .
$$

The other two models work the same way:

| Model | Normal equations ($X^\top X \mid X^\top y$) | Solution | $\hat\beta^\top X^\top y$ | RSS |
|---|---|---|---|---|
| A, B | $\begin{pmatrix}11&-1&1\\-1&11&-3\\1&-3&11\end{pmatrix} \Big| \begin{pmatrix}181\\-47\\19\end{pmatrix}$ | $\tfrac{617}{38},\ -\tfrac{56}{19},\ -\tfrac{21}{38}$ | 3066.895 | 30.105 |
| A, AB | $\begin{pmatrix}11&-1&-3\\-1&11&1\\-3&1&11\end{pmatrix} \Big| \begin{pmatrix}181\\-47\\-65\end{pmatrix}$ | $\tfrac{301}{19},\ -\tfrac{103}{38},\ -\tfrac{51}{38}$ | 3082.053 | 14.947 |
| B, AB | $\begin{pmatrix}11&1&-3\\1&11&-1\\-3&-1&11\end{pmatrix} \Big| \begin{pmatrix}181\\19\\-65\end{pmatrix}$ | $\tfrac{609}{38},\ \tfrac{5}{38},\ -\tfrac{29}{19}$ | 3002.474 | 94.526 |

The models in (a) can be checked the same way: for example, the full model's normal equations give $\hat\beta^\top X^\top y = 3086$, and $3097 - 3086 = 11$.

## 6. Where the df comes from

A model with $p$ parameters (intercept included) fitted to $n$ observations has residual df $n - p$. The df of an extra SS is the difference between the residual df of the two models:

$$
\mathrm{df}\big[SS(A \mid B)\big] = (n - p_B) - (n - p_{A,B}) = p_{A,B} - p_B ,
$$

which is the number of parameters A adds.

**Why a factor with $k$ levels adds $k-1$ parameters.** A factor with $k$ levels has $k$ level means, but the intercept already fixes their overall level, so only $k-1$ of them are free. In the model it enters as $k-1$ coded columns, for example dummy variables with level 1 as the reference:

$$
y = \mu + \alpha_2 x_2 + \cdots + \alpha_k x_k + e, \qquad
x_j = \begin{cases} 1 & \text{level } j\\ 0 & \text{otherwise} \end{cases}
\quad (j = 2,\dots,k).
$$

Adding a $k$-th column $x_1$ would be redundant, because $x_1 + x_2 + \cdots + x_k = 1$ repeats the intercept.

| Term added | Parameters added = df |
|---|---|
| continuous covariate (e.g. age) | 1 |
| factor A with $k_A$ levels | $k_A - 1$ |
| factor B with $k_B$ levels | $k_B - 1$ |
| interaction A×B | $(k_A - 1)(k_B - 1)$, one product column for each pair of A and B columns |

In the 2×2 example, A, B and A×B each add one column, so each has df = 1. The full model has $p = 4$, so its residual df is $11 - 4 = 7$.

## 7. What the example shows

- **A×B is the last term entered,** so its SS (19.105) is the same under all three types.
- **Only Type I adds up to the regression SS** (107.727 = 118.727 − 11.000). Type II and Type III add up to other values.
- **Type I depends on the order.** Entering B first gives $SS(B) = 0.594$ and $SS(A \mid B) = 88.028$. That second value equals the Type II SS for A.
- **For B, Type I and Type II agree here,** because B is entered after A and before A×B, which is exactly what Type II adjusts for.
- **Type II and Type III differ for both main effects,** because the model contains A×B. Type III also adjusts A and B for the interaction.
- **The interaction is significant (p = .010).** By the rule in §9, the main-effect tests for A and B are then hard to interpret, and simple effects should be examined instead. For example, B1 vs B2 within A1 has a difference of means of 11.0 − 15.0 = −4.0; within A2 it is 19.5 − 18.0 = +1.5.

## 8. General properties

| | Type I | Type II | Type III |
|---|---|---|---|
| Depends on entry order | yes | no | no |
| Sums to the regression SS | always | not in general | not in general |
| Main effect when an interaction is present | depends on order | main effect assuming no interaction | main effect averaged over the other factor's levels |
| Depends on contrast coding | no | no | yes (needs sum-to-zero coding) |

- The last term entered gets the same SS under all three types.
- With no interaction terms, Type II = Type III.
- If the predictors are orthogonal (a balanced design), all three agree.

## 9. Which one to use

- **ANCOVA (comparing groups adjusted for covariates):** Type II or Type III. They are identical when there are no interactions.
- **Models with an interaction:** test the interaction first.
  - If it is not significant, interpret the main effects with Type II, or refit without the interaction.
  - If it is significant, look at simple effects (comparisons within each level) rather than main-effect tests.
- **Type I:** when there is a natural order of entry, for example confounders first and then the variable of interest.

## 10. Application: ANCOVA, $y = \alpha + \beta_1\,\mathrm{grp2} + \beta_2\,\mathrm{grp3} + \beta_3\,\mathrm{age} + \beta_4\,\mathrm{sex} + e$

Entry order: group → age → sex. There is no interaction, so Type II = Type III. The 3-level group factor adds the 2 columns grp2 and grp3, so its df is 2.

| Term (df) | Type I | Type II = Type III |
|---|---|---|
| group (2) | RSS(1) − RSS(group) | RSS(age, sex) − RSS(group, age, sex) |
| age (1) | RSS(group) − RSS(group, age) | RSS(group, sex) − RSS(group, age, sex) |
| sex (1) | RSS(group, age) − RSS(group, age, sex) | same as Type I |

- The group test adjusted for age and sex is
  $F = \dfrac{SS(\text{group}\mid \text{age},\text{sex})/2}{\mathrm{RSS}(\text{group},\text{age},\text{sex})/(n-5)} \sim F_{2,\,n-5}$.
  In the MAXFWT example this gives $F = 5.40$, $p = .0061$.
- The Type I SS for group ignores age and sex. It equals the between-group SS from a one-way ANOVA.

## 11. Software

| | Type I | Type II | Type III |
|---|---|---|---|
| R | `anova(lm(...))` | `car::Anova(model)` | `car::Anova(model, type = 3)` |
| SAS PROC GLM | default | `/ ss2` | default |
| SPSS | — | — | default |

- In R, Type III needs sum-to-zero contrasts: `options(contrasts = c("contr.sum", "contr.poly"))`.
- Any single extra SS can be tested by comparing two nested models directly:

```r
anova(lm(y ~ age + sex), lm(y ~ grp + age + sex))   # SS(group | age, sex) and its F test
```

The ANOVA tables in §1 can be reproduced in R:

```r
d <- data.frame(
  y = c(10,12, 14,16,15, 18,20,19,21, 17,19),
  A = factor(rep(c("A1","A1","A2","A2"), c(2,3,4,2))),
  B = factor(rep(c("B1","B2","B1","B2"), c(2,3,4,2)))
)
options(contrasts = c("contr.sum", "contr.poly"))
m <- lm(y ~ A * B, data = d)
anova(m)                     # Type I
car::Anova(m, type = 2)      # Type II
car::Anova(m, type = 3)      # Type III
```
