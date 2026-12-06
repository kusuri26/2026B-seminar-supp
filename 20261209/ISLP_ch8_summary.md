# ISLP Chapter 8: Tree-Based Methods

**Summary.** A decision tree splits the predictor space into simple rectangular regions and predicts the mean (regression) or the most common class (classification) of the training observations in each region. A single tree is easy to explain but has high variance and usually predicts worse than other methods. **Bagging, random forests, boosting and BART** combine many trees and greatly improve accuracy, at the cost of interpretability.

## 1. The basics of decision trees

### 1.1. Regression trees

**Prediction via stratification of the feature space.**

1. Divide the predictor space (the set of possible values of $X_1, \dots, X_p$) into $J$ distinct, non-overlapping regions $R_1, \dots, R_J$.
2. For every observation that falls into $R_j$, predict the **mean response** of the training observations in $R_j$.

The regions are high-dimensional rectangles (boxes) chosen to minimize

$$
\mathrm{RSS} = \sum_{j=1}^J \sum_{i \in R_j} \big(y_i - \hat y_{R_j}\big)^2,
\qquad \hat y_{R_j} = \text{mean of the } y_i \text{ in } R_j .
$$

![(a) a regression tree with three leaves; (b) the same tree as a partition of the (Years, Hits) plane](tree_partition.png)

(Simulated data with 263 players, in the spirit of ISLP's `Hitters` example. The first split, Years < 4.5, separates players with short careers; among the others, Hits < 117.7 splits again. Each leaf predicts the mean log salary of its region; the tree is drawn upside down, with the leaves (terminal nodes) at the bottom and the **internal nodes** at the splits.)

**Recursive binary splitting.** Considering every possible partition is computationally infeasible, so the tree is grown **top-down and greedily**:

- At each step, choose the predictor $X_j$ and cutpoint $s$ that split one region into $\lbrace X \mid X_j \lt s \rbrace$ and $\lbrace X \mid X_j \ge s \rbrace$ with the largest reduction in RSS:

$$
\min_{j,\, s} \left[ \sum_{i:\, x_i \in R_1(j, s)} (y_i - \hat y_{R_1})^2 + \sum_{i:\, x_i \in R_2(j, s)} (y_i - \hat y_{R_2})^2 \right].
$$

- "Greedy": the best split **at that step**, without looking ahead to splits that might lead to a better tree later.
- Repeat within the resulting regions until a stopping rule is met (e.g. no region has more than five observations).

**Tree pruning.** A large tree $T_0$ fits the training data well but overfits (high variance). Smaller trees have lower variance and are easier to interpret. Rather than stopping early (a weak split may be followed by a strong one), grow $T_0$ and **prune it back**.

**Cost complexity pruning** (weakest link pruning): for each $\alpha \ge 0$ there is a subtree $T \subset T_0$ that minimizes

$$
\sum_{m=1}^{|T|} \sum_{i:\, x_i \in R_m} \big(y_i - \hat y_{R_m}\big)^2 + \alpha\, |T|,
$$

where $|T|$ is the number of terminal nodes. $\alpha$ plays the role of $\lambda$ in the lasso: $\alpha = 0$ gives $T_0$, and larger $\alpha$ gives smaller trees. As $\alpha$ increases, branches are pruned in a nested, predictable way.

**Algorithm 8.1 (building a regression tree)**

1. Use recursive binary splitting to grow a large tree on the training data, stopping only when each terminal node has fewer than some minimum number of observations.
2. Apply cost complexity pruning to the large tree to obtain a sequence of best subtrees, as a function of $\alpha$.
3. Use $K$-fold cross-validation to choose $\alpha$: for each fold $k$, repeat steps 1–2 on all but the $k$-th fold and evaluate the mean squared prediction error on the $k$-th fold as a function of $\alpha$; average over folds and pick $\alpha$ that minimizes it.
4. Return the subtree from step 2 that corresponds to the chosen $\alpha$.

![Training, cross-validated and test MSE against the size of the pruned tree](tree_pruning.png)

(Simulated regression data, 300 training observations. Training MSE keeps falling as the tree grows, while cross-validated and test MSE are lowest for a medium-sized tree: cross-validation chooses 18 leaves, with test MSE 10.3, compared with 12.1 for the unpruned 300-leaf tree.)

### 1.2. Classification trees

Predict a **qualitative** response: each observation is assigned the **most commonly occurring class** in its region; the class proportions in the region are also of interest.

RSS is replaced by a measure of node impurity. With $\hat p_{mk}$ the proportion of training observations in region $m$ from class $k$:

| Criterion | Formula | Remarks |
|---|---|---|
| Classification error rate | $E = 1 - \max_k \hat p_{mk}$ | Not sensitive enough for growing trees |
| **Gini index** | $G = \sum_{k=1}^K \hat p_{mk}(1 - \hat p_{mk})$ | Small when the node is **pure** (all $\hat p_{mk}$ near 0 or 1) |
| **Entropy** (cross-entropy) | $D = -\sum_{k=1}^K \hat p_{mk} \log \hat p_{mk}$ | Numerically similar to the Gini index |

- **Growing**: use the Gini index or entropy (they reward node purity).
- **Pruning**: any of the three; the classification error rate is preferable if prediction accuracy of the final pruned tree is the goal.
- A split can yield two terminal nodes with the **same predicted class**: it is still useful, because it increases node purity (more certainty about the prediction).
- **Qualitative predictors** are split by assigning some of their levels to one branch and the rest to the other.

### 1.3. Trees versus linear models

$$
\text{Linear regression: } f(X) = \beta_0 + \sum_{j=1}^p X_j \beta_j,
$$
$$
\text{Regression tree: } f(X) = \sum_{m=1}^M c_m\, I(X \in R_m).
$$

- If the true relationship is close to **linear**, linear regression will usually outperform a tree.
- If it is **highly nonlinear and complex**, with interactions and threshold effects, a tree may do better.
- Compare by cross-validation or a validation set; interpretability and visualization may also favour a tree.

### 1.4. Advantages and disadvantages of trees

**Advantages**

- Very **easy to explain**, even easier than linear regression.
- Thought to mirror human decision-making more closely.
- Can be **displayed graphically** and interpreted by non-experts (especially if small).
- Handle **qualitative predictors** without dummy variables.

**Disadvantages**

- Generally **lower predictive accuracy** than other regression and classification methods.
- **Non-robust (high variance)**: a small change in the data can give a very different tree.

Aggregating many trees (Section 2) overcomes both disadvantages.

## 2. Bagging, random forests, boosting and Bayesian additive regression trees

All four are **ensemble methods**: they combine many simple "building block" models, here trees, into one potentially very powerful model.

### 2.1. Bagging

**Idea:** averaging reduces variance. Given $n$ independent observations each with variance $\sigma^2$, their mean has variance $\sigma^2/n$. We do not have many training sets, so we **bootstrap**: draw $B$ bootstrap samples, grow a tree $\hat f^{*b}$ on each (deep, **unpruned**: low bias, high variance) and average:

$$
\hat f_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^B \hat f^{*b}(x).
$$

- **Classification:** take a **majority vote** of the $B$ predicted classes.
- $B$ is not a critical parameter: a large $B$ does not overfit; use one large enough for the error to settle (e.g. $B = 100$ or more).

**Out-of-bag (OOB) error estimation.** Each bagged tree uses on average about **two-thirds** of the observations ($1 - (1 - 1/n)^n \approx 1 - e^{-1} \approx 0.632$). The remaining one-third are its **out-of-bag** observations. Predict observation $i$ using only the ($\approx B/3$) trees for which it was OOB, and average (or vote). The resulting OOB error is a valid estimate of the test error, essentially LOOCV for bagging, and comes **for free** without cross-validation.

**Variable importance.** Bagging improves accuracy but loses the single tree's interpretability. A summary of each predictor's importance:

- **Regression:** the total decrease in RSS due to splits over that predictor, averaged over the $B$ trees.
- **Classification:** the total decrease in the Gini index due to splits over that predictor, averaged over the $B$ trees.

### 2.2. Random forests

**Problem with bagging:** if there is one very strong predictor, most bagged trees use it in the top split, so the trees look alike and their predictions are **highly correlated**. Averaging correlated quantities reduces variance much less: for $B$ identically distributed quantities with variance $\sigma^2$ and pairwise correlation $\rho$,

$$
\mathrm{Var}\left(\frac1B \sum_{b=1}^B \hat f^{*b}(x)\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2 ,
$$

so the first term remains however large $B$ is.

**Random forests decorrelate the trees:** at **each split**, only a random sample of $m$ of the $p$ predictors is allowed as split candidates, with a fresh sample at every split.

- Typical choice $m \approx \sqrt p$ (classification) or $p/3$ (regression).
- On average $(p - m)/p$ of the splits do not even consider the strong predictor, so other predictors get a chance and the trees differ more.
- $m = p$ is bagging.
- Small $m$ helps most when there are many correlated predictors.
- Like bagging, random forests do not overfit as $B$ increases.

### 2.3. Boosting

Boosting also combines trees, but grows them **sequentially**: each tree is fitted to the **residuals** of the current model, using information from the previous trees. There is no bootstrap sampling; each tree is fitted to a modified version of the data. The model "learns slowly".

**Algorithm 8.2 (boosting for regression trees)**

1. Set $\hat f(x) = 0$ and $r_i = y_i$ for all $i$ in the training set.
2. For $b = 1, 2, \dots, B$, repeat:
   1. Fit a tree $\hat f^b$ with $d$ splits ($d + 1$ terminal nodes) to the training data $(X, r)$.
   2. Update $\hat f$ by adding in a shrunken version of the new tree: $\hat f(x) \leftarrow \hat f(x) + \lambda \hat f^b(x)$.
   3. Update the residuals: $r_i \leftarrow r_i - \lambda \hat f^b(x_i)$.
3. Output the boosted model

$$
\hat f(x) = \sum_{b=1}^B \lambda\, \hat f^b(x).
$$

**Tuning parameters**

| Parameter | Role | Typical values |
|---|---|---|
| Number of trees $B$ | Unlike bagging and random forests, boosting **can overfit** if $B$ is too large (slowly) | Choose by cross-validation |
| Shrinkage $\lambda$ | The learning rate: small $\lambda$ learns slowly and needs a large $B$ | 0.01 or 0.001 |
| Interaction depth $d$ | Number of splits per tree; controls the interaction order | Often $d = 1$ (**stumps**: an additive model) |

Small trees are often enough because each new tree accounts for what the previous ones missed; small trees also aid interpretability (stumps give an additive model).

![Test and out-of-bag error against the number of trees for bagging, random forest and boosting](ensembles.png)

(Simulated two-class data with 20 predictors, 500 training and 5000 test observations. A single tree, with depth chosen by cross-validation, has test error 0.256. With 500 trees: bagging 0.200, random forest ($m = 4 \approx \sqrt{20}$) 0.197, boosting with stumps and $\lambda = 0.1$ 0.234. The out-of-bag errors (dotted) track the test errors closely, and neither bagging nor the random forest gets worse as $B$ grows. Which ensemble wins depends on the problem and on tuning; here, with interactions among the informative predictors, stumps limit boosting.)

### 2.4. Bayesian additive regression trees (BART)

BART combines ideas from both: each tree is built from a **random** element (like bagging and random forests), and each tree tries to capture signal not yet accounted for by the current model (like boosting). The main novelty is **how new trees are generated**.

**Notation:** $K$ trees, $B$ iterations; $\hat f_k^b(x)$ is the prediction at $x$ of the $k$-th tree in the $b$-th iteration.

**Algorithm 8.3 (BART)**

1. Let $\hat f_1^1(x) = \hat f_2^1(x) = \cdots = \hat f_K^1(x) = \frac{1}{nK} \sum_{i=1}^n y_i$.
2. Compute $\hat f^1(x) = \sum_{k=1}^K \hat f_k^1(x) = \frac1n \sum_{i=1}^n y_i$.
3. For $b = 2, \dots, B$:
   1. For $k = 1, 2, \dots, K$:
      1. For $i = 1, \dots, n$, compute the **partial residual** $r_i = y_i - \sum_{k' \lt k} \hat f_{k'}^b(x_i) - \sum_{k' \gt k} \hat f_{k'}^{b-1}(x_i)$.
      2. Fit a new tree $\hat f_k^b$ to $r_i$ by randomly **perturbing** the $k$-th tree from the previous iteration, $\hat f_k^{b-1}$; perturbations that improve the fit are favoured.
   2. Compute $\hat f^b(x) = \sum_{k=1}^K \hat f_k^b(x)$.
4. Compute the mean after $L$ **burn-in** samples:

$$
\hat f(x) = \frac{1}{B - L} \sum_{b = L+1}^B \hat f^b(x).
$$

**Perturbations** of a tree: change its structure by adding or pruning branches, or change the prediction in each terminal node.

- The perturbations are modest, which **guards against overfitting**: each tree is only slightly changed, rather than fitted from scratch.
- It is a **Bayesian** method: the trees are draws from a posterior distribution, obtained by a Markov chain Monte Carlo algorithm. Besides the mean, the draws $\hat f^{L+1}(x), \dots, \hat f^B(x)$ give **quantiles** (uncertainty intervals).
- Works well out of the box with little tuning, e.g. $K = 200$, $B = 1000$, $L = 100$.

### 2.5. Summary of tree ensemble methods

| Method | How the trees are built | Combined by | Overfits as $B$ grows? | Main tuning |
|---|---|---|---|---|
| Bagging | Independently, on bootstrap samples; all $p$ predictors at each split | Average / majority vote | No | $B$ (not critical) |
| Random forest | Independently, on bootstrap samples; random $m$ of $p$ predictors at each split | Average / majority vote | No | $m$ ($\approx \sqrt p$), $B$ |
| Boosting | **Sequentially**, each fitted to the current residuals; no bootstrap | Weighted sum $\sum_b \lambda \hat f^b$ | Yes, slowly | $B$, $\lambda$, $d$ |
| BART | Sequentially, each a random **perturbation** of its previous version, fitted to partial residuals | Average of the sum of $K$ trees after burn-in | Little | $K$, $B$, $L$ (defaults work well) |

- **Bagging** and **random forests**: trees grown independently on random samples; random forests also decorrelate them by restricting the split candidates.
- **Boosting**: only the original data; trees grown successively in a "slow learning" approach.
- **BART**: only the original data; trees grown successively, each perturbed randomly to explore the model space and avoid local minima.
- In practice boosting and BART often perform best, but random forests are simple and very competitive, and all three usually far outperform a single tree.

## 3. Lab overview (Python, ISLP)

| Task | Tools |
|---|---|
| Classification tree (`Carseats`, `High` sales) | `DecisionTreeClassifier`, `plot_tree`, `export_text`, `log_loss`; pruning by `cost_complexity_pruning_path` and `GridSearchCV` over `ccp_alpha` |
| Regression tree (`Boston`) | `DecisionTreeRegressor`; pruning by cross-validation |
| Bagging and random forests (`Boston`) | `RandomForestClassifier`/`RandomForestRegressor` (`max_features = p` for bagging); `feature_importances_` |
| Boosting (`Boston`) | `GradientBoostingRegressor` (`n_estimators`, `learning_rate`, `max_depth`); partial dependence plots |
| BART (`Boston`) | `BART` from `ISLP.bart` (`burnin`, `ndraw`); variable inclusion counts |


