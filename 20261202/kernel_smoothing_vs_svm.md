# Smoothing Kernels vs SVM Kernels

**Summary.** The word "kernel" is used for two different objects in ISLP. In **local regression and kernel smoothing** (Chapter 7), a kernel is a **weight function**: it says how much each observation counts when estimating $f(x_0)$. In **support vector machines** (Chapter 9), a kernel is a **similarity function** that replaces the inner product $\langle x_i, x_{i'} \rangle$, so that a linear method becomes nonlinear. They sometimes share a formula (the Gaussian / radial kernel), but they play different roles.

## 1. Smoothing kernel: a weight

$$
w_i(x_0) = K\!\left(\frac{x_i - x_0}{h}\right)
$$

- **Input:** one number, the scaled distance between the observation $x_i$ and the target point $x_0$; $h$ is the **bandwidth**.
- **Role:** the weight of observation $(x_i, y_i)$ in the fit at $x_0$:

$$
\hat f(x_0) = \frac{\sum_i K\big((x_i - x_0)/h\big)\, y_i}{\sum_i K\big((x_i - x_0)/h\big)}
\quad\text{(local constant)},
\qquad
\min_{\beta_0, \beta_1} \sum_i w_i(x_0)\,\big(y_i - \beta_0 - \beta_1 x_i\big)^2
\quad\text{(local linear)}.
$$

- **Requirements:** $K(u) \ge 0$, symmetric, largest at $u = 0$ and decreasing in $|u|$, usually $\int K(u)\,du = 1$.
- **Local:** observations far from $x_0$ get little or no weight.
- **Examples:** Epanechnikov $\tfrac34(1 - u^2)$, tricube $\tfrac{70}{81}(1 - |u|^3)^3$, Gaussian $\tfrac{1}{\sqrt{2\pi}}e^{-u^2/2}$.
- **Tuning:** the bandwidth $h$ (or span $s$); the shape of $K$ matters little.

## 2. SVM kernel: a similarity (an inner product)

$$
K(x_i, x_{i'})
$$

- **Input:** two observations' whole predictor vectors.
- **Role:** the support vector classifier depends on the data only through inner products:

$$
f(x) = \beta_0 + \sum_{i=1}^n \alpha_i \langle x, x_i \rangle .
$$

  Replacing $\langle x, x_i \rangle$ by $K(x, x_i)$ gives the **support vector machine**

$$
f(x) = \beta_0 + \sum_{i \in \mathcal S} \alpha_i K(x, x_i),
$$

  where $\mathcal S$ is the set of **support vectors** ($\alpha_i = 0$ for the others) and the $\alpha_i$ are **estimated** by solving the SVM optimization problem.
- **Kernel trick:** a valid kernel satisfies $K(x, x') = \langle \varphi(x), \varphi(x') \rangle$ for some (possibly infinite-dimensional) feature map $\varphi$. The SVM is then a linear classifier in the enlarged feature space, i.e. a **nonlinear** boundary in the original space, without ever computing $\varphi$.

![Kernel trick: (a) two classes on a line that no single cut separates; (b) after mapping x to (x, x²) a straight line separates them](kernel_trick.png)

(Simulated: class +1 when $|x| \lt 1$. In the feature space $\varphi(x) = (x, x^2)$ the classes are separated by the line $x^2 = 1$, which is a quadratic boundary in the original $x$. A degree-2 polynomial kernel $K(x, x') = (1 + x x')^2 = \langle \varphi(x), \varphi(x') \rangle$, for a suitably scaled $\varphi$, fits such boundaries while computing only $K$.)
- **Requirement (Mercer's condition):** for any data set, the $n \times n$ matrix $[K(x_i, x_{i'})]$ is **positive semi-definite**. $K$ need not be non-negative, peaked, local or integrate to 1.
- **Examples:**

| Kernel | $K(x_i, x_{i'})$ | Local? |
|---|---|---|
| Linear | $\sum_{j=1}^p x_{ij} x_{i'j}$ | No (can be negative) |
| Polynomial of degree $d$ | $\big(1 + \sum_{j=1}^p x_{ij} x_{i'j}\big)^d$ | No |
| Radial (Gaussian) | $\exp\big(-\gamma \sum_{j=1}^p (x_{ij} - x_{i'j})^2\big)$ | Yes: larger $\gamma$ is more local |

- **Tuning:** the kernel's parameters ($d$, $\gamma$) and the cost $C$, by cross-validation.

![SVMs with linear, polynomial and radial kernels on the same two-class data](svm_kernels_2d.png)

(Simulated: 160 points, class +1 inside a circle of radius 1.6 (dotted), 5% of labels flipped; $C = 1$ for all three. Background: the fitted decision function $f(x)$, blue on the class +1 side and orange on the class −1 side, fading to white near the boundary; solid line: the boundary $f(x) = 0$; dashed lines: the margins $f(x) = \pm 1$; dark-outlined points: support vectors. The **linear** kernel cannot represent a circular boundary and predicts class −1 everywhere (training error 0.33, with 110 of the 160 points as support vectors); the **polynomial** ($d = 3$, error 0.06) and **radial** ($\gamma = 1$, error 0.07) kernels recover the circle with far fewer support vectors.)

![The same data in 3D: (a) lifted to (X1, X2, X1² + X2²), where a flat plane separates the classes; (b) the radial SVM's decision function as a surface](kernel_trick_3d.png)

- **(a) The kernel trick in 3D.** Each point of the circle data is lifted to $\varphi(x) = (X_1, X_2, X_1^2 + X_2^2)$. Points inside the circle (blue) now sit low and points outside (orange) sit high, so the **flat plane** $X_1^2 + X_2^2 = 2.56$ separates them: a linear boundary in the feature space is the circle $X_1^2 + X_2^2 = 1.6^2$ back in the original plane. A degree-2 polynomial kernel works in a feature space of this kind without computing $\varphi$.
- **(b) What the SVM fits.** The radial SVM's decision function $f(X_1, X_2) = \beta_0 + \sum_{i \in \mathcal S} \alpha_i K(x, x_i)$ drawn as a surface: a blue hill over the class +1 region, orange low ground elsewhere. Cutting it at height 0 gives the decision boundary, projected as the black curve on the floor next to the data.

## 3. Side by side

![(a) a smoothing kernel gives weights to the y-values near x0; (b) an SVM's decision function is a sum of kernel bumps at the support vectors with learned signed coefficients](weight_vs_similarity.png)

- **(a) Smoothing.** The yellow bump is the Gaussian kernel at $x_0 = 0.35$ ($h = 0.08$); dot size is each point's weight. The estimate $\hat f(x_0)$ is the weighted mean of the $y_i$: all weights are positive and fixed by the distance to $x_0$, and a new bump is placed at every $x_0$.
- **(b) SVM.** One-dimensional two-class data (ticks at the top: class +1; bottom: class −1); radial kernel, $\gamma = 30$. Each **support vector** (ringed; 20 of the 40 points here) adds a bump $\alpha_i y_i K(x, x_i)$ (thin curves): green ones push $f$ up, purple ones down, with heights $\alpha_i$ **learned** by the SVM. Their sum plus $\beta_0$ is the decision function (black); the predicted class is the sign of $f(x)$. Points that are not support vectors contribute nothing.

| | Smoothing kernel | SVM kernel |
|---|---|---|
| Written as | $K\big((x_i - x_0)/h\big)$ | $K(x_i, x_{i'})$ |
| Input | Scaled distance to the target point | Two predictor vectors |
| Output means | A **weight** for observation $i$ | A **similarity**: an inner product in a feature space |
| Required property | $\ge 0$, peaked, usually $\int K = 1$ | Positive semi-definite (Mercer) |
| Must be local? | Yes | No (linear and polynomial kernels are not) |
| Fitted function | $\hat f(x_0) = \sum_i w_i(x_0)\, y_i$: weights **fixed by the kernel**, acting on the $y_i$ | $f(x) = \beta_0 + \sum_{i \in \mathcal S} \alpha_i K(x, x_i)$: coefficients **estimated by optimization** |
| Which observations matter | Those near $x_0$ (different for each $x_0$) | The support vectors (the same for every $x$) |
| Main tuning | Bandwidth $h$ | Kernel parameter ($\gamma$, $d$) and cost $C$ |
| Typical use | Smoothing, local regression, density estimation | Nonlinear classification (also kernel ridge regression, kernel PCA) |
| Question it answers | "How much should this observation count **here**?" | "How **similar** are these two observations?" |

## 4. Where they meet

- The **Gaussian / radial** kernel has the same bell shape in both, with $\gamma$ playing the role of $1/(2h^2)$: a larger $\gamma$ (smaller $h$) gives a narrower bump and a more local, wigglier fit.
- Even then they are used differently: in smoothing the kernel values are the **weights on the $y_i$**; in an SVM they are **features** $K(x, x_i)$ combined with learned coefficients $\alpha_i$.
- Not every smoothing kernel is a valid SVM kernel: a bump-shaped weight need not give a positive semi-definite matrix. Conversely, the linear and polynomial SVM kernels are not weights at all.
