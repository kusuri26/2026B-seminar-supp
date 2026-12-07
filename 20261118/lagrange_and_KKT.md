# Lagrange Multipliers and KKT Conditions: A General Introduction

**Summary.** To optimize $f(x)$ subject to $g(x) = c$, solve $\nabla L = 0$ for $L = f - \lambda (g - c)$. At the optimum $\nabla f = \lambda \nabla g$ (tangency), and $\lambda = df^\ast/dc$ is the value of relaxing the constraint. For an inequality constraint $g(x) \le c$, the KKT conditions add $\mu \ge 0$ and complementary slackness $\mu\,(g(x^\ast)-c)=0$.

Sections marked (\*) are more advanced.

## 1. The problem

Maximize or minimize $f(x)$, $x \in \mathbb{R}^n$, subject to an equality constraint

$$
g(x) = c.
$$

We cannot simply set $\nabla f(x) = 0$: the best point on the constraint set is usually not a stationary point of $f$ itself.

## 2. Geometric idea

The three key facts are:

1. moving along the constraint changes $f$ unless we are at a special point;
2. at the optimum, the level curve of $f$ and the constraint curve touch tangentially;
3. tangency means the two gradients are parallel.

### 2.1. Moving along the constraint curve changes $f$

Think of $f$ as the altitude of a mountain and the constraint $g(x) = c$ as a fixed path on it. We may only walk along the path.

- If a step forward along the path raises the altitude and a step backward lowers it, the current point is not the highest point on the path: we can keep walking uphill.
- A candidate for the highest (or lowest) point on the path is a point where a small step in either direction along the path does not change the altitude, to first order.

Formally, let $t$ be a tangent vector of the constraint curve at $x$ (the direction of the path). A small step $\varepsilon t$ changes $f$ by

$$
f(x + \varepsilon t) - f(x) \approx \varepsilon\, \nabla f(x) \cdot t.
$$

![Lagrange tangency](lagrange_tangency.png)

*Figure 1. Maximize $f(x, y) = xy$ subject to $x + y = 10$. The optimum $(5, 5)$ is where the constraint line is tangent to a level curve of $f$ ($xy = 25$); there, $\nabla f = (y, x)$ and $\nabla g = (1, 1)$ are parallel. At $(3, 7)$ the line crosses the level curve $xy = 21$ (dashed), so $f$ can still be increased along the line.*

If $\nabla f(x) \cdot t \ne 0$, we can move along the constraint in one direction and increase $f$, so $x$ is not optimal. Hence an optimum must satisfy

$$
\nabla f(x^\ast) \cdot t = 0 \quad \text{for every tangent direction } t \text{ of the constraint},
$$

that is, $\nabla f(x^\ast)$ **is perpendicular to the constraint curve**.

### 2.2. At the optimum, the level curve of $f$ and the constraint curve are tangent

A **level curve** (contour) of $f$ is the set where $f$ takes a fixed value.

- If the constraint curve **crosses** a level curve at an angle, then moving along the constraint to one side reaches higher level curves and moving to the other side reaches lower ones, so the crossing point is not optimal.
- Only where the constraint curve **just touches** a level curve without crossing it (tangency) can we not reach a higher level curve in either direction.

In the example of Figure 1 (maximize $xy$ subject to $x + y = 10$):

- At $(3, 7)$, $xy = 21$. The line crosses the level curve $xy = 21$; moving toward $(5, 5)$ increases $xy$, so $(3, 7)$ is not optimal.
- At $(5, 5)$, $xy = 25$. The line is tangent to the level curve $xy = 25$; moving in either direction decreases $xy$, so $(5, 5)$ is the maximum.

### 2.3. Tangency means the gradients are parallel

The key fact is that **a gradient is perpendicular to the level curves of its function**:

- Along a level curve of $f$, the value of $f$ does not change, so $\nabla f$ is perpendicular to the level curves of $f$.
- The constraint curve is itself a level curve of $g$ (the set $g(x) = c$), so $\nabla g \cdot t = 0$: $\nabla g$ is perpendicular to the constraint curve.

At a point of tangency the two curves share the same tangent direction $t$, so

$$
\nabla f(x^\ast) \perp t \quad \text{and} \quad \nabla g(x^\ast) \perp t.
$$

In the plane, all vectors perpendicular to a given direction $t$ lie on one line, so $\nabla f$ and $\nabla g$ must be parallel:

$$
\nabla f(x^\ast) = \lambda\, \nabla g(x^\ast) \quad \text{for some number } \lambda,
$$

the **Lagrange multiplier**.

![Gradients at a tangent point and at a crossing point](lagrange_gradients.png)

*Figure 2. The geometry of tangency, zoomed in on the two points of Figure 1. Black arrows: the tangent directions $\pm t$ of the constraint line, with $t = (1, -1)/\sqrt2$. Blue: $\nabla g = (1, 1)$, which is always perpendicular to the line (corner mark). Red: $\nabla f = (y, x)$, drawn at 0.3 times its length. (a) At $(5, 5)$ the line and the level curve $xy = 25$ share the tangent $t$. $\nabla f = (5, 5)$ is also perpendicular to $t$, so it points along $\nabla g$: $\nabla f = 5\,\nabla g$. (b) At $(3, 7)$ the line crosses the level curve $xy = 21$. $\nabla f = (7, 3)$ tilts away from $\nabla g$, and its component along the line (green), $(\nabla f \cdot t)\, t$, is not zero. Walking along the line in direction $t$, toward $(5, 5)$, therefore still increases $f$.*

How to read Figure 2:

- **$\nabla g$ is fixed by the constraint.** It is always perpendicular to the constraint line. Every direction you are allowed to move in is a multiple of $t$, and $\nabla g \cdot t = 0$.
- **$\nabla f$ can be split into two parts:** a part along $\nabla g$ (perpendicular to the line) and a part along $t$ (along the line). The part along $\nabla g$ would only take you off the constraint, which is not allowed. The part along $t$ is the rate at which $f$ changes as you walk along the line.
- **At the optimum the part along $t$ must vanish.** Otherwise you could walk along the line and improve $f$, as in panel (b). With that part gone, only the part along $\nabla g$ remains, so $\nabla f = \lambda \nabla g$, as in panel (a).

**Check in the example.** At $(5, 5)$, $\nabla f = (y, x) = (5, 5)$ and $\nabla g = (1, 1)$, so $\nabla f = 5\, \nabla g$ and $\lambda = 5$. At $(3, 7)$, $\nabla f = (7, 3)$ is not parallel to $(1, 1)$, confirming that $(3, 7)$ is not optimal.

### 2.4. Higher dimensions

For $x \in \mathbb{R}^n$, the constraint $g(x) = c$ is an $(n-1)$-dimensional surface with $n - 1$ independent tangent directions. Only one direction is perpendicular to all of them, namely that of $\nabla g$. Since the optimum requires $\nabla f$ to be perpendicular to every tangent direction, $\nabla f$ must again be parallel to $\nabla g$.

With several constraints $g_1, \dots, g_m$, the directions perpendicular to the feasible set are spanned by $\nabla g_1, \dots, \nabla g_m$, so $\nabla f$ must be a linear combination of them (Section 3.6).

## 3. The method

### 3.1. Two conditions, one unknown multiplier

By Section 2, a constrained optimum $x^\ast$ must satisfy two conditions:

1. the **tangency condition** $\nabla f(x^\ast) = \lambda \nabla g(x^\ast)$;
2. the **constraint** $g(x^\ast) = c$ (the optimum must lie on the constraint curve).

The value of $\lambda$ is not known in advance; it is an additional unknown.

### 3.2. The Lagrangian packs both conditions into one function

Define the **Lagrangian**

$$
L(x, \lambda) = f(x) - \lambda \left( g(x) - c \right),
$$

which combines the objective $f$ with the constraint $g(x) - c$, and treats $\lambda$ as a new variable. Then treat the problem like an unconstrained one: set the partial derivatives with respect to **all** variables, $x$ and $\lambda$, equal to zero:

$$
\nabla_x L = \nabla f(x) - \lambda \nabla g(x) = 0,
\qquad
\frac{\partial L}{\partial \lambda} = -\left( g(x) - c \right) = 0.
$$

- **Derivative with respect to $x$:** $\nabla f(x) = \lambda \nabla g(x)$, which is the tangency condition. (The constant $c$ disappears when differentiating with respect to $x$.)
- **Derivative with respect to $\lambda$:** $g(x) = c$, which recovers the constraint.

So "all partial derivatives of $L$ equal zero" is the same as "the tangency condition and the constraint hold simultaneously". The constrained problem in $x$ has become an unconstrained stationary-point problem in $(x, \lambda)$.

### 3.3. Counting equations and unknowns

- **Unknowns:** the $n$ components of $x$ plus $\lambda$, i.e. $n + 1$.
- **Equations:** $\nabla_x L = 0$ gives $n$ equations (one per component), and $\partial L / \partial \lambda = 0$ gives one, i.e. $n + 1$.

With as many equations as unknowns, we can in general solve for $(x^\ast, \lambda^\ast)$. In the example of Section 4 there are three unknowns $(x, y, \lambda)$ and three equations: the first two are $(y, x) = \lambda (1, 1)$, i.e. $\nabla f = \lambda \nabla g$, and the third is $x + y = 10$.

### 3.4. The sign of $\lambda$ is a convention

One may also define $L(x, \lambda) = f(x) + \lambda \left( g(x) - c \right)$. Then the $x$-derivative gives $\nabla f = -\lambda \nabla g$ and the $\lambda$-derivative still gives $g(x) = c$.

- The solution $x^\ast$ is exactly the same.
- Only the sign of $\lambda$ flips (in the example, $\lambda = -5$ instead of $5$).

The form with $-\lambda$ has the advantage that $\lambda^\ast$ equals the "shadow price" $df^\ast/dc$ directly (Section 5). For inequality constraints (Section 6), the sign is chosen so that the multiplier is non-negative.

### 3.5. Stationary points are only candidates

Solving $\nabla L = 0$ gives **candidates** (stationary points), not necessarily maxima or minima:

- There may be several solutions; compare the values of $f$ among them.
- A regularity condition is needed, e.g. $\nabla g(x^\ast) \ne 0$; otherwise an optimum may fail to satisfy the equations.
- For convex problems, a stationary point is the global optimum.

### 3.6. Several constraints

For $g_k(x) = c_k$, $k = 1, \dots, m$, use one multiplier per constraint:

$$
L(x, \lambda_1, \dots, \lambda_m) = f(x) - \sum_{k=1}^m \lambda_k \left( g_k(x) - c_k \right),
\qquad
\nabla f(x^\ast) = \sum_{k=1}^m \lambda_k \nabla g_k(x^\ast).
$$

This requires the gradients $\nabla g_k(x^\ast)$ to be linearly independent (a regularity condition).

## 4. A simple example

Maximize $f(x, y) = xy$ subject to $x + y = 10$:

$$
L = xy - \lambda (x + y - 10),
\qquad
\frac{\partial L}{\partial x} = y - \lambda = 0,
\quad
\frac{\partial L}{\partial y} = x - \lambda = 0,
\quad
x + y = 10.
$$

Hence $x = y = \lambda = 5$, and the maximum is $f = 25$.

## 5. Meaning of the multiplier: the "shadow price" (\*)

Let $f^\ast(c)$ be the optimal value as a function of the constraint level $c$. Then

$$
\frac{d f^\ast(c)}{dc} = \lambda^\ast.
$$

The multiplier measures how much the optimum improves if the constraint is relaxed by one unit. In the example, $x = y = c/2$ gives $f^\ast(c) = c^2/4$, so $df^\ast/dc = c/2 = 5 = \lambda^\ast$. If the constraint were not binding, relaxing it would gain nothing, and $\lambda^\ast = 0$.

## 6. Inequality constraints: the KKT conditions (\*)

To minimize $f(x)$ subject to $g(x) \le c$, define

$$
L(x, \mu) = f(x) + \mu \left( g(x) - c \right).
$$

The **Karush–Kuhn–Tucker (KKT) conditions** are:

1. **Stationarity:** $\nabla f(x^\ast) + \mu \nabla g(x^\ast) = 0$;
2. **Primal feasibility:** $g(x^\ast) \le c$;
3. **Dual feasibility:** $\mu \ge 0$;
4. **Complementary slackness:** $\mu \left( g(x^\ast) - c \right) = 0$.

Complementary slackness says that either the constraint is **active** ($g(x^\ast) = c$, and $\mu$ may be positive), or it is **inactive** ($g(x^\ast) \lt c$, and $\mu = 0$: the constraint does not matter).

**Geometric meaning.** Now the feasible set is a **region** $\lbrace x : g(x) \le c \rbrace$, not a curve. Two facts are enough to read the conditions:

- $-\nabla f$ is the direction of **steepest descent**, the direction in which $f$ decreases fastest.
- $\nabla g$ points **outward** from the region, because $g$ increases as one leaves the region $g \le c$.

Write the stationarity condition as

$$
-\nabla f(x^\ast) = \mu\, \nabla g(x^\ast), \qquad \mu \ge 0.
$$

![KKT geometry](kkt_geometry.png)

*Figure 3. Minimize $f(x) = \lVert x - a \rVert^2$ (dashed circles: level curves; $+$: the unconstrained minimum $a$) subject to $g(x) = x_1^2 + x_2^2 \le 1$ (shaded disk). Red: $-\nabla f$, the steepest-descent direction. Blue: $\nabla g$, the outward normal of the disk. (a) $a = (0.3, 0.2)$ lies inside, so the constraint is inactive. (b) $a = (1.6, 1.2)$ lies outside, so the constraint is active. (c) A boundary point at which $-\nabla f$ points inward, so it is not optimal.*

Each condition has a picture in Figure 3:

1. **Inactive constraint, panel (a).** The unconstrained minimum $a$ lies inside the region, so $x^\ast = a$ and $\nabla f(x^\ast) = 0$. The boundary is never touched, so the constraint plays no role: $g(x^\ast) \lt c$ and $\mu = 0$. Stationarity reduces to the unconstrained condition $\nabla f = 0$.
2. **Active constraint, panel (b).** The unconstrained minimum lies outside, so the best feasible point is on the boundary. There, the level curve of $f$ is **tangent** to the boundary, as in Section 2, so $\nabla f$ is parallel to $\nabla g$. Moreover, the descent direction $-\nabla f$ must point **out of** the region, the same way as $\nabla g$. If it pointed anywhere else, some step that stays inside would lower $f$. Hence $-\nabla f = \mu \nabla g$ with $\mu \gt 0$. In the example, $x^\ast = (0.8, 0.6)$, $-\nabla f(x^\ast) = (1.6, 1.2)$ and $\nabla g(x^\ast) = (1.6, 1.2)$, so $\mu = 1$.
3. **Why $\mu \ge 0$, panel (c).** At this boundary point $-\nabla f$ points **into** the region, opposite to $\nabla g$. Writing $-\nabla f = \mu \nabla g$ would need $\mu \lt 0$. A small step inward stays feasible and lowers $f$, so the point is not optimal. The sign condition $\mu \ge 0$ excludes exactly such points. With an equality constraint (Section 2) both sides of the curve are forbidden, so $\lambda$ may have either sign. With $g \le c$ only the outside is forbidden, so the multiplier has a sign.
4. **Complementary slackness** summarizes the first two cases: either $\mu = 0$ (panel a, the constraint is not binding), or $g(x^\ast) = c$ (panel b, $x^\ast$ is on the boundary). In both cases $\mu \left( g(x^\ast) - c \right) = 0$.

In one sentence: **at the optimum, every direction that lowers $f$ leads out of the feasible region.** If $x^\ast$ is inside, there is no such direction at all ($\nabla f = 0$). If $x^\ast$ is on the boundary, the descent direction points straight out ($-\nabla f = \mu \nabla g$, $\mu \ge 0$).

**The same picture in 3D.** Figure 4 draws $f$ as a bowl over the $(x_1, x_2)$-plane. The shaded disk on the floor is the feasible region, and the blue curve is its boundary lifted onto the bowl, so the lowest point of that curve is the best boundary point. Minimizing $f$ subject to $g \le c$ means finding the lowest point of the bowl **above the disk**.

![KKT geometry in 3D](kkt_geometry_3d.png)

*Figure 4. The three cases of Figure 3 drawn as surfaces, with $f(x) = \tfrac12 \lVert x - a \rVert^2$ (the factor $\tfrac12$ only rescales the height). Red curve: the downhill path from the tested point, i.e. the direction $-\nabla f$. Blue arrow: $\nabla g$. (a) The bottom of the bowl lies above the disk, so $x^\ast = a$ and $\mu = 0$. (b) The bottom lies outside the disk; going downhill from $x^\ast$ leaves the region in the direction of $\nabla g$, so $\mu \gt 0$. (c) At the boundary point $\tilde x$ the bowl still slopes down into the disk, opposite to $\nabla g$, so $\mu$ would be negative and $\tilde x$ is not optimal. In (c), $a = (0.4, 0.3)$ is placed on the ray through $\tilde x = (0.8, 0.6)$ so that $-\nabla f$ is exactly opposite to $\nabla g$.*

Read in 3D, the three cases are:

- **(a)** The bowl's lowest point is already above the disk, so the constraint is irrelevant.
- **(b)** The bowl's lowest point is outside the disk, so the best one can do is walk to the boundary; the boundary curve's lowest point is $x^\ast$, and from there "downhill" points outward.
- **(c)** If "downhill" points inward, one can keep walking down inside the disk, so a boundary point with $\mu \lt 0$ can never be the minimum.

- For **convex** problems (convex $f$ and $g$), the KKT conditions are necessary and sufficient for a global optimum.
- For non-convex problems they are only necessary (under regularity conditions); a KKT point may be a local optimum or a saddle point.
- When $f$ or $g$ is not differentiable (e.g. $\lvert \beta_j \rvert$ in the lasso), gradients are replaced by **subgradients**.

## 7. Duality (\*)

Minimizing $L(x, \mu)$ over $x$ for fixed $\mu$ gives the **dual function**

$$
d(\mu) = \min_x L(x, \mu).
$$

For any $\mu \ge 0$, $d(\mu)$ is a lower bound on the constrained minimum (**weak duality**). For convex problems, under mild conditions (e.g. Slater's condition), the best lower bound equals the minimum (**strong duality**):

$$
\max_{\mu \ge 0} d(\mu) = \min_{x:\, g(x) \le c} f(x).
$$

This is why, for ridge and the lasso, "minimize the penalized criterion for some $\lambda$" and "minimize the RSS under a budget $s$" give the same solutions.

## 8. Examples in statistics (\*)

| Problem | Constraint | What the multiplier gives |
|---|---|---|
| MLE of multinomial probabilities | $\sum_k p_k = 1$ | $\hat p_k = n_k / n$ |
| PCA: maximize $a^\top \Sigma a$ | $a^\top a = 1$ | $\Sigma a = \lambda a$: eigenvector; $\lambda$ = variance explained |
| Ridge / lasso | $\sum_j \beta_j^2 \le s$ or $\sum_j \lvert \beta_j \rvert \le s$ | Tuning parameter $\lambda$ |
| Linear discriminant analysis | Normalized within-class variance | Generalized eigenvalue problem |
| Support vector machines | Margin constraints | Dual problem; support vectors where $\mu_i \gt 0$ |
| Calibration, empirical likelihood | Moment constraints | Weights as functions of the multipliers |

### 8.1. Example: multinomial MLE

Maximize $\sum_k n_k \log p_k$ subject to $\sum_k p_k = 1$:

$$
L = \sum_k n_k \log p_k - \lambda \left( \sum_k p_k - 1 \right),
\qquad
\frac{\partial L}{\partial p_k} = \frac{n_k}{p_k} - \lambda = 0
\;\Longrightarrow\;
p_k = \frac{n_k}{\lambda}.
$$

The constraint gives $\lambda = \sum_k n_k = n$, so $\hat p_k = n_k / n$.

### 8.2. Example: principal components

Maximize $\operatorname{Var}(a^\top X) = a^\top \Sigma a$ subject to $a^\top a = 1$:

$$
L = a^\top \Sigma a - \lambda (a^\top a - 1),
\qquad
\nabla_a L = 2 \Sigma a - 2 \lambda a = 0
\;\Longrightarrow\;
\Sigma a = \lambda a.
$$

So $a$ is an eigenvector of $\Sigma$, and $a^\top \Sigma a = \lambda$: the first principal component is the eigenvector with the largest eigenvalue, which equals the variance it explains.
