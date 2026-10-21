**Alternative objective functions.**

This problem studies boosting-type algorithms defined with objective
functions diﬀerent from that of AdaBoost. We assume that the training
data are given as m labeled examples $(x_1,y_1),\dots,(x_m,y_m) \in X \times
\{-1,+1\}$. We further assume that $\Phi$ is a strictly increasing convex and
differentiable function over $\mathbb{R}$ such that: $\forall x\geq 0,\Phi(x) \geq 1$ and $\forall x < 0, \Phi(x) >0$.

(a) Consider the loss function $L(\alpha) =\sum^m_{i=1} \Phi(-y_i g(x_i))$ where $g$
is a linear combination of base classifiers, i.e., $g=\sum^T_{t=1} \alpha_t h_t$ (as in
AdaBoost). Derive a new boosting algorithm using the objective
function $L$. In particular, characterize the best base classifier $h_u$
to select at each round of boosting if we use coordinate descent.

(b) Consider the following functions:

- zero-one loss $\Phi_1(-u) = 1_{u\leq 0}$;
- least squared loss $\Phi_2(-u) = (1-u)^2$
- SVM loss $\Phi_3(-u) = \max\{0,1-u\}$;
- logistic loss $\Phi_4(-u) = \log(1 + e^{-u})$.

Which functions satisfy the assumptions on $\Phi$ stated earlier in this
problem?

(c) For each loss function satisfying these assumptions, derive the
corresponding boosting algorithm. How do the algorithm(s) differ
from AdaBoost?

