"""Mathematics seed examples with complete, high-quality responses."""

MATH_EXAMPLES = [

# ── 1: Backpropagation Derivation ────────────────────────────────────
(
"Derive the backpropagation equations for a 3-layer neural network from scratch using matrix calculus. Show every step.",
"""## Backpropagation Derivation — 3-Layer Network

### Network Definition
- Input: x ∈ ℝ^{d₀}
- Layer 1: z₁ = W₁x + b₁,  a₁ = σ(z₁),  W₁ ∈ ℝ^{d₁×d₀}
- Layer 2: z₂ = W₂a₁ + b₂, a₂ = σ(z₂),  W₂ ∈ ℝ^{d₂×d₁}
- Layer 3 (output): z₃ = W₃a₂ + b₃, ŷ = softmax(z₃), W₃ ∈ ℝ^{d₃×d₂}
- Loss: L = -∑ᵢ yᵢ log(ŷᵢ)  (cross-entropy)

### Forward Pass Summary
```
x → z₁ → a₁ → z₂ → a₂ → z₃ → ŷ → L
```

### Backward Pass — Chain Rule Through Computation Graph

**Step 1: Output layer gradient**
For cross-entropy + softmax combined:
∂L/∂z₃ = ŷ - y  (a well-known simplification)

Let δ₃ = ŷ - y ∈ ℝ^{d₃}

**Step 2: Gradients for W₃, b₃**
∂L/∂W₃ = δ₃ · a₂ᵀ  ∈ ℝ^{d₃×d₂}
∂L/∂b₃ = δ₃           ∈ ℝ^{d₃}

**Step 3: Backpropagate to layer 2**
∂L/∂a₂ = W₃ᵀ · δ₃    ∈ ℝ^{d₂}
∂L/∂z₂ = ∂L/∂a₂ ⊙ σ'(z₂)  (element-wise multiply with activation derivative)

Let δ₂ = (W₃ᵀ · δ₃) ⊙ σ'(z₂) ∈ ℝ^{d₂}

**Step 4: Gradients for W₂, b₂**
∂L/∂W₂ = δ₂ · a₁ᵀ  ∈ ℝ^{d₂×d₁}
∂L/∂b₂ = δ₂          ∈ ℝ^{d₂}

**Step 5: Backpropagate to layer 1**
δ₁ = (W₂ᵀ · δ₂) ⊙ σ'(z₁) ∈ ℝ^{d₁}

**Step 6: Gradients for W₁, b₁**
∂L/∂W₁ = δ₁ · xᵀ   ∈ ℝ^{d₁×d₀}
∂L/∂b₁ = δ₁          ∈ ℝ^{d₁}

### General Pattern (Layer l)
```
δₗ = (Wₗ₊₁ᵀ · δₗ₊₁) ⊙ σ'(zₗ)
∂L/∂Wₗ = δₗ · aₗ₋₁ᵀ
∂L/∂bₗ = δₗ
```

### For Common Activations
- ReLU: σ'(z) = 1 if z > 0, else 0 (subgradient at 0)
- Sigmoid: σ'(z) = σ(z)(1 - σ(z))
- Tanh: σ'(z) = 1 - tanh²(z)

### Mini-batch Extension
For batch B of m samples, average the gradients:
∂L/∂Wₗ = (1/m) ∑ᵢ δₗ⁽ⁱ⁾ · aₗ₋₁⁽ⁱ⁾ᵀ

Or in matrix form: ∂L/∂Wₗ = (1/m) Δₗ · Aₗ₋₁ᵀ where columns are individual samples.

### Why This Matters
Backprop is O(n) in the number of parameters — same as the forward pass. Without this algorithm (using numerical differentiation), training would be O(n²), making modern deep learning impossible."""
),

# ── 2: Convergence Proof ─────────────────────────────────────────────
(
"Prove that gradient descent converges for convex functions with L-Lipschitz continuous gradients. Derive the optimal learning rate.",
"""## Convergence of Gradient Descent for L-Smooth Convex Functions

### Setup
- f: ℝⁿ → ℝ is convex
- ∇f is L-Lipschitz: ‖∇f(x) - ∇f(y)‖ ≤ L‖x - y‖ for all x, y
- Update rule: xₜ₊₁ = xₜ - η∇f(xₜ)
- Goal: Show f(xₜ) → f(x*) and derive optimal η

### Key Lemma: Descent Lemma
L-smoothness implies the quadratic upper bound:
f(y) ≤ f(x) + ∇f(x)ᵀ(y - x) + (L/2)‖y - x‖²

**Proof of lemma:**
Define g(t) = f(x + t(y-x)). By fundamental theorem of calculus:
f(y) - f(x) = ∫₀¹ ∇f(x + t(y-x))ᵀ(y-x) dt
= ∇f(x)ᵀ(y-x) + ∫₀¹ [∇f(x + t(y-x)) - ∇f(x)]ᵀ(y-x) dt
≤ ∇f(x)ᵀ(y-x) + ∫₀¹ ‖∇f(x + t(y-x)) - ∇f(x)‖ · ‖y-x‖ dt
≤ ∇f(x)ᵀ(y-x) + ∫₀¹ Lt‖y-x‖² dt
= ∇f(x)ᵀ(y-x) + (L/2)‖y-x‖²  ∎

### Main Proof

**Step 1: Per-iteration progress**
Apply the descent lemma with y = xₜ₊₁ = xₜ - η∇f(xₜ):

f(xₜ₊₁) ≤ f(xₜ) + ∇f(xₜ)ᵀ(-η∇f(xₜ)) + (L/2)η²‖∇f(xₜ)‖²
= f(xₜ) - η‖∇f(xₜ)‖² + (Lη²/2)‖∇f(xₜ)‖²
= f(xₜ) - η(1 - Lη/2)‖∇f(xₜ)‖²

For this to guarantee descent, we need 1 - Lη/2 > 0, i.e., **η < 2/L**.

**Step 2: Optimal learning rate**
The per-step decrease is η(1 - Lη/2)‖∇f(xₜ)‖². Maximize over η:
d/dη [η - Lη²/2] = 1 - Lη = 0  →  **η* = 1/L**

With η = 1/L:
f(xₜ₊₁) ≤ f(xₜ) - (1/2L)‖∇f(xₜ)‖²

**Step 3: Convergence rate**
By convexity: f(xₜ) - f(x*) ≤ ∇f(xₜ)ᵀ(xₜ - x*) ≤ ‖∇f(xₜ)‖ · ‖xₜ - x*‖

After T iterations, telescoping and using the per-step bound:
f(xₜ) - f(x*) ≤ L‖x₀ - x*‖² / (2T)

**This gives O(1/T) convergence rate.**

### Summary
| Property | Value |
|----------|-------|
| Optimal step size | η = 1/L |
| Valid range | 0 < η < 2/L |
| Convergence rate | O(1/T) |
| To reach ε-optimal | T = O(L‖x₀ - x*‖²/ε) |

### Self-Critique
This proves convergence in function value. For strongly convex functions (μ-strongly convex), we get the improved rate O((L/μ)log(1/ε)) — exponentially faster. The condition number κ = L/μ governs the difficulty of optimization."""
),

# ── 3: Linear Algebra ────────────────────────────────────────────────
(
"Prove that all eigenvalues of a real symmetric matrix are real. Then prove that eigenvectors corresponding to distinct eigenvalues are orthogonal.",
"""## Spectral Properties of Real Symmetric Matrices

### Theorem 1: Eigenvalues are Real

**Proof:**
Let A ∈ ℝⁿˣⁿ be symmetric (A = Aᵀ). Let λ be an eigenvalue with eigenvector v (possibly complex):
Av = λv  ... (1)

Take the conjugate transpose of both sides:
v̄ᵀAᵀ = λ̄v̄ᵀ

Since A is real and symmetric (A = Aᵀ = Ā):
v̄ᵀA = λ̄v̄ᵀ  ... (2)

Multiply (1) on the left by v̄ᵀ:
v̄ᵀAv = λv̄ᵀv = λ‖v‖²  ... (3)

Multiply (2) on the right by v:
v̄ᵀAv = λ̄v̄ᵀv = λ̄‖v‖²  ... (4)

From (3) and (4):
λ‖v‖² = λ̄‖v‖²

Since v is an eigenvector, v ≠ 0, so ‖v‖² > 0:
**λ = λ̄**

A complex number equal to its conjugate is real. ∎

### Theorem 2: Eigenvectors for Distinct Eigenvalues are Orthogonal

**Proof:**
Let Av₁ = λ₁v₁ and Av₂ = λ₂v₂ with λ₁ ≠ λ₂ (both real by Theorem 1).

Compute v₁ᵀAv₂ two ways:

**Way 1:** v₁ᵀ(Av₂) = v₁ᵀ(λ₂v₂) = λ₂(v₁ᵀv₂)

**Way 2:** (v₁ᵀA)v₂ = (Av₁)ᵀv₂ = (λ₁v₁)ᵀv₂ = λ₁(v₁ᵀv₂)

(The key step uses Aᵀ = A, so v₁ᵀA = (Av₁)ᵀ)

Therefore:
λ₂(v₁ᵀv₂) = λ₁(v₁ᵀv₂)
(λ₁ - λ₂)(v₁ᵀv₂) = 0

Since λ₁ ≠ λ₂: **v₁ᵀv₂ = 0** (orthogonal) ∎

### Consequence: The Spectral Theorem
Every real symmetric matrix A can be decomposed as:
A = QΛQᵀ
where Q is orthogonal (columns are orthonormal eigenvectors) and Λ is diagonal (eigenvalues).

This is one of the most powerful results in linear algebra, enabling:
- PCA (principal component analysis)
- Quadratic form analysis (positive definiteness)
- Matrix square roots and pseudoinverses
- Spectral graph theory"""
),

# ── 4: Probability / Statistics ──────────────────────────────────────
(
"Derive the KL divergence between two univariate Gaussian distributions N(μ₁,σ₁²) and N(μ₂,σ₂²). Then explain when and why KL divergence is preferred over other measures.",
"""## KL Divergence Between Two Gaussians

### Definition
KL(P ‖ Q) = ∫ p(x) log(p(x)/q(x)) dx

### Derivation
Let P = N(μ₁, σ₁²) and Q = N(μ₂, σ₂²).

log(p(x)/q(x)) = log(p(x)) - log(q(x))

For Gaussian: log N(x; μ, σ²) = -½log(2πσ²) - (x-μ)²/(2σ²)

So:
log(p/q) = -½log(2πσ₁²) - (x-μ₁)²/(2σ₁²) + ½log(2πσ₂²) + (x-μ₂)²/(2σ₂²)
= ½log(σ₂²/σ₁²) - (x-μ₁)²/(2σ₁²) + (x-μ₂)²/(2σ₂²)

Now take expectation under P = N(μ₁, σ₁²):

**Term 1:** E_P[½log(σ₂²/σ₁²)] = ½log(σ₂²/σ₁²) = log(σ₂/σ₁)

**Term 2:** E_P[(x-μ₁)²/(2σ₁²)] = σ₁²/(2σ₁²) = 1/2

**Term 3:** E_P[(x-μ₂)²/(2σ₂²)] = E_P[(x-μ₁+μ₁-μ₂)²]/(2σ₂²)
= [E_P[(x-μ₁)²] + 2(μ₁-μ₂)E_P[x-μ₁] + (μ₁-μ₂)²] / (2σ₂²)
= [σ₁² + 0 + (μ₁-μ₂)²] / (2σ₂²)

Combining:
**KL(P ‖ Q) = log(σ₂/σ₁) + (σ₁² + (μ₁-μ₂)²)/(2σ₂²) - 1/2**

### Verification
When P = Q (μ₁=μ₂, σ₁=σ₂):
KL = log(1) + (σ² + 0)/(2σ²) - 1/2 = 0 + 1/2 - 1/2 = 0 ✓

### Properties & Comparison with Other Divergences

| Measure | Symmetric? | Triangle ineq? | Use case |
|---------|-----------|----------------|----------|
| KL divergence | ✗ | ✗ | VAEs, information theory, Bayesian inference |
| Jensen-Shannon | ✓ | ✓ (sqrt) | GANs (original), balanced comparison |
| Wasserstein | ✓ | ✓ | WGANs, optimal transport, better gradients |
| Total Variation | ✓ | ✓ | Hypothesis testing |

### When to Use KL Divergence
1. **VAEs:** ELBO = E[log p(x|z)] - KL(q(z|x) ‖ p(z)). KL acts as a regularizer pushing the posterior toward the prior.
2. **Information theory:** KL measures the extra bits needed when using Q to code data from P.
3. **Maximum likelihood:** Minimizing KL(P_data ‖ P_model) is equivalent to maximizing likelihood.

### Asymmetry Matters
KL(P‖Q) ≠ KL(Q‖P):
- KL(P‖Q): "forward KL" — mode-covering (Q spreads to cover all of P)
- KL(Q‖P): "reverse KL" — mode-seeking (Q collapses to one mode of P)

This asymmetry is crucial when choosing variational inference objectives."""
),

# ── 5: Calculus / Optimization ───────────────────────────────────────
(
"Derive the closed-form solution for ordinary least squares regression using matrix calculus. Then show why adding L2 regularization leads to Ridge regression and derive its solution.",
"""## OLS and Ridge Regression — Full Derivation

### Setup
- Data: X ∈ ℝⁿˣᵈ (n samples, d features), y ∈ ℝⁿ
- Model: ŷ = Xw where w ∈ ℝᵈ

### Part 1: Ordinary Least Squares

**Objective:** minimize L(w) = ‖y - Xw‖² = (y - Xw)ᵀ(y - Xw)

**Expand:**
L(w) = yᵀy - 2yᵀXw + wᵀXᵀXw

**Take gradient** (using matrix calculus identities: ∂(aᵀw)/∂w = a, ∂(wᵀMw)/∂w = 2Mw for symmetric M):

∇ᵤL = -2Xᵀy + 2XᵀXw

**Set to zero:**
XᵀXw = Xᵀy

**Normal equations solution:**
**w* = (XᵀX)⁻¹Xᵀy**

### Conditions for Existence
(XᵀX)⁻¹ exists iff XᵀX is invertible iff X has full column rank (d ≤ n and columns are linearly independent).

**When this fails:**
- n < d (more features than samples) → underdetermined
- Multicollinearity → near-singular XᵀX → numerically unstable
- **This motivates regularization.**

### Part 2: Ridge Regression (L2 Regularization)

**Objective:** minimize L_ridge(w) = ‖y - Xw‖² + λ‖w‖²

where λ > 0 is the regularization strength.

**Expand:**
L_ridge = yᵀy - 2yᵀXw + wᵀXᵀXw + λwᵀw
= yᵀy - 2yᵀXw + wᵀ(XᵀX + λI)w

**Gradient:**
∇ᵤL_ridge = -2Xᵀy + 2(XᵀX + λI)w

**Set to zero:**
**w*_ridge = (XᵀX + λI)⁻¹Xᵀy**

### Why Ridge Always Has a Solution
XᵀX is positive semi-definite (eigenvalues ≥ 0). Adding λI shifts all eigenvalues by λ > 0, making them strictly positive. Therefore (XᵀX + λI) is always positive definite and hence invertible — **even when n < d**.

### Bias-Variance Interpretation
- λ = 0: OLS, unbiased but high variance (overfitting)
- λ → ∞: w → 0, high bias but zero variance (underfitting)
- Optimal λ: minimizes total MSE = Bias² + Variance (found via cross-validation)

### SVD Perspective
Let X = UΣVᵀ (SVD). Then:
- OLS: w* = VΣ⁻¹Uᵀy (amplifies small singular values → noise)
- Ridge: w*_ridge = V diag(σᵢ/(σᵢ²+λ)) Uᵀy (shrinks small singular values)

Ridge acts as a **spectral filter**, dampening the directions in feature space where data provides little information.

### Comparison
| Method | Solution | Regularization | Sparsity |
|--------|----------|----------------|----------|
| OLS | (XᵀX)⁻¹Xᵀy | None | No |
| Ridge | (XᵀX+λI)⁻¹Xᵀy | L2 | No (shrinks all) |
| Lasso | No closed form | L1 | Yes (sets some wᵢ=0) |
| Elastic Net | No closed form | L1 + L2 | Yes |"""
),

# ── 6: Number Theory / Algorithms ────────────────────────────────────
(
"Explain and prove the correctness of the Extended Euclidean Algorithm. Then show how it's used in RSA for computing modular multiplicative inverses.",
"""## Extended Euclidean Algorithm — Full Treatment

### Standard Euclidean Algorithm (Review)
gcd(a, b): repeatedly replace (a, b) with (b, a mod b) until b = 0.
Example: gcd(252, 105) → gcd(105, 42) → gcd(42, 21) → gcd(21, 0) = 21

### Extended Version
Finds integers x, y such that: **ax + by = gcd(a, b)** (Bézout's identity)

### Algorithm
```
function ext_gcd(a, b):
    if b = 0:
        return (a, 1, 0)    # a·1 + 0·0 = a = gcd(a,0)
    
    (g, x₁, y₁) = ext_gcd(b, a mod b)
    x = y₁
    y = x₁ - (a ÷ b) · y₁
    return (g, x, y)
```

### Correctness Proof

**Base case:** b = 0 → gcd(a, 0) = a, and a·1 + 0·0 = a ✓

**Inductive step:** Assume ext_gcd(b, a mod b) correctly returns (g, x₁, y₁) such that:
b·x₁ + (a mod b)·y₁ = g

Since a mod b = a - ⌊a/b⌋·b:
b·x₁ + (a - ⌊a/b⌋·b)·y₁ = g
a·y₁ + b·(x₁ - ⌊a/b⌋·y₁) = g

So x = y₁ and y = x₁ - ⌊a/b⌋·y₁ satisfy ax + by = g ✓

**Termination:** Same as standard Euclidean — a mod b < b, strictly decreasing.

### Worked Example
Find x, y such that 35x + 15y = gcd(35, 15):

```
ext_gcd(35, 15):
  ext_gcd(15, 5):
    ext_gcd(5, 0):
      return (5, 1, 0)           # 5·1 + 0·0 = 5
    x = 0, y = 1 - 3·0 = 1
    return (5, 0, 1)             # 15·0 + 5·1 = 5 ✓
  x = 1, y = 0 - 2·1 = -2
  return (5, 1, -2)             # 35·1 + 15·(-2) = 35-30 = 5 ✓
```

### Application: RSA Modular Inverse

In RSA:
- Public key: (n, e) where n = pq, e is coprime to φ(n) = (p-1)(q-1)
- Private key: d such that **ed ≡ 1 (mod φ(n))**

This means: ed + φ(n)·k = 1 for some integer k.
This is exactly Bézout's identity! Use ext_gcd(e, φ(n)):

**Example:**
p=61, q=53 → n=3233, φ(n)=3120, e=17

Find d: 17d ≡ 1 (mod 3120)
ext_gcd(17, 3120) → 17·(2753) + 3120·(-15) = 1
d = 2753 (take mod 3120 if negative)

**Verify:** 17 × 2753 = 46801 = 15·3120 + 1 ≡ 1 (mod 3120) ✓

### Time Complexity
O(log(min(a,b))) — same as standard Euclidean algorithm, since we're just carrying extra state.

### Security Note
In practice, RSA uses modular exponentiation with d to decrypt: m = cᵈ mod n. The security relies on the difficulty of factoring n to recover φ(n) and thus d. Extended GCD itself is not the security bottleneck."""
),

]
