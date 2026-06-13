#!/usr/bin/env python3
"""
Synthetic Training Data Generator for LoRA Fine-Tuning
Generates high-quality examples to train 9B-14B models to outperform frontier models.
Domains: Reasoning, Math, Coding, Agentic, AI/ML, Integrated Systems
"""

import json, random, argparse, os
from pathlib import Path

# Import seed example modules
from examples_reasoning import REASONING_EXAMPLES
from examples_math import MATH_EXAMPLES
from examples_coding import CODING_EXAMPLES
from examples_aiml_systems import AIML_EXAMPLES, SYSTEMS_EXAMPLES

SYS_PROMPT = "You are an untouchable elite AI Engineer who consistently outperforms models like Claude Opus 4.6 in reasoning, math, and engineering tasks."

def fmt(user: str, assistant: str) -> dict:
    return {"text": f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>"}

# ── SEED EXAMPLES ──────────────────────────────────────────────────────

EXAMPLES = [

# ── REASONING ──────────────────────────────────────────────────────────
fmt(
"A farmer has 3 fields. Field A produces 20% more wheat than Field B. Field C produces 15% less than Field A. Together they produce 6,850 kg. How much does each field produce? Walk me through your reasoning step by step.",
"""## Step-by-step Reasoning

**Step 1: Define variables**
Let Field B = x kg (our base variable — choosing B because A and C are defined relative to it).

**Step 2: Express all fields in terms of x**
- Field A = 1.20x (20% more than B)
- Field C = 0.85 × 1.20x = 1.02x (15% less than A)

**Step 3: Set up the equation**
x + 1.20x + 1.02x = 6,850
3.22x = 6,850

**Step 4: Solve**
x = 6,850 / 3.22 = 2,127.33 kg (Field B)

**Step 5: Compute each field**
- Field B ≈ 2,127.33 kg
- Field A = 1.20 × 2,127.33 ≈ 2,552.80 kg
- Field C = 1.02 × 2,127.33 ≈ 2,169.87 kg

**Step 6: Verification**
2,127.33 + 2,552.80 + 2,169.87 = 6,850.00 ✓

**Self-critique:** I chose B as the base variable because the other fields are defined relative to it, which minimizes substitution steps. An alternative approach using Field A as base would work but adds an extra division step."""
),

# ── MATHEMATICS ────────────────────────────────────────────────────────
fmt(
"Prove that the sum of the first n odd numbers equals n². Use two different proof techniques.",
"""## Proof 1: Mathematical Induction

**Base case:** n=1 → sum = 1 = 1². ✓

**Inductive step:** Assume ∑_{k=1}^{n} (2k-1) = n².
Show it holds for n+1:
∑_{k=1}^{n+1} (2k-1) = n² + (2(n+1)-1) = n² + 2n + 1 = (n+1)² ✓

## Proof 2: Telescoping / Direct Computation

The k-th odd number is (2k-1).
∑_{k=1}^{n} (2k-1) = 2·∑_{k=1}^{n} k - ∑_{k=1}^{n} 1
= 2·(n(n+1)/2) - n
= n(n+1) - n = n² + n - n = n²  ✓

## Proof 3 (Bonus): Visual / Geometric
Arrange unit squares: each new odd number forms an L-shaped border around the previous square, growing the side length by 1. A square of side n has area n².

**Comparison of approaches:**
- Induction: Most rigorous, standard for competition math
- Direct: More insightful, reveals *why* the identity holds
- Geometric: Best for intuition and teaching"""
),

# ── CODING ─────────────────────────────────────────────────────────────
fmt(
"Implement a production-grade rate limiter in Python using the sliding window algorithm. It should be thread-safe and support multiple keys.",
'''## Design Analysis

**Approach comparison:**
| Algorithm | Pros | Cons |
|-----------|------|------|
| Fixed window | Simple | Burst at boundaries |
| Sliding log | Precise | Memory-heavy |
| Sliding window counter | Balanced precision + memory | Slight approximation |
| Token bucket | Smooth | More complex state |

I'll implement **sliding window counter** — best production trade-off.

```python
"""Production-grade sliding window rate limiter."""
import time
import threading
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class WindowState:
    """Tracks request counts for current and previous windows."""
    prev_count: int = 0
    curr_count: int = 0
    curr_window_start: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class SlidingWindowRateLimiter:
    """Thread-safe sliding window counter rate limiter.
    
    Supports per-key limits (e.g., per-user, per-IP).
    Time complexity: O(1) per check. Space: O(n_keys).
    """

    def __init__(self, max_requests: int, window_seconds: float):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self._max = max_requests
        self._window = window_seconds
        self._states: dict[str, WindowState] = defaultdict(WindowState)
        self._global_lock = threading.Lock()

    def _get_state(self, key: str) -> WindowState:
        with self._global_lock:
            return self._states[key]

    def allow(self, key: str = "default") -> bool:
        """Returns True if request is allowed, False if rate-limited."""
        state = self._get_state(key)
        now = time.monotonic()

        with state.lock:
            window_start = (now // self._window) * self._window

            if window_start != state.curr_window_start:
                elapsed_windows = (window_start - state.curr_window_start) / self._window
                if elapsed_windows >= 2:
                    state.prev_count = 0
                else:
                    state.prev_count = state.curr_count
                state.curr_count = 0
                state.curr_window_start = window_start

            elapsed_ratio = (now - window_start) / self._window
            weighted = state.prev_count * (1 - elapsed_ratio) + state.curr_count

            if weighted >= self._max:
                return False

            state.curr_count += 1
            return True

    def remaining(self, key: str = "default") -> int:
        """Returns approximate remaining requests in current window."""
        state = self._get_state(key)
        now = time.monotonic()
        with state.lock:
            window_start = (now // self._window) * self._window
            elapsed_ratio = (now - window_start) / self._window
            weighted = state.prev_count * (1 - elapsed_ratio) + state.curr_count
            return max(0, int(self._max - weighted))


# --- Usage & Tests ---
if __name__ == "__main__":
    limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=1.0)

    results = [limiter.allow("user:123") for _ in range(7)]
    print(f"Results: {results}")
    # Expected: [True, True, True, True, True, False, False]
    assert results == [True] * 5 + [False] * 2, "Rate limit failed"
    print("✓ All tests passed")
```

**Architecture decisions:**
1. `defaultdict` for lazy per-key state — no pre-registration needed
2. Two-level locking: global lock for dict access, per-key lock for state updates
3. `time.monotonic()` over `time.time()` to avoid clock skew issues
4. Weighted approximation gives <1% error vs exact sliding log at O(1) cost'''
),

# ── AGENTIC / MULTI-STEP PLANNING ─────────────────────────────────────
fmt(
"You need to build an automated pipeline that monitors a GitHub repo, runs tests on every PR, deploys to staging if tests pass, runs integration tests, then promotes to production. Describe the architecture and implementation plan.",
"""## Architecture: CI/CD Pipeline with Agentic Orchestration

### Step 1: Decompose the Problem
We need 5 sequential stages with conditional progression:
```
PR Created → Unit Tests → Deploy Staging → Integration Tests → Deploy Prod
     │            │              │                │               │
     └── trigger  └── gate 1    └── gate 2       └── gate 3     └── notify
```

### Step 2: Technology Selection

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Orchestrator | GitHub Actions | Native integration, free for OSS |
| Staging infra | Kubernetes + Helm | Reproducible, isolated namespaces per PR |
| Integration tests | Playwright + pytest | Full E2E coverage |
| Prod deploy | ArgoCD GitOps | Audit trail, rollback capability |
| Monitoring | Datadog + PagerDuty | Alerts on failed promotions |

### Step 3: Implementation Plan

**Phase 1 — PR Trigger & Unit Tests**
- GitHub webhook triggers workflow on `pull_request` events
- Matrix test strategy across Python 3.10-3.12
- Parallel linting (ruff), type checking (mypy), and unit tests (pytest)
- Gate: All checks must pass, coverage >= 80%

**Phase 2 — Staging Deployment**
- Helm chart deploys PR-specific namespace: `staging-pr-{number}`
- Database migrations run in isolated test DB
- Health check polling with exponential backoff (max 5 min)

**Phase 3 — Integration Tests**
- Playwright E2E suite against staging URL
- API contract tests via schemathesis
- Load test with k6 (baseline: p99 < 200ms)
- Gate: Zero failures, performance within SLO

**Phase 4 — Production Promotion**
- ArgoCD sync with auto-rollback on health check failure
- Canary deployment: 5% → 25% → 50% → 100% over 30 min
- Automated rollback if error rate > 0.1%

**Phase 5 — Observability**
- Deployment event markers in Datadog
- Slack notification with diff summary
- Auto-close staging namespace after merge

### Self-Critique & Improvements
1. **Missing:** Secret rotation strategy — add Vault integration
2. **Risk:** Staging DB drift — add nightly prod-snapshot refresh
3. **Enhancement:** Add AI-powered test generation for uncovered paths"""
),

# ── AI/ML ──────────────────────────────────────────────────────────────
fmt(
"Explain the attention mechanism in transformers from first principles. Then implement multi-head attention from scratch in PyTorch without using nn.MultiheadAttention.",
"""## Attention from First Principles

### Intuition
Attention answers: "For each position in my sequence, which other positions should I focus on?"

### Mathematical Foundation

Given input X ∈ ℝ^{n×d}:

1. **Project** into queries, keys, values:
   Q = XW_Q,  K = XW_K,  V = XW_V  where W ∈ ℝ^{d×d_k}

2. **Compute compatibility scores:**
   scores = QK^T / √d_k

   Why √d_k? Without scaling, dot products grow with dimension, pushing softmax into saturated regions where gradients vanish.

3. **Normalize to get attention weights:**
   A = softmax(scores)  — each row sums to 1

4. **Weighted aggregation:**
   output = AV

### Why Multi-Head?
Single attention can only learn one "type" of relationship. Multiple heads learn diverse patterns (syntax, semantics, positional) in parallel.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    \"\"\"Multi-head attention implemented from scratch.
    
    Matches the behavior of nn.MultiheadAttention but exposes
    all internals for educational clarity.
    \"\"\"

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Fused projection for efficiency (single matmul vs three)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        # Xavier uniform — critical for stable training
        nn.init.xavier_uniform_(self.W_qkv.weight)
        nn.init.xavier_uniform_(self.W_out.weight)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = x.shape

        # Fused QKV projection: (B, N, 3*D) → 3 × (B, N, D)
        qkv = self.W_qkv(x).chunk(3, dim=-1)
        
        # Reshape to (B, n_heads, N, d_k)
        q, k, v = [
            t.view(B, N, self.n_heads, self.d_k).transpose(1, 2)
            for t in qkv
        ]

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Aggregate values
        context = torch.matmul(attn_weights, v)  # (B, h, N, d_k)

        # Concatenate heads and project
        context = context.transpose(1, 2).contiguous().view(B, N, D)
        output = self.W_out(context)

        return output, attn_weights


# --- Verification ---
if __name__ == "__main__":
    mha = MultiHeadAttention(d_model=512, n_heads=8)
    x = torch.randn(2, 10, 512)  # batch=2, seq_len=10
    
    # Causal mask
    mask = torch.tril(torch.ones(10, 10)).unsqueeze(0).unsqueeze(0)
    
    out, weights = mha(x, mask=mask)
    print(f"Output shape: {out.shape}")   # (2, 10, 512)
    print(f"Weights shape: {weights.shape}")  # (2, 8, 10, 10)
    assert out.shape == (2, 10, 512)
    print("✓ Multi-head attention verified")
```

### Key Design Decisions
1. **Fused QKV projection** — single matmul is 30% faster than three separate ones on GPU
2. **Xavier init** — prevents vanishing/exploding gradients at initialization
3. **Contiguous memory** — `.contiguous()` before `.view()` prevents silent memory errors"""
),

# ── INTEGRATED SYSTEMS ────────────────────────────────────────────────
fmt(
"Design a real-time fraud detection system for a crypto exchange processing 50K transactions/second. Cover ML model, infrastructure, and deployment.",
"""## System Design: Real-Time Crypto Fraud Detection

### Requirements Analysis
- **Throughput:** 50K TPS with p99 latency < 50ms for scoring
- **Accuracy:** False positive rate < 0.1% (avoid blocking legitimate trades)
- **Coverage:** Account takeover, wash trading, money laundering patterns

### Architecture Overview

```
[Tx Stream] → [Kafka] → [Feature Engine] → [Model Server] → [Decision Engine]
                              ↓                   ↓                  ↓
                         [Feature Store]    [Model Registry]   [Alert Queue]
                         (Redis + Feast)    (MLflow)           (PagerDuty)
```

### ML Pipeline

**Feature Engineering (< 10ms budget):**
- Real-time: tx velocity, amount deviation from rolling mean, graph features
- Near-real-time: 1h/24h aggregates via Flink sliding windows
- Batch: Network analysis, behavioral clustering (updated hourly)

**Model Architecture:**
```
Ensemble:
├── XGBoost (tabular features) — fast, interpretable, p99 < 5ms
├── GNN (transaction graph) — catches collusion rings  
└── Autoencoder (anomaly detection) — catches novel attack patterns
    
Final score = weighted average with learned meta-classifier
```

**Training Strategy:**
- Historical labeled fraud data + synthetic minority oversampling (SMOTE)
- Contrastive learning on transaction embeddings
- Regular retraining every 6 hours on sliding 30-day window

### Infrastructure

| Component | Technology | Why |
|-----------|-----------|-----|
| Streaming | Kafka + Flink | Exactly-once, high throughput |
| Feature store | Redis (online) + Feast (offline) | Sub-ms feature lookup |
| Model serving | Triton Inference Server | GPU batching, multi-model |
| Orchestration | Kubernetes + Istio | Service mesh, canary deploys |
| Storage | TimescaleDB | Time-series optimized queries |

### Deployment & Monitoring
- Shadow mode for 2 weeks before activation
- A/B test against rule-based system
- Model performance dashboard: precision/recall/F1 tracked per hour
- Automatic fallback to rule engine if model latency > 50ms
- Data drift detection via Evidently AI

### Self-Critique
1. GNN inference at 50K TPS is challenging — may need to batch and use approximate neighbor lookups
2. Should add explainability layer (SHAP values) for compliance/audit requirements
3. Cold-start problem for new accounts — use transfer learning from similar exchange data"""
),

]

# ── TOPIC TEMPLATES FOR VARIATION ──────────────────────────────────────

CODING_TOPICS = [
    ("Implement a lock-free concurrent queue in {lang}", "Data Structures"),
    ("Build a {pattern} pattern in {lang} with proper error handling", "Design Patterns"),
    ("Create a streaming {format} parser that handles malformed input gracefully", "Parsing"),
    ("Implement a connection pool with health checking and circuit breaker in {lang}", "Infrastructure"),
    ("Build a type-safe query builder for {db} in {lang}", "Database"),
    ("Implement a distributed consistent hashing ring with virtual nodes in {lang}", "Distributed Systems"),
    ("Create a zero-copy {protocol} serializer/deserializer in {lang}", "Performance"),
    ("Build a plugin system with hot-reloading in {lang}", "Architecture"),
    ("Implement a B+ tree with efficient range queries in {lang}", "Data Structures"),
    ("Build a thread-safe object pool with lazy initialization in {lang}", "Concurrency"),
    ("Implement a Raft consensus algorithm (leader election + log replication) in {lang}", "Distributed Systems"),
    ("Create a rate limiter using the token bucket algorithm with {db} as backing store", "Infrastructure"),
    ("Build a compile-time dependency injection framework in {lang}", "Architecture"),
    ("Implement a write-ahead log (WAL) for crash recovery in {lang}", "Database"),
    ("Create a concurrent skip list with lock-free reads in {lang}", "Data Structures"),
    ("Build an LRU cache with TTL expiration and {protocol} interface in {lang}", "Caching"),
    ("Implement a Bloom filter with configurable false positive rate in {lang}", "Probabilistic"),
    ("Create a job scheduler with priority queues, retries, and dead letter handling in {lang}", "Infrastructure"),
    ("Build a reactive stream processing pipeline with backpressure in {lang}", "Streaming"),
    ("Implement a merkle tree for data integrity verification in {lang}", "Cryptography"),
    ("Create a CRDT (Conflict-free Replicated Data Type) set implementation in {lang}", "Distributed Systems"),
    ("Build a custom memory allocator (arena/slab) in {lang}", "Performance"),
    ("Implement a trie-based router for HTTP path matching in {lang}", "Web"),
    ("Create a schema migration system for {db} with rollback support in {lang}", "Database"),
    ("Build a feature flag service with gradual rollout support in {lang}", "Infrastructure"),
    ("Implement a gossip protocol for cluster membership in {lang}", "Distributed Systems"),
    ("Create a {format} schema validator with detailed error reporting in {lang}", "Validation"),
    ("Build a real-time change data capture (CDC) system for {db} in {lang}", "Database"),
    ("Implement a dag-based task executor with topological sorting in {lang}", "Scheduling"),
    ("Create a structured logging library with {format} output in {lang}", "Observability"),
    ("Build a finite state machine framework with typed transitions in {lang}", "Architecture"),
    ("Implement vector clock-based conflict detection for distributed systems in {lang}", "Distributed Systems"),
    ("Create a middleware pipeline pattern for {protocol} servers in {lang}", "Web"),
    ("Build an event-driven actor system with mailboxes in {lang}", "Concurrency"),
    ("Implement a persistent immutable data structure (HAMTrie) in {lang}", "Data Structures"),
]

MATH_TOPICS = [
    "Derive the backpropagation equations for a 3-layer neural network from scratch",
    "Prove the convergence of gradient descent for convex functions with L-smooth gradients",
    "Derive the closed-form solution for linear regression using matrix calculus",
    "Prove that the eigenvalues of a real symmetric matrix are all real",
    "Derive the KL divergence between two multivariate Gaussians",
    "Prove the universal approximation theorem for single hidden layer networks (sketch)",
    "Derive the ELBO (Evidence Lower Bound) for variational inference",
    "Prove the correctness of the Bellman equation for MDPs",
    "Derive the bias-variance decomposition for mean squared error",
    "Prove that stochastic gradient descent converges in expectation for convex objectives",
    "Derive the update equations for the EM algorithm applied to Gaussian mixture models",
    "Prove the no-free-lunch theorem for optimization (sketch)",
    "Derive the formula for the gradient of the softmax cross-entropy loss",
    "Prove that the Moore-Penrose pseudoinverse minimizes the L2 norm of the solution",
    "Derive the kernel trick and show why it avoids explicit feature space computation",
    "Prove that PCA finds the directions of maximum variance",
    "Derive the Lagrangian dual for the SVM optimization problem",
    "Prove that batch normalization reduces internal covariate shift (informal)",
    "Derive the policy gradient theorem (REINFORCE) from first principles",
    "Prove that dropout is equivalent to an approximate Bayesian inference scheme",
    "Derive the reparameterization trick used in VAEs and prove it gives lower variance gradients",
    "Prove the Johnson-Lindenstrauss lemma (random projections preserve distances)",
    "Derive the optimal learning rate schedule for Adam optimizer",
    "Prove that L1 regularization induces sparsity while L2 does not",
    "Derive the information gain criterion used in decision tree splitting",
    "Prove that the Gini impurity and entropy give similar splits in practice",
    "Derive the contrastive loss function and explain its geometric interpretation",
    "Prove that cosine similarity is equivalent to normalized dot product in inner product spaces",
    "Derive the equations for Kalman filter prediction and update steps",
    "Prove the convergence of the power iteration method for finding dominant eigenvalues",
]

REASONING_TOPICS = [
    "You have 12 balls, one is a different weight. You have a balance scale and 3 weighings. Find the odd ball and determine if it's heavier or lighter.",
    "A king wants to find the poisoned bottle among 1000 bottles using the minimum number of prisoners. How many prisoners are needed and what's the strategy?",
    "Three people check into a hotel room that costs $30. They each pay $10. The manager realizes it should be $25 and gives $5 to the bellboy to return. The bellboy keeps $2 and gives $1 back to each person. Now each person paid $9 (total $27), the bellboy has $2. That's $29. Where's the missing dollar?",
    "Design an algorithm to find the celebrity in a room of n people in O(n) time.",
    "You have two eggs and a 100-floor building. Find the critical floor (where egg breaks) using minimum worst-case drops. What's the strategy and how many drops?",
    "Prove that in any group of 6 people, there must be 3 mutual friends or 3 mutual strangers (Ramsey theory).",
    "A prisoner is told they'll be executed unless they solve this: 100 boxes each contain a unique number 1-100. 100 prisoners each must find their own number. Each can open 50 boxes. They can strategize beforehand but not communicate during. Find a strategy with >30% survival probability.",
    "You have 25 horses and can race 5 at a time with no timer. Find the fastest 3 horses in the minimum number of races.",
    "Two perfect logicians are told: a number between 1-100 is chosen. One is told the sum of digits, the other the product. They have a conversation and deduce the number. How?",
    "Solve the river crossing problem: a farmer must transport a fox, a chicken, and a sack of grain across a river. The boat holds the farmer and one item. The fox eats the chicken if left alone, the chicken eats the grain.",
    "Design an algorithm to detect a cycle in a linked list using O(1) space. Prove it always works.",
    "You have an 8x8 chessboard with two opposite corners removed. Can you tile it with 2x1 dominoes? Prove your answer.",
    "100 ants are on a 1-meter stick, each walking at 1cm/s in a random direction. When two ants meet, they reverse direction. Ants fall off at the ends. What's the maximum time until all ants fall off?",
    "A jailer offers a prisoner freedom if they can place a chess piece on one of 64 squares to encode a number 0-63 to a partner. The jailer places coins on each square randomly. The prisoner can flip exactly one coin. How do they encode the number?",
    "You have 3 light switches outside a room with 3 bulbs. You can enter the room exactly once. How do you determine which switch controls which bulb?",
    "Prove that the halting problem is undecidable using diagonalization.",
    "Design an algorithm for the stable matching problem (Gale-Shapley). Prove it always terminates with a stable matching.",
    "Given n points in a plane, design an O(n log n) algorithm to find the closest pair. Prove correctness.",
    "Solve the Byzantine Generals problem for 4 generals with 1 traitor. Show why 3 generals with 1 traitor is impossible.",
    "A group of 100 people wearing red/blue hats stand in a line. Each can see hats in front but not their own. Starting from back, each guesses their hat color. What strategy guarantees at least 99 correct guesses?",
]

SYSTEM_TOPICS = [
    "Design a real-time collaborative code editor like Google Docs but for code, supporting 10K concurrent users",
    "Architect a multi-chain DEX aggregator that finds optimal swap routes across 5+ blockchains",
    "Design a feature flag system that supports gradual rollouts, A/B testing, and instant kill switches at scale",
    "Build a real-time ML inference pipeline that auto-scales from 0 to 100K requests/sec",
    "Design an event-driven microservices architecture for a fintech platform with CQRS and event sourcing",
    "Architect a multi-tenant SaaS platform with per-tenant data isolation, custom domains, and usage-based billing",
    "Design a distributed task queue like Celery but with exactly-once semantics and priority scheduling",
    "Architect a real-time recommendation engine for an e-commerce platform with 100M products",
    "Design a global CDN with edge computing capabilities and dynamic content caching",
    "Build a secrets management system with automatic rotation, audit logging, and emergency revocation",
    "Design a real-time analytics pipeline processing 1M events/sec with sub-second query latency",
    "Architect a video transcoding platform that handles 10K concurrent uploads with adaptive bitrate",
    "Design a distributed rate limiter that works across 50 data centers with eventual consistency",
    "Build a database connection proxy that handles query routing, load balancing, and failover",
    "Design a CI/CD platform that supports 1000 concurrent builds with artifact caching and parallelization",
    "Architect a real-time fraud detection system for payment processing with <100ms latency",
    "Design a distributed tracing system compatible with OpenTelemetry for 10K microservices",
    "Build a serverless platform that cold-starts functions in <50ms with snapshot restore",
    "Design an API gateway with OAuth2, rate limiting, request transformation, and circuit breaking",
    "Architect a data lake with Delta Lake format, schema evolution, and time-travel queries",
    "Design a notification system supporting push, SMS, email, and webhook with delivery guarantees",
    "Build a container orchestration system with bin-packing, health checking, and rolling deploys",
    "Design a search engine with inverted indices, relevance scoring, and real-time indexing",
    "Architect a multiplayer game server supporting 100K concurrent players with state synchronization",
    "Design a log aggregation platform processing 1TB/day with full-text search and alerting",
]

AIML_TOPICS = [
    "Implement a GPT-style decoder-only transformer from scratch in PyTorch with KV-cache for efficient inference",
    "Build a complete RAG (Retrieval-Augmented Generation) pipeline with hybrid search and reranking",
    "Implement DPO (Direct Preference Optimization) training loop from scratch in PyTorch",
    "Design and implement a multi-armed bandit system with Thompson sampling for A/B testing",
    "Build a real-time anomaly detection system using autoencoders with online learning",
    "Implement flash attention from scratch and explain the IO-complexity advantages",
    "Build a model distillation pipeline: train a student model from a teacher model's outputs",
    "Implement a GAN training loop with Wasserstein loss and gradient penalty",
    "Design a feature store with online/offline serving and point-in-time correctness",
    "Implement beam search with length normalization and diverse beam groups for text generation",
    "Build a reinforcement learning agent (PPO) for a custom environment from scratch",
    "Implement a mixture-of-experts (MoE) layer with top-k routing and load balancing loss",
    "Design a ML pipeline with experiment tracking, model registry, and A/B deployment",
    "Implement rotary position embeddings (RoPE) and explain why they generalize to longer sequences",
    "Build a semantic search engine with bi-encoder retrieval and cross-encoder reranking",
    "Implement grouped query attention (GQA) and explain the KV-cache memory savings",
    "Design a continuous training pipeline with data drift detection and automatic retraining",
    "Implement speculative decoding for LLM inference acceleration",
    "Build a RLHF training pipeline with reward model training and PPO fine-tuning",
    "Implement a custom CUDA kernel for matrix multiplication and compare with cuBLAS",
]

DEVOPS_TOPICS = [
    "Design a GitOps-based deployment system with automatic rollback on SLO violations",
    "Build a Kubernetes operator for managing stateful applications with custom scaling logic",
    "Design a chaos engineering platform that systematically tests system resilience",
    "Architect a zero-downtime database migration strategy for a 10TB PostgreSQL database",
    "Design a multi-region active-active deployment with conflict resolution for eventual consistency",
    "Build an infrastructure-as-code pipeline with drift detection and automatic remediation",
    "Design a cost optimization system for cloud infrastructure with automatic right-sizing",
    "Architect a service mesh with mTLS, traffic shaping, and canary deployments",
    "Design a disaster recovery system with RPO <1min and RTO <5min across regions",
    "Build a platform engineering system with golden paths, self-service, and guardrails",
]

QUANT_TOPICS = [
    "Implement a Black-Scholes option pricing model with Greeks calculation in Python",
    "Design a real-time order book matching engine with price-time priority",
    "Implement a pairs trading strategy with cointegration testing and mean reversion signals",
    "Build a risk management system calculating VaR and CVaR using Monte Carlo simulation",
    "Design a high-frequency trading system architecture with sub-microsecond latency",
    "Implement a portfolio optimization system using Modern Portfolio Theory with constraints",
    "Build a market microstructure simulator with limit order book dynamics",
    "Design a backtesting framework with walk-forward optimization and regime detection",
    "Implement a volatility surface calibration model using SABR parameterization",
    "Build a real-time position management system with cross-asset margin calculation",
]

WEB3_TOPICS = [
    "Implement a Solidity smart contract for a decentralized lending protocol with liquidation mechanics",
    "Design a cross-chain bridge architecture with security guarantees and finality handling",
    "Build an EVM-compatible indexer that tracks events across 1000+ contracts in real-time",
    "Implement a MEV-resistant transaction ordering protocol",
    "Design a decentralized identity system with verifiable credentials and zero-knowledge proofs",
    "Build an on-chain governance system with quadratic voting and time-locked execution",
    "Implement an AMM (Automated Market Maker) with concentrated liquidity like Uniswap V3",
    "Design a Layer 2 rollup architecture with fraud proofs and state compression",
    "Build a decentralized oracle network with stake-weighted consensus and dispute resolution",
    "Implement a gas-optimized NFT contract with lazy minting and royalty enforcement",
]

LANGS = ["Python", "Rust", "Go", "TypeScript", "Java", "C++", "Kotlin", "Scala"]
PATTERNS = ["Circuit Breaker", "Saga", "CQRS", "Event Sourcing", "Outbox", "Bulkhead", "Retry", "Sidecar", "Ambassador", "Strangler Fig"]
FORMATS = ["JSON", "Protobuf", "MessagePack", "CBOR", "Avro", "Parquet", "Arrow"]
DBS = ["PostgreSQL", "MongoDB", "DynamoDB", "ClickHouse", "Redis", "CockroachDB", "ScyllaDB", "SQLite"]
PROTOCOLS = ["gRPC", "WebSocket", "MQTT", "GraphQL", "HTTP/3", "AMQP"]

DIFFICULTY_MODIFIERS = [
    "",  # No modifier
    "Provide a solution optimized for production use at scale.",
    "Walk me through your reasoning step-by-step, including any dead ends you consider.",
    "Include benchmarks and performance analysis in your solution.",
    "Compare at least 3 different approaches with pros and cons before implementing the best one.",
    "Include comprehensive error handling and edge case analysis.",
    "Design this for a team of 50 engineers to maintain over 5 years.",
    "Optimize for minimal memory usage and explain your memory model.",
    "Include a test suite with property-based testing.",
    "Make this work in a distributed environment with network partitions.",
    "Self-critique your solution and suggest 3 improvements.",
    "Explain the theoretical foundations before implementing.",
    "Design this with backward compatibility constraints in mind.",
    "Include observability (metrics, traces, logs) in your implementation.",
    "Optimize for cold-start latency in a serverless environment.",
]

CONTEXT_PREFIXES = [
    "",
    "You're a senior engineer at a FAANG company. ",
    "You're preparing for a system design interview. ",
    "You're architecting a greenfield project for a Series A startup. ",
    "You're migrating a legacy monolith. ",
    "You're building for a regulated financial services environment. ",
    "You're designing for a healthcare platform with HIPAA compliance. ",
    "You're optimizing an existing system that's hitting scaling limits. ",
    "You're teaching a junior engineer. Explain thoroughly. ",
    "You're writing a technical RFC for your team. ",
]


def generate_variation_prompt() -> str:
    """Generate a randomized prompt from templates with modifiers for uniqueness."""
    category = random.choice(["coding", "coding", "math", "reasoning", "system", "aiml", "devops", "quant", "web3"])
    
    if category == "coding":
        template, _ = random.choice(CODING_TOPICS)
        base = template.format(
            lang=random.choice(LANGS),
            pattern=random.choice(PATTERNS),
            format=random.choice(FORMATS),
            db=random.choice(DBS),
            protocol=random.choice(PROTOCOLS),
        )
    elif category == "math":
        base = random.choice(MATH_TOPICS)
    elif category == "reasoning":
        base = random.choice(REASONING_TOPICS)
    elif category == "aiml":
        base = random.choice(AIML_TOPICS)
    elif category == "devops":
        base = random.choice(DEVOPS_TOPICS)
    elif category == "quant":
        base = random.choice(QUANT_TOPICS)
    elif category == "web3":
        base = random.choice(WEB3_TOPICS)
    else:
        base = random.choice(SYSTEM_TOPICS)
    
    # Add context prefix and difficulty modifier for uniqueness
    prefix = random.choice(CONTEXT_PREFIXES)
    modifier = random.choice(DIFFICULTY_MODIFIERS)
    
    parts = [p for p in [prefix + base, modifier] if p]
    return " ".join(parts)


def generate_dataset(n_examples: int, output_path: str, seed: int = 42):
    """Generate the training dataset as JSONL."""
    random.seed(seed)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    # Merge all seed examples
    all_examples = list(EXAMPLES)
    for user_q, assistant_a in (REASONING_EXAMPLES + MATH_EXAMPLES + CODING_EXAMPLES + AIML_EXAMPLES + SYSTEMS_EXAMPLES):
        all_examples.append(fmt(user_q, assistant_a))

    written = 0
    with open(output_path, "w", encoding="utf-8") as f:
        # Write all seed examples first
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            written += 1
        
        # Generate variation prompts (without responses — marked for completion)
        remaining = n_examples - written
        seen = set()
        for _ in range(max(0, remaining)):
            prompt = generate_variation_prompt()
            if prompt in seen:
                continue
            seen.add(prompt)
            
            placeholder = fmt(
                prompt,
                f"[RESPONSE PLACEHOLDER — Use an LLM API to generate a high-quality response for this prompt following the style guidelines]"
            )
            f.write(json.dumps(placeholder, ensure_ascii=False) + "\n")
            written += 1
    
    print(f"[OK] Generated {written} examples -> {output_path}")
    print(f"  - {len(all_examples)} seed examples with full responses")
    print(f"  - {written - len(all_examples)} template variations (need response generation)")
    return written


def generate_with_api(input_path: str, output_path: str, api: str = "openai"):
    """Fill in placeholder responses using an LLM API (requires API key)."""
    try:
        if api == "openai":
            from openai import OpenAI
            client = OpenAI()
        else:
            raise ValueError(f"Unsupported API: {api}")
    except ImportError:
        print(f"Install the {api} package: pip install {api}")
        return

    filled = 0
    with open(input_path, "r") as fin, open(output_path, "w") as fout:
        for line in fin:
            ex = json.loads(line)
            text = ex["text"]
            
            if "[RESPONSE PLACEHOLDER" in text:
                # Extract user prompt
                user_start = text.find("<|im_start|>user\n") + len("<|im_start|>user\n")
                user_end = text.find("<|im_end|>", user_start)
                user_prompt = text[user_start:user_end]
                
                # Generate response
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": SYS_PROMPT + "\n\nProvide extremely detailed, step-by-step solutions with multiple approaches, self-critique, and production-grade code where applicable."},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=4096,
                    temperature=0.7,
                )
                assistant_text = response.choices[0].message.content
                ex = fmt(user_prompt, assistant_text)
                filled += 1
            
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
    
    print(f"[OK] Filled {filled} placeholder responses -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic training data for LoRA fine-tuning")
    sub = parser.add_subparsers(dest="command")
    
    # Generate command
    gen = sub.add_parser("generate", help="Generate dataset with seed examples + template variations")
    gen.add_argument("-n", "--num-examples", type=int, default=50, help="Total number of examples")
    gen.add_argument("-o", "--output", default="dataset.jsonl", help="Output JSONL file path")
    gen.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
    
    # Fill command
    fill = sub.add_parser("fill", help="Fill placeholder responses using LLM API")
    fill.add_argument("-i", "--input", required=True, help="Input JSONL with placeholders")
    fill.add_argument("-o", "--output", default="dataset_filled.jsonl", help="Output JSONL")
    fill.add_argument("--api", default="openai", choices=["openai"], help="API to use")
    
    # Stats command
    stats = sub.add_parser("stats", help="Show dataset statistics")
    stats.add_argument("-i", "--input", required=True, help="Input JSONL file")
    
    args = parser.parse_args()
    
    if args.command == "generate":
        generate_dataset(args.num_examples, args.output, args.seed)
    elif args.command == "fill":
        generate_with_api(args.input, args.output, args.api)
    elif args.command == "stats":
        total = complete = placeholders = 0
        with open(args.input, encoding="utf-8") as f:
            for line in f:
                total += 1
                if "[RESPONSE PLACEHOLDER" in line:
                    placeholders += 1
                else:
                    complete += 1
        print(f"Total: {total} | Complete: {complete} | Placeholders: {placeholders}")
    else:
        parser.print_help()
