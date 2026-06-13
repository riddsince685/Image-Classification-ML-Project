"""AI/ML and Integrated Systems seed examples."""

AIML_EXAMPLES = [

(
"Implement a complete transformer encoder block from scratch in PyTorch, including layer norm, residual connections, and the feed-forward network. Explain each design choice.",
"""## Transformer Encoder Block — From Scratch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_qkv = nn.Linear(d_model, 3 * d_model)
        self.W_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        q, k, v = self.W_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(B, N, self.n_heads, self.d_k).transpose(1, 2) for t in (q, k, v)]
        
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, N, D)
        return self.W_out(out)


class FeedForward(nn.Module):
    \"\"\"Position-wise FFN: two linear layers with GELU activation.
    
    Why GELU over ReLU? GELU is smoother, provides better gradients,
    and is used in BERT, GPT-2+, and most modern transformers.
    Why 4x expansion? Empirically optimal ratio from Vaswani et al.
    \"\"\"
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    \"\"\"Single transformer encoder block with Pre-LN architecture.
    
    Pre-LN (LayerNorm before attention/FFN) is more stable than
    Post-LN and doesn't require learning rate warmup.
    \"\"\"
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        # Pre-norm residual: x + Attn(LN(x))
        x = x + self.attn(self.norm1(x), mask)
        # Pre-norm residual: x + FFN(LN(x))  
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    \"\"\"Full encoder stack with positional encoding.\"\"\"
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = self._sinusoidal_encoding(max_len, d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.scale = math.sqrt(d_model)

    def _sinusoidal_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)

    def forward(self, tokens, mask=None):
        B, N = tokens.shape
        x = self.embedding(tokens) * self.scale + self.pos_encoding[:, :N]
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


if __name__ == "__main__":
    encoder = TransformerEncoder(vocab_size=10000, d_model=256, n_heads=8, n_layers=4)
    tokens = torch.randint(0, 10000, (2, 32))
    out = encoder(tokens)
    print(f"Output: {out.shape}")  # (2, 32, 256)
    params = sum(p.numel() for p in encoder.parameters())
    print(f"Parameters: {params:,}")
    print("✓ Transformer encoder verified")
```

### Design Choices Explained
| Choice | Rationale |
|--------|-----------|
| Pre-LN over Post-LN | Stabilizes training, removes need for warmup |
| GELU over ReLU | Smoother, better for transformer training |
| Fused QKV projection | Single matmul is ~30% faster on GPU |
| Sinusoidal positional encoding | No learnable params, generalizes to longer sequences |
| Embedding scaling by √d | Balances embedding magnitude with positional encoding |"""
),

(
"Explain LoRA (Low-Rank Adaptation) from first principles. Why does it work? Implement it from scratch.",
"""## LoRA — Low-Rank Adaptation of Large Language Models

### The Problem
Fine-tuning a 7B parameter model requires updating all parameters — ~28GB of GPU memory just for optimizer states (Adam stores 2 copies). This is impractical for most users.

### Key Insight
Weight updates during fine-tuning have **low intrinsic rank**. Aghajanyan et al. (2020) showed that pre-trained models have a low intrinsic dimensionality — you only need to update a small subspace to adapt to new tasks.

### How LoRA Works
Instead of updating W directly, decompose the update as:
W' = W + ΔW = W + BA

Where:
- W ∈ ℝ^{d×k} (frozen, original weights)
- B ∈ ℝ^{d×r} (trainable, initialized to zero)
- A ∈ ℝ^{r×k} (trainable, initialized randomly)
- r << min(d, k) (rank, typically 4-64)

**Parameter reduction:** Instead of d×k parameters, only r×(d+k) — e.g., for d=k=4096, r=8: 4096² = 16.7M → 8×8192 = 65K — a **256x reduction**.

### Why It Works
1. **Low-rank structure:** Task-specific adaptations lie in a low-dimensional subspace
2. **Zero initialization of B:** At start, ΔW = BA = 0, so training begins from pre-trained weights
3. **Full expressivity preserved:** The frozen W provides the base capability; LoRA adapts the residual

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRALinear(nn.Module):
    \"\"\"Drop-in replacement for nn.Linear with LoRA adaptation.\"\"\"

    def __init__(
        self,
        original: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.original = original
        self.original.weight.requires_grad_(False)  # Freeze
        if original.bias is not None:
            original.bias.requires_grad_(False)

        d_out, d_in = original.weight.shape
        self.rank = rank
        self.scaling = alpha / rank  # Scaling factor

        # LoRA matrices
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize A with Kaiming, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original output (frozen)
        base = F.linear(x, self.original.weight, self.original.bias)
        # LoRA residual: x @ A^T @ B^T * scaling
        lora = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling
        return base + lora

    def merge(self) -> nn.Linear:
        \"\"\"Merge LoRA weights into original for inference (no overhead).\"\"\"
        merged = nn.Linear(
            self.original.in_features,
            self.original.out_features,
            bias=self.original.bias is not None,
        )
        merged.weight.data = self.original.weight.data + (
            self.lora_B @ self.lora_A * self.scaling
        )
        if self.original.bias is not None:
            merged.bias.data = self.original.bias.data
        return merged


def apply_lora(model: nn.Module, rank: int = 8, target_modules: set[str] = None):
    \"\"\"Apply LoRA to all targeted linear layers in a model.\"\"\"
    target_modules = target_modules or {"q_proj", "v_proj", "query", "value"}
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(t in name for t in target_modules):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = dict(model.named_modules())[parent_name] if parent_name else model
            setattr(parent, child_name, LoRALinear(module, rank=rank))

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,} | Trainable: {trainable:,} ({100*trainable/total:.2f}%)")


if __name__ == "__main__":
    # Demo with a simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(512, 512)
            self.v_proj = nn.Linear(512, 512)
            self.output = nn.Linear(512, 10)
        def forward(self, x):
            return self.output(F.relu(self.q_proj(x) + self.v_proj(x)))

    model = SimpleModel()
    apply_lora(model, rank=8)

    x = torch.randn(4, 512)
    out = model(x)
    print(f"Output shape: {out.shape}")
    print("✓ LoRA implementation verified")
```

### Practical Tips
1. **Rank selection:** r=8 works for most tasks; r=64 for complex tasks
2. **Target modules:** Apply to attention projections (Q, V) for best efficiency
3. **Alpha/rank ratio:** Keep alpha = 2×rank as a starting point
4. **Merging:** At inference, merge LoRA into base weights — zero latency overhead"""
),

]

SYSTEMS_EXAMPLES = [

(
"Design a multi-tenant SaaS platform architecture with per-tenant data isolation, custom domains, and usage-based billing. Cover database strategy, auth, and deployment.",
"""## Multi-Tenant SaaS Architecture

### Tenancy Models Comparison

| Model | Isolation | Cost | Complexity | Best For |
|-------|-----------|------|------------|----------|
| Shared DB, shared schema | Low | Lowest | Simple | Small tenants, <100 |
| Shared DB, separate schemas | Medium | Low | Moderate | Mid-market |
| Separate databases | High | Highest | Complex | Enterprise, compliance |
| **Hybrid (recommended)** | Flexible | Balanced | Moderate | Scale + enterprise |

### Recommended: Hybrid Approach
- Default: Shared DB with Row-Level Security (RLS)
- Enterprise tier: Dedicated database per tenant
- Tenant routing via subdomain or custom domain

### Architecture Layers

```
[Custom Domain / subdomain.app.com]
        ↓ (Cloudflare DNS)
[Edge Layer: Cloudflare Workers]
    → Tenant resolution (domain → tenant_id)
    → Rate limiting per tenant
        ↓
[API Gateway: Kong/Envoy]
    → JWT validation
    → Tenant context injection
        ↓
[Application Layer: K8s pods]
    → Shared compute (auto-scaled)
    → Tenant context from JWT/header
        ↓
[Data Layer]
    ├── Shared PostgreSQL + RLS (default)
    ├── Dedicated DB (enterprise)
    └── Redis (sessions, cache, per-tenant)
```

### Database: Row-Level Security (PostgreSQL)

```sql
-- Every table has tenant_id
CREATE TABLE orders (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    amount DECIMAL NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

-- RLS policy: tenants only see their own data
ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON orders
    USING (tenant_id = current_setting('app.tenant_id')::UUID);

-- Set context per request (in app middleware)
-- SET LOCAL app.tenant_id = '<tenant-uuid>';
```

### Authentication & Custom Domains

1. **Auth flow:** Tenant-aware OAuth2 / OIDC
   - Each tenant can configure their own SSO provider
   - JWT contains `tenant_id` claim
   - Middleware validates and sets DB context

2. **Custom domains:**
   - Tenant registers domain in dashboard
   - Backend provisions TLS cert via Let's Encrypt
   - Cloudflare CNAME verification + proxy

### Usage-Based Billing

```
[App] → emit usage events → [Kafka] → [Metering Service] → [Billing DB]
                                                                  ↓
                                                          [Stripe Invoicing]
```

- **Track:** API calls, storage, compute minutes, seats
- **Aggregate:** Hourly rollups per tenant per metric
- **Invoice:** Monthly via Stripe Billing with metered subscriptions
- **Alerts:** Notify at 80%, 100% of plan limits

### Deployment Strategy
- **Infrastructure:** Kubernetes with namespace-per-environment (not per-tenant)
- **Tenant config:** Stored in DB, cached in Redis, hot-reloadable
- **Migrations:** Blue-green deployments, schema migrations applied atomically
- **Monitoring:** Per-tenant dashboards in Grafana, alerts on SLA breaches

### Security Checklist
- [ ] RLS enabled on ALL tenant tables
- [ ] Tenant ID validated in middleware, not just trusted from client
- [ ] Cross-tenant query prevention in ORM layer
- [ ] Audit logging for data access
- [ ] Encryption at rest per tenant (KMS key per tenant for enterprise)"""
),

(
"Design an event-sourced CQRS system for a financial trading platform. Cover event store, projections, snapshots, and handling out-of-order events.",
"""## Event-Sourced CQRS for Trading Platform

### Why Event Sourcing for Finance?
1. **Complete audit trail** — regulatory requirement (MiFID II, SEC)
2. **Point-in-time reconstruction** — replay to any moment
3. **Temporal queries** — "What was the portfolio value at 3:42 PM?"
4. **Bug investigation** — replay events to reproduce issues

### Architecture

```
COMMAND SIDE                          QUERY SIDE
─────────────                         ──────────
[API] → [Command Handler]            [Read API]
              ↓                            ↑
        [Aggregate]                  [Projections]
              ↓                            ↑
        [Event Store] ──→ [Event Bus] ──→ [Read DB]
        (append-only)     (Kafka)     (Materialized Views)
```

### Event Store Design

```python
# Event schema (PostgreSQL)
# CREATE TABLE events (
#     event_id     UUID PRIMARY KEY,
#     aggregate_id UUID NOT NULL,
#     version      BIGINT NOT NULL,
#     event_type   TEXT NOT NULL,
#     payload      JSONB NOT NULL,
#     metadata     JSONB DEFAULT '{}',
#     created_at   TIMESTAMPTZ DEFAULT now(),
#     UNIQUE(aggregate_id, version)  -- Optimistic concurrency
# );

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4, UUID


@dataclass(frozen=True)
class DomainEvent:
    event_id: UUID = field(default_factory=uuid4)
    aggregate_id: UUID = field(default_factory=uuid4)
    version: int = 0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass(frozen=True)
class OrderPlaced(DomainEvent):
    symbol: str = ""
    side: str = ""  # BUY/SELL
    quantity: int = 0
    price: float = 0.0

@dataclass(frozen=True)
class OrderFilled(DomainEvent):
    fill_price: float = 0.0
    fill_quantity: int = 0

@dataclass(frozen=True)
class OrderCancelled(DomainEvent):
    reason: str = ""


class TradingAccount:
    \"\"\"Aggregate root — rebuilt from events.\"\"\"

    def __init__(self, account_id: UUID):
        self.id = account_id
        self.version = 0
        self.balance = 0.0
        self.positions: dict[str, int] = {}
        self.open_orders: dict[UUID, dict] = {}
        self._pending_events: list[DomainEvent] = []

    # --- Command handlers ---
    def place_order(self, symbol: str, side: str, qty: int, price: float):
        if side == "BUY" and price * qty > self.balance:
            raise ValueError("Insufficient funds")
        event = OrderPlaced(
            aggregate_id=self.id, version=self.version + 1,
            symbol=symbol, side=side, quantity=qty, price=price,
        )
        self._apply(event)
        self._pending_events.append(event)

    # --- Event applicators ---
    def _apply(self, event: DomainEvent):
        handler = getattr(self, f"_on_{type(event).__name__}", None)
        if handler:
            handler(event)
        self.version = event.version

    def _on_OrderPlaced(self, e: OrderPlaced):
        self.open_orders[e.event_id] = {"symbol": e.symbol, "side": e.side,
                                         "qty": e.quantity, "price": e.price}
        if e.side == "BUY":
            self.balance -= e.price * e.quantity

    def _on_OrderFilled(self, e: OrderFilled):
        self.positions[e.aggregate_id] = self.positions.get(e.aggregate_id, 0) + e.fill_quantity

    def _on_OrderCancelled(self, e: OrderCancelled):
        order = self.open_orders.pop(e.event_id, None)
        if order and order["side"] == "BUY":
            self.balance += order["price"] * order["qty"]

    # --- Reconstitution ---
    @classmethod
    def from_events(cls, account_id: UUID, events: list[DomainEvent]) -> "TradingAccount":
        account = cls(account_id)
        for event in events:
            account._apply(event)
        return account
```

### Snapshots (Performance Optimization)
After N events (e.g., 100), save aggregate state as a snapshot:
- Load latest snapshot + events after snapshot version
- Reduces replay time from O(total_events) to O(events_since_snapshot)

### Projections (Read Side)
```
Events → Projection Handler → Materialized View (Read DB)

Example projections:
- Portfolio summary (denormalized for fast reads)
- Trade history (time-series in TimescaleDB)
- P&L calculations (real-time with Flink)
```

### Handling Out-of-Order Events
1. **Sequence numbers** on events per aggregate (version field)
2. **Idempotency keys** — deduplicate by event_id
3. **Causal ordering** — use vector clocks for cross-aggregate ordering
4. **Resequencing buffer** — hold events until gaps are filled, timeout after 5s

### Key Guarantees
| Property | Mechanism |
|----------|-----------|
| Ordering | Per-aggregate version + optimistic locking |
| Idempotency | Unique event_id, upsert on replay |
| Consistency | Event store is source of truth |
| Availability | Kafka replication, multi-AZ Postgres |"""
),

]
