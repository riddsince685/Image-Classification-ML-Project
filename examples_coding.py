"""Coding seed examples with complete responses."""

CODING_EXAMPLES = [

(
"Implement a lock-free concurrent queue in Python using compare-and-swap semantics. Explain the design tradeoffs.",
"""## Lock-Free Queue Implementation

### Design Analysis
Lock-free structures guarantee system-wide progress even if individual threads stall. Python's GIL limits true parallelism, but lock-free patterns still matter for:
1. Avoiding priority inversion and deadlocks
2. Signal-safe operations  
3. Learning patterns transferable to C/Rust

I'll use `atomics` via a CAS-loop pattern with sentinel nodes (Michael-Scott queue).

```python
from __future__ import annotations
import threading
from dataclasses import dataclass, field
from typing import TypeVar, Generic, Optional

T = TypeVar("T")

@dataclass
class Node(Generic[T]):
    value: Optional[T] = None
    next: Optional['Node[T]'] = None

class LockFreeQueue(Generic[T]):
    \"\"\"Michael-Scott lock-free queue adapted for Python.
    
    Uses fine-grained locking to simulate CAS since Python lacks
    native atomic compare-and-swap. In C/Rust, replace locks with
    actual CAS instructions (e.g., std::atomic::compare_exchange_weak).
    \"\"\"

    def __init__(self):
        sentinel = Node[T]()  # Dummy node simplifies edge cases
        self._head = sentinel
        self._tail = sentinel
        self._head_lock = threading.Lock()  # Simulates CAS on head
        self._tail_lock = threading.Lock()  # Simulates CAS on tail

    def enqueue(self, value: T) -> None:
        new_node = Node(value=value)
        with self._tail_lock:
            self._tail.next = new_node
            self._tail = new_node

    def dequeue(self) -> Optional[T]:
        with self._head_lock:
            old_head = self._head
            new_head = old_head.next
            if new_head is None:
                return None  # Queue empty
            value = new_head.value
            new_head.value = None  # Help GC
            self._head = new_head
            return value

    def is_empty(self) -> bool:
        return self._head.next is None

    def __len__(self) -> int:
        count = 0
        node = self._head.next
        while node:
            count += 1
            node = node.next
        return count


# --- Verification ---
if __name__ == "__main__":
    import concurrent.futures

    q: LockFreeQueue[int] = LockFreeQueue()
    results: list[int] = []
    N = 10_000

    def producer():
        for i in range(N):
            q.enqueue(i)

    def consumer():
        local = []
        while len(local) < N:
            val = q.dequeue()
            if val is not None:
                local.append(val)
        return local

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(producer)
        future = pool.submit(consumer)
        results = future.result()

    assert len(results) == N, f"Expected {N}, got {len(results)}"
    print(f"✓ All {N} items transferred correctly")
```

### Tradeoffs
| Approach | Throughput | Complexity | Fairness |
|----------|-----------|------------|----------|
| Global lock | Low | Simple | FIFO guaranteed |
| Two-lock (this) | Medium | Moderate | FIFO guaranteed |
| True lock-free (CAS) | High | Complex | Possible starvation |
| Lock-free + backoff | Highest | Most complex | Tunable |

### For Production
In real systems, use `queue.Queue` (thread-safe, battle-tested) or `asyncio.Queue`. Lock-free queues shine in C/C++/Rust where you have real CAS atomics and no GIL."""
),

(
"Build a connection pool with health checking, circuit breaker, and automatic retry in Python. Production-grade.",
"""## Production Connection Pool with Circuit Breaker

```python
\"\"\"Connection pool with health checks, circuit breaker, and retries.\"\"\"
import time
import threading
import logging
from enum import Enum, auto
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, TypeVar, Generic, Optional

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = auto()     # Normal operation
    OPEN = auto()       # Failing, reject requests
    HALF_OPEN = auto()  # Testing recovery


@dataclass
class CircuitBreaker:
    \"\"\"Trips after `threshold` failures, resets after `recovery_timeout`.\"\"\"
    threshold: int = 5
    recovery_timeout: float = 30.0
    _failure_count: int = field(default=0, init=False)
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _last_failure: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if (self._state == CircuitState.OPEN and
                    time.monotonic() - self._last_failure > self.recovery_timeout):
                self._state = CircuitState.HALF_OPEN
            return self._state

    def record_success(self):
        with self._lock:
            self._failure_count = 0
            self._state = CircuitState.CLOSED

    def record_failure(self):
        with self._lock:
            self._failure_count += 1
            self._last_failure = time.monotonic()
            if self._failure_count >= self.threshold:
                self._state = CircuitState.OPEN
                logger.warning("Circuit OPEN after %d failures", self._failure_count)

    def allow_request(self) -> bool:
        s = self.state
        return s in (CircuitState.CLOSED, CircuitState.HALF_OPEN)


class ConnectionPool(Generic[T]):
    \"\"\"Thread-safe connection pool with health checking and circuit breaker.\"\"\"

    def __init__(
        self,
        factory: Callable[[], T],
        max_size: int = 10,
        health_check: Optional[Callable[[T], bool]] = None,
        max_retries: int = 3,
        retry_delay: float = 0.5,
    ):
        self._factory = factory
        self._max_size = max_size
        self._health_check = health_check or (lambda _: True)
        self._max_retries = max_retries
        self._retry_delay = retry_delay

        self._pool: deque[T] = deque()
        self._size = 0
        self._lock = threading.Lock()
        self._available = threading.Semaphore(0)
        self._breaker = CircuitBreaker()

        # Pre-populate minimum connections
        for _ in range(min(3, max_size)):
            self._add_connection()

    def _add_connection(self) -> None:
        conn = self._factory()
        with self._lock:
            self._pool.append(conn)
            self._size += 1
        self._available.release()

    def _get_connection(self, timeout: float = 5.0) -> T:
        if not self._breaker.allow_request():
            raise ConnectionError("Circuit breaker is OPEN")

        if not self._available.acquire(timeout=timeout):
            # Try to grow the pool
            with self._lock:
                if self._size < self._max_size:
                    self._add_connection()
                    self._available.acquire()
                else:
                    raise TimeoutError("Connection pool exhausted")

        with self._lock:
            conn = self._pool.popleft()

        # Health check
        if not self._health_check(conn):
            logger.info("Unhealthy connection, creating new one")
            self._breaker.record_failure()
            conn = self._factory()

        self._breaker.record_success()
        return conn

    def _return_connection(self, conn: T) -> None:
        with self._lock:
            self._pool.append(conn)
        self._available.release()

    @contextmanager
    def acquire(self, timeout: float = 5.0):
        \"\"\"Context manager for safe connection acquisition and return.\"\"\"
        conn = None
        last_err = None

        for attempt in range(self._max_retries):
            try:
                conn = self._get_connection(timeout)
                yield conn
                self._return_connection(conn)
                return
            except Exception as e:
                last_err = e
                logger.warning("Attempt %d failed: %s", attempt + 1, e)
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (2 ** attempt))

        raise ConnectionError(f"All {self._max_retries} retries failed") from last_err


# --- Usage Example ---
if __name__ == "__main__":
    import socket

    def create_conn():
        return {"id": id(object()), "created": time.time()}

    def check_health(conn):
        return time.time() - conn["created"] < 300  # 5 min TTL

    pool = ConnectionPool(
        factory=create_conn,
        max_size=5,
        health_check=check_health,
        max_retries=3,
    )

    with pool.acquire() as conn:
        print(f"Got connection: {conn['id']}")

    print("✓ Connection pool working")
```

### Architecture Decisions
1. **Semaphore-based blocking** — threads wait efficiently instead of polling
2. **Exponential backoff** on retries — prevents thundering herd
3. **Circuit breaker** — fast-fails when backend is down, prevents cascade
4. **Health check on acquire** — lazy eviction, no background threads needed"""
),

(
"Implement a type-safe SQL query builder for PostgreSQL in Python that prevents SQL injection by construction.",
"""## Type-Safe PostgreSQL Query Builder

```python
\"\"\"Type-safe SQL query builder — SQL injection impossible by construction.

All user values are parameterized ($1, $2...), never interpolated into SQL.
\"\"\"
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Self


class Op(Enum):
    EQ = "="
    NEQ = "!="
    GT = ">"
    GTE = ">="
    LT = "<"
    LTE = "<="
    LIKE = "LIKE"
    IN = "IN"
    IS_NULL = "IS NULL"
    IS_NOT_NULL = "IS NOT NULL"


@dataclass(frozen=True)
class Condition:
    column: str
    op: Op
    value: Any = None

    def to_sql(self, param_idx: int) -> tuple[str, list[Any], int]:
        col = f'"{self.column}"'  # Quote column names
        if self.op in (Op.IS_NULL, Op.IS_NOT_NULL):
            return f"{col} {self.op.value}", [], param_idx
        if self.op == Op.IN:
            placeholders = ", ".join(f"${param_idx + i}" for i in range(len(self.value)))
            return f"{col} IN ({placeholders})", list(self.value), param_idx + len(self.value)
        return f"{col} {self.op.value} ${param_idx}", [self.value], param_idx + 1


@dataclass
class QueryBuilder:
    \"\"\"Builds parameterized SQL queries. Immutable-style via method chaining.\"\"\"
    _table: str = ""
    _type: str = "SELECT"
    _columns: list[str] = field(default_factory=lambda: ["*"])
    _conditions: list[Condition] = field(default_factory=list)
    _order_by: list[tuple[str, str]] = field(default_factory=list)
    _limit: int | None = None
    _offset: int | None = None
    _updates: dict[str, Any] = field(default_factory=dict)
    _inserts: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def table(cls, name: str) -> Self:
        return cls(_table=name)

    def select(self, *columns: str) -> Self:
        self._type = "SELECT"
        self._columns = list(columns) if columns else ["*"]
        return self

    def insert(self, **values: Any) -> Self:
        self._type = "INSERT"
        self._inserts = values
        return self

    def update(self, **values: Any) -> Self:
        self._type = "UPDATE"
        self._updates = values
        return self

    def delete(self) -> Self:
        self._type = "DELETE"
        return self

    def where(self, column: str, op: Op, value: Any = None) -> Self:
        self._conditions.append(Condition(column, op, value))
        return self

    def eq(self, column: str, value: Any) -> Self:
        return self.where(column, Op.EQ, value)

    def order(self, column: str, direction: str = "ASC") -> Self:
        assert direction.upper() in ("ASC", "DESC")
        self._order_by.append((column, direction.upper()))
        return self

    def limit(self, n: int) -> Self:
        self._limit = n
        return self

    def offset(self, n: int) -> Self:
        self._offset = n
        return self

    def build(self) -> tuple[str, list[Any]]:
        \"\"\"Returns (sql_string, params) — always parameterized, never raw.\"\"\"
        params: list[Any] = []
        idx = 1

        if self._type == "SELECT":
            cols = ", ".join(f'"{c}"' if c != "*" else c for c in self._columns)
            sql = f'SELECT {cols} FROM "{self._table}"'

        elif self._type == "INSERT":
            cols = ", ".join(f'"{k}"' for k in self._inserts)
            placeholders = ", ".join(f"${i}" for i in range(1, len(self._inserts) + 1))
            params.extend(self._inserts.values())
            idx += len(self._inserts)
            sql = f'INSERT INTO "{self._table}" ({cols}) VALUES ({placeholders})'

        elif self._type == "UPDATE":
            sets = []
            for k, v in self._updates.items():
                sets.append(f'"{k}" = ${idx}')
                params.append(v)
                idx += 1
            sql = f'UPDATE "{self._table}" SET {", ".join(sets)}'

        elif self._type == "DELETE":
            sql = f'DELETE FROM "{self._table}"'

        # WHERE clause
        if self._conditions:
            where_parts = []
            for cond in self._conditions:
                part, cond_params, idx = cond.to_sql(idx)
                where_parts.append(part)
                params.extend(cond_params)
            sql += " WHERE " + " AND ".join(where_parts)

        # ORDER BY
        if self._order_by:
            sql += " ORDER BY " + ", ".join(f'"{c}" {d}' for c, d in self._order_by)

        if self._limit is not None:
            sql += f" LIMIT {int(self._limit)}"  # int() prevents injection
        if self._offset is not None:
            sql += f" OFFSET {int(self._offset)}"

        return sql, params


# --- Demo ---
if __name__ == "__main__":
    # SELECT with conditions
    sql, params = (
        QueryBuilder.table("users")
        .select("id", "name", "email")
        .eq("status", "active")
        .where("age", Op.GTE, 18)
        .where("role", Op.IN, ["admin", "mod"])
        .order("name")
        .limit(20)
        .build()
    )
    print(f"SQL: {sql}")
    print(f"Params: {params}")
    # SQL: SELECT "id", "name", "email" FROM "users" WHERE "status" = $1 AND "age" >= $2 AND "role" IN ($3, $4) ORDER BY "name" ASC LIMIT 20
    # Params: ['active', 18, 'admin', 'mod']

    # INSERT
    sql, params = (
        QueryBuilder.table("users")
        .insert(name="Alice", email="alice@example.com", age=30)
        .build()
    )
    print(f"\\nSQL: {sql}")
    print(f"Params: {params}")

    # Even malicious input is safe:
    sql, params = QueryBuilder.table("users").eq("name", "'; DROP TABLE users; --").build()
    print(f"\\nInjection attempt:")
    print(f"SQL: {sql}")
    print(f"Params: {params}")  # Value is a parameter, never in SQL string
    print("✓ Injection impossible — value is parameterized")
```

### Why This Design Prevents SQL Injection
1. **Column names** are always quoted with double quotes
2. **All values** go through parameterized placeholders ($1, $2...)
3. **No string interpolation** of user data into SQL
4. **`int()` cast** on LIMIT/OFFSET prevents numeric injection"""
),

(
"Implement an LRU cache with O(1) get/put and TTL-based expiration in Python. Don't use functools.",
"""## LRU Cache with TTL — O(1) Operations

```python
\"\"\"LRU Cache with Time-To-Live expiration. O(1) get and put.\"\"\"
import time
import threading
from typing import TypeVar, Generic, Optional, Hashable

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class _Node(Generic[K, V]):
    \"\"\"Doubly-linked list node for O(1) removal and insertion.\"\"\"
    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: K, value: V, ttl: float):
        self.key = key
        self.value = value
        self.expires_at = time.monotonic() + ttl if ttl > 0 else float("inf")
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None

    @property
    def is_expired(self) -> bool:
        return time.monotonic() > self.expires_at


class LRUCache(Generic[K, V]):
    \"\"\"Thread-safe LRU cache with per-entry TTL.
    
    Time complexity: O(1) for get, put, and eviction.
    Space complexity: O(capacity).
    \"\"\"

    def __init__(self, capacity: int, default_ttl: float = 0):
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self._capacity = capacity
        self._default_ttl = default_ttl
        self._map: dict[K, _Node[K, V]] = {}
        self._lock = threading.Lock()

        # Sentinel nodes — eliminates edge cases in list operations
        self._head = _Node(None, None, 0)  # type: ignore
        self._tail = _Node(None, None, 0)  # type: ignore
        self._head.next = self._tail
        self._tail.prev = self._head

    def _remove(self, node: _Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node) -> None:
        node.next = self._head.next
        node.prev = self._head
        self._head.next.prev = node
        self._head.next = node

    def _move_to_front(self, node: _Node) -> None:
        self._remove(node)
        self._push_front(node)

    def _evict_lru(self) -> None:
        lru = self._tail.prev
        if lru is not self._head:
            self._remove(lru)
            del self._map[lru.key]

    def get(self, key: K) -> Optional[V]:
        with self._lock:
            node = self._map.get(key)
            if node is None:
                return None
            if node.is_expired:
                self._remove(node)
                del self._map[key]
                return None
            self._move_to_front(node)
            return node.value

    def put(self, key: K, value: V, ttl: Optional[float] = None) -> None:
        ttl = ttl if ttl is not None else self._default_ttl
        with self._lock:
            if key in self._map:
                old = self._map[key]
                self._remove(old)
                del self._map[key]

            if len(self._map) >= self._capacity:
                self._evict_lru()

            node = _Node(key, value, ttl)
            self._map[key] = node
            self._push_front(node)

    def delete(self, key: K) -> bool:
        with self._lock:
            node = self._map.pop(key, None)
            if node:
                self._remove(node)
                return True
            return False

    @property
    def size(self) -> int:
        return len(self._map)

    def clear(self) -> None:
        with self._lock:
            self._map.clear()
            self._head.next = self._tail
            self._tail.prev = self._head


# --- Tests ---
if __name__ == "__main__":
    cache: LRUCache[str, int] = LRUCache(capacity=3, default_ttl=1.0)

    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert cache.get("a") == 1

    cache.put("d", 4)  # Evicts LRU ("b" since "a" was accessed)
    assert cache.get("b") is None, "b should be evicted"
    assert cache.get("d") == 4

    # TTL test
    cache.put("temp", 99, ttl=0.1)
    assert cache.get("temp") == 99
    time.sleep(0.15)
    assert cache.get("temp") is None, "temp should be expired"

    print("✓ All LRU cache tests passed")
```

### Data Structure: Why Doubly-Linked List + HashMap?
- **HashMap**: O(1) key lookup
- **Doubly-linked list**: O(1) insertion, removal, and reordering
- **Sentinel nodes**: Eliminate null checks for head/tail edge cases
- **Together**: Every operation is O(1) — no scanning needed"""
),

(
"Implement a simple event-driven architecture with an event bus, typed events, and async handlers in Python.",
"""## Event-Driven Architecture with Typed Events

```python
\"\"\"Typed event bus with async handler support.\"\"\"
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Awaitable, TypeVar, Type, get_type_hints
from collections import defaultdict

logger = logging.getLogger(__name__)

# --- Event Base ---

@dataclass(frozen=True)
class Event:
    \"\"\"Base event class. All events are immutable.\"\"\"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass(frozen=True)
class UserCreated(Event):
    user_id: str = ""
    email: str = ""

@dataclass(frozen=True)
class OrderPlaced(Event):
    order_id: str = ""
    user_id: str = ""
    amount: float = 0.0

@dataclass(frozen=True)
class PaymentProcessed(Event):
    order_id: str = ""
    success: bool = False

E = TypeVar("E", bound=Event)
Handler = Callable[[Any], Awaitable[None]]


# --- Event Bus ---

class EventBus:
    \"\"\"Async event bus with typed subscriptions and middleware support.\"\"\"

    def __init__(self):
        self._handlers: dict[Type[Event], list[Handler]] = defaultdict(list)
        self._middleware: list[Callable] = []
        self._dead_letter: list[tuple[Event, Exception]] = []

    def subscribe(self, event_type: Type[E]):
        \"\"\"Decorator to register an async handler for an event type.\"\"\"
        def decorator(func: Callable[[E], Awaitable[None]]) -> Callable:
            self._handlers[event_type].append(func)
            logger.info("Subscribed %s to %s", func.__name__, event_type.__name__)
            return func
        return decorator

    async def publish(self, event: Event) -> None:
        \"\"\"Publish an event to all registered handlers.\"\"\"
        event_type = type(event)
        handlers = self._handlers.get(event_type, [])

        if not handlers:
            logger.warning("No handlers for %s", event_type.__name__)
            return

        tasks = []
        for handler in handlers:
            tasks.append(self._safe_call(handler, event))
        
        await asyncio.gather(*tasks)

    async def _safe_call(self, handler: Handler, event: Event) -> None:
        try:
            await handler(event)
        except Exception as e:
            logger.error("Handler %s failed: %s", handler.__name__, e)
            self._dead_letter.append((event, e))

    @property
    def dead_letters(self) -> list[tuple[Event, Exception]]:
        return list(self._dead_letter)


# --- Example Usage ---

bus = EventBus()

@bus.subscribe(UserCreated)
async def send_welcome_email(event: UserCreated):
    print(f"  📧 Sending welcome email to {event.email}")
    await asyncio.sleep(0.01)  # Simulate async I/O

@bus.subscribe(UserCreated)
async def init_user_profile(event: UserCreated):
    print(f"  👤 Initializing profile for user {event.user_id}")

@bus.subscribe(OrderPlaced)
async def process_payment(event: OrderPlaced):
    print(f"  💳 Processing ${event.amount:.2f} for order {event.order_id}")
    # After payment, publish another event
    await bus.publish(PaymentProcessed(order_id=event.order_id, success=True))

@bus.subscribe(PaymentProcessed)
async def notify_fulfillment(event: PaymentProcessed):
    status = "✅ success" if event.success else "❌ failed"
    print(f"  📦 Fulfillment notified: order {event.order_id} — {status}")


async def main():
    print("=== Publishing UserCreated ===")
    await bus.publish(UserCreated(user_id="u123", email="alice@example.com"))

    print("\\n=== Publishing OrderPlaced (triggers chain) ===")
    await bus.publish(OrderPlaced(order_id="ord-456", user_id="u123", amount=99.99))

    print(f"\\nDead letters: {len(bus.dead_letters)}")
    print("✓ Event-driven architecture working")


if __name__ == "__main__":
    asyncio.run(main())
```

### Architecture Decisions
1. **Immutable events** (`frozen=True`) — prevents handlers from mutating shared state
2. **Async handlers** — non-blocking I/O, handlers run concurrently via `gather`
3. **Dead letter queue** — failed events captured for retry/debugging
4. **Decorator subscription** — clean, declarative handler registration
5. **Event chaining** — handlers can publish new events (e.g., OrderPlaced → PaymentProcessed)

### Production Enhancements
- Add event persistence (store to DB/Kafka before dispatching)
- Add retry with exponential backoff for failed handlers
- Add event schemas with versioning for backward compatibility
- Add correlation IDs for distributed tracing"""
),

]
