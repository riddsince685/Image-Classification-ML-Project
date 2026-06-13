"""Reasoning seed examples with complete, high-quality responses."""

REASONING_EXAMPLES = [

# ── 1: Classic Logic Puzzle ──────────────────────────────────────────
(
"You have 12 balls, one is a different weight (heavier or lighter). You have a balance scale and exactly 3 weighings. Find the odd ball and determine if it's heavier or lighter. Give the full strategy.",
"""## Complete Strategy for the 12-Ball Problem

### Key Insight
Each weighing has 3 outcomes: left heavy, right heavy, balanced. With 3 weighings we get 3³ = 27 distinct outcome sequences. We need to distinguish 24 possibilities (12 balls × 2 states each), so 27 ≥ 24 — it's theoretically possible.

### Weighing 1: Split into groups of 4
Place balls 1-4 on LEFT, balls 5-8 on RIGHT. Balls 9-12 sit aside.

**Case A: LEFT = RIGHT (balanced)**
The odd ball is in {9, 10, 11, 12}. Balls 1-8 are all normal.

**Weighing 2A:** Place 9, 10, 11 on LEFT vs 1, 2, 3 (known normal) on RIGHT.
- If balanced → ball 12 is odd. **Weighing 3A:** Weigh 12 vs 1. Determines heavier/lighter.
- If LEFT heavy → odd ball is in {9,10,11} and it's HEAVIER. **Weighing 3A:** Weigh 9 vs 10. If balanced → 11 is heavy. Otherwise the heavier side has the odd ball.
- If LEFT light → same logic but it's LIGHTER.

**Case B: LEFT heavy (balls 1-4 heavier than 5-8)**
The odd ball is either a heavy one in {1,2,3,4} or a light one in {5,6,7,8}.

**Weighing 2B:** Move balls around strategically:
Place 1, 2, 5 on LEFT vs 3, 6, 9(normal) on RIGHT. Ball 4, 7, 8 sit aside.

- If LEFT heavy → 1 or 2 is heavy, OR 6 is light. **Weighing 3B:** Weigh 1 vs 2. Balanced → 6 is light. Otherwise the heavier one is the odd ball.
- If RIGHT heavy → 3 is heavy OR 5 is light. **Weighing 3B:** Weigh 3 vs 9(normal). Balanced → 5 is light. 3 heavy → 3 is odd.
- If balanced → odd ball is in {4, 7, 8}. 4 would be heavy; 7 or 8 would be light. **Weighing 3B:** Weigh 7 vs 8. Balanced → 4 is heavy. Otherwise the lighter one is odd.

**Case C: RIGHT heavy** — mirror of Case B.

### Verification
Every path uses exactly 3 weighings and uniquely identifies both the odd ball and whether it's heavier or lighter.

### Self-Critique
This is the information-theoretically optimal solution. No algorithm can do it in fewer than 3 weighings because log₃(24) > 2. The key technique is "recycling" known-normal balls as references in later weighings."""
),

# ── 2: Probability Paradox ──────────────────────────────────────────
(
"Explain the Monty Hall problem. Then extend it: what if there are 100 doors, you pick one, and Monty opens 98 losing doors? What's the probability of winning by switching?",
"""## The Monty Hall Problem — Complete Analysis

### Standard Version (3 doors)
Setup: 1 car behind a random door, 2 goats behind the others. You pick a door. Monty (who knows where the car is) opens a door with a goat. Should you switch?

**Intuitive (but wrong) reasoning:** "Two doors left, 50/50." This ignores the information Monty revealed.

**Correct reasoning via exhaustive enumeration:**

| Car location | You pick | Monty opens | Switch wins? |
|:---:|:---:|:---:|:---:|
| Door 1 | Door 1 | Door 2 or 3 | ✗ (stay wins) |
| Door 2 | Door 1 | Door 3 | ✓ |
| Door 3 | Door 1 | Door 2 | ✓ |

Switching wins **2/3** of the time.

**Bayesian reasoning:**
- P(car at your door) = 1/3
- P(car at other doors) = 2/3
- Monty opening a goat door doesn't change your initial pick probability
- The 2/3 probability collapses onto the single remaining door

### Extended Version: 100 Doors

You pick 1 door. Monty opens 98 doors (all goats). Two doors remain: yours and one other.

**P(win by switching) = 99/100 = 99%**

**Why?** Your initial pick had P = 1/100 of being correct. The other 99 doors collectively had P = 99/100. Monty's reveal concentrates that entire 99/100 probability onto the single remaining door.

### General Formula
For n doors, pick 1, Monty opens n-2:
- P(win by staying) = 1/n
- P(win by switching) = (n-1)/n

### The Deep Insight
Monty's action is **not random** — he has information and is constrained to open losing doors. This asymmetry is what creates the advantage. If Monty opened doors randomly (and might reveal the car), switching wouldn't help.

### Self-Critique
A common objection: "But once we're down to 2 doors, it's 50/50." This commits the base rate fallacy — it ignores the process that got us here. The prior probability of your initial choice being wrong propagates through Monty's constrained action."""
),

# ── 3: Game Theory / Strategy ────────────────────────────────────────
(
"Two players alternately remove 1, 2, or 3 stones from a pile of 30. The player who takes the last stone wins. What is the optimal strategy for the first player?",
"""## Game Theory Analysis: Nim Variant

### Step 1: Identify the Pattern (Work Backwards)

Let's classify positions as W (winning for the player whose turn it is) or L (losing):

| Stones | Status | Reasoning |
|--------|--------|-----------|
| 0 | L | No move available, you lose |
| 1, 2, 3 | W | Take all remaining, you win |
| 4 | L | Any move (take 1/2/3) leaves opponent at 3/2/1 → all W for them |
| 5, 6, 7 | W | Can leave opponent at 4 (L) |
| 8 | L | Any move leaves 5/6/7 → all W for opponent |

**Pattern: A position is LOSING if and only if stones ≡ 0 (mod 4)**

### Step 2: Apply to 30 Stones

30 mod 4 = **2**

Since 30 ≢ 0 (mod 4), position 30 is a **WINNING** position for Player 1.

### Step 3: Optimal Strategy

**First move:** Take **2 stones** (leaving 28, which is 0 mod 4 → losing for P2).

**Subsequent moves:** Whatever Player 2 takes (call it k, where k ∈ {1,2,3}), Player 1 takes **(4 - k)** stones. This maintains the invariant that after P1's turn, the pile is always a multiple of 4.

**Execution trace:**
```
P1 takes 2 → 28 remaining
P2 takes k → P1 takes (4-k) → 24 remaining
...repeat...
→ 4 remaining (P2's turn, LOSING position)
P2 takes k → P1 takes (4-k) → 0 remaining. P1 wins.
```

### Step 4: Proof of Correctness

**Claim:** The first player wins from position n iff n mod 4 ≠ 0.

**Proof by strong induction:**
- Base: positions 0 (L), 1,2,3 (W) satisfy the claim ✓
- Inductive step: Position n where n mod 4 = 0: all moves lead to n-1, n-2, or n-3, none divisible by 4 → all W for opponent → L for current player. Position n where n mod 4 ≠ 0: take (n mod 4) stones to reach a multiple of 4 → L for opponent → W for current player. ✓

### Generalization
For the variant "take 1 to m stones," losing positions are multiples of (m+1). The strategy is to always leave a multiple of (m+1)."""
),

# ── 4: Systems Thinking / Fermi Estimation ───────────────────────────
(
"How many piano tuners are there in Chicago? Walk me through a rigorous Fermi estimation.",
"""## Fermi Estimation: Piano Tuners in Chicago

### Framework
Estimate demand (pianos needing tuning) then compute supply (tuners needed).

### Step 1: How many pianos in Chicago?

- Chicago metro population: ~9.5 million people
- Average household size: ~2.5 people → ~3.8M households
- Fraction of households with a piano: ~5% (reasonable for a major US city with cultural institutions) → ~190,000 household pianos
- Commercial pianos (schools, churches, concert halls, bars, studios): estimate ~10% additional → ~19,000
- **Total pianos: ~209,000** (round to ~200,000)

### Step 2: How often is a piano tuned?

- Recommended: 1-2 times per year
- Reality: many owners skip years. Assume average of **1 tuning per year** across all pianos
- **Total tunings per year: ~200,000**

### Step 3: How many tunings can one tuner do?

- A tuning takes ~1.5-2 hours (including travel). Call it **2 hours total per job**
- Working hours: ~8 hours/day × 5 days/week × 50 weeks/year = **2,000 hours/year**
- Utilization (scheduling gaps, admin, no-shows): ~80% → **1,600 productive hours**
- Tunings per tuner per year: 1,600 / 2 = **800 tunings/year**

### Step 4: Calculate

Piano tuners needed = 200,000 / 800 = **~250 piano tuners**

### Sanity Checks
1. **Per capita:** 250 / 9,500,000 = ~1 per 38,000 people. Seems reasonable.
2. **Income check:** 800 tunings × ~$100-150 each = $80K-120K/year gross revenue. Viable as a profession ✓
3. **Yellow pages:** Historical estimates from similar analyses land in the 200-300 range ✓

### Sensitivity Analysis

| Parameter | Low | Base | High | Impact |
|-----------|-----|------|------|--------|
| Piano ownership rate | 3% | 5% | 8% | ±60% |
| Tunings per year | 0.7 | 1.0 | 1.5 | ±50% |
| Tunings per tuner | 600 | 800 | 1000 | ±25% |

**Range: ~100 to ~600, with best estimate ~250**

### Meta-Observation
This is the classic Fermi problem. The power of the approach is that even with rough estimates, the final answer is typically within a factor of 2-3 of reality because errors in different estimates tend to partially cancel."""
),

# ── 5: Algorithmic Reasoning ─────────────────────────────────────────
(
"Design an algorithm to find the celebrity in a room of n people. A celebrity is known by everyone else but knows nobody. You can only ask 'Does person A know person B?' and should minimize the number of questions. Prove your solution is optimal.",
"""## The Celebrity Problem — Optimal O(n) Solution

### Problem Restatement
Given n people, at most one is a celebrity (known by all, knows nobody). We have an oracle `knows(A, B) → bool`. Find the celebrity or determine none exists.

### Naive Approach: O(n²)
Check all n² pairs. Works but wasteful.

### Key Insight
Each question `knows(A, B)` eliminates exactly one candidate:
- If A knows B → A is NOT the celebrity (celebrities know nobody)
- If A doesn't know B → B is NOT the celebrity (everyone knows the celebrity)

**One question, one elimination.** This is the engine of the optimal algorithm.

### Optimal Algorithm: O(n)

```
Phase 1: CANDIDATE ELIMINATION — (n-1) questions
    candidate = person[0]
    for i in 1 to n-1:
        if knows(candidate, person[i]):
            candidate = person[i]   # candidate eliminated, new candidate
        # else: person[i] eliminated

Phase 2: VERIFICATION — at most 2(n-1) questions
    for each person p ≠ candidate:
        if not knows(p, candidate):  # someone doesn't know them
            return "No celebrity"
        if knows(candidate, p):      # they know someone
            return "No celebrity"
    return candidate
```

### Correctness Proof

**Claim:** If a celebrity exists, they survive Phase 1.

**Proof by contradiction:** Suppose celebrity C is eliminated at some step, meaning `knows(C, X)` returned true for some X. But by definition, C knows nobody — contradiction. Therefore C is never eliminated and becomes the final candidate.

**Phase 2** verifies the candidate satisfies both celebrity properties. If no celebrity exists, Phase 2 will catch it.

### Complexity Analysis
- Phase 1: exactly **n - 1** questions
- Phase 2: at most **2(n - 1)** questions  
- **Total: at most 3(n - 1) = O(n) questions**

### Optimality Proof

**Lower bound: Ω(n)**

Any correct algorithm must ask at least n-1 questions. Proof: Consider a graph where an edge (A,B) means "we asked knows(A,B)." To verify someone IS the celebrity, we need at least one query involving each of the other n-1 people (otherwise, an unqueried person might not know the celebrity). This gives a lower bound of n-1 = Ω(n).

Our algorithm achieves O(n), matching the lower bound. ∎

### Self-Critique
The constant factor of 3 can be tightened. In Phase 2, if `knows(p, candidate)` is false, we can skip checking `knows(candidate, p)`. In practice, the average case is closer to 2n queries."""
),

# ── 6: Logical Deduction ────────────────────────────────────────────
(
"There are 5 houses in a row, each a different color. Each owner has a different nationality, drink, pet, and cigarette brand. Given these 15 clues, solve Einstein's Riddle:\n1. The Brit lives in the red house.\n2. The Swede keeps dogs.\n3. The Dane drinks tea.\n4. The green house is immediately to the left of the white house.\n5. The green house owner drinks coffee.\n6. The person who smokes Pall Mall rears birds.\n7. The owner of the yellow house smokes Dunhill.\n8. The man in the center house drinks milk.\n9. The Norwegian lives in the first house.\n10. The Blend smoker lives next to the cat owner.\n11. The horse keeper lives next to the Dunhill smoker.\n12. The Blue Master smoker drinks beer.\n13. The German smokes Prince.\n14. The Norwegian lives next to the blue house.\n15. The Blend smoker has a neighbor who drinks water.",
"""## Einstein's Riddle — Systematic Solution

### Step 1: Fix Known Positions
From clue 9: **House 1 = Norwegian**
From clue 8: **House 3 drinks milk**
From clue 14: Norwegian (H1) is next to blue → **House 2 = Blue**

### Step 2: Determine House Colors
From clue 4: Green is immediately left of White → possibilities: (1,2), (2,3), (3,4), (4,5).
House 2 is blue, so not (1,2) or (2,3).
From clue 5: Green house drinks coffee. House 3 drinks milk, so green ≠ 3 → not (3,4).
Therefore: **House 4 = Green, House 5 = White**.

House 1 is Norwegian. Not blue(2), green(4), white(5). From clue 1, red = Brit. Norwegian ≠ Brit, so H1 ≠ red.
→ **House 1 = Yellow**, **House 3 = Red**.

### Step 3: Cigarettes
From clue 7: Yellow(H1) smokes **Dunhill**.
From clue 1: Red(H3) = **Brit**.
From clue 5: Green(H4) drinks **coffee**.

### Step 4: Pets & More
From clue 11: Horse keeper next to Dunhill(H1) → **House 2 keeps horse**.
From clue 12: Blue Master → beer. H3=milk, H4=coffee. H1=Norwegian(Dunhill≠BlueMaster). So Blue Master is H2 or H5.
From clue 3: Dane drinks tea. H3=milk, H4=coffee. Dane ∈ {H1,H2,H5}.
Norwegian=H1, so Dane ∈ {H2, H5}.

From clue 12: BlueMaster→beer. If H2: Dane can't be H2 (tea≠beer). Try **H5 = Blue Master + beer**.
Then Dane drinks tea → Dane ∈ {H1,H2}. Norwegian=H1, so **H2 = Dane + tea**.

From clue 13: German smokes Prince. Remaining nationalities: Swede, German for H4,H5.
H5 smokes Blue Master. German smokes Prince ≠ Blue Master → **H4 = German + Prince**.
→ **H5 = Swede**.
From clue 2: Swede keeps dogs → **H5 keeps dogs**.

### Step 5: Remaining Details
H1 drinks: not milk(H3), coffee(H4), tea(H2), beer(H5) → **H1 drinks water**.
From clue 15: Blend smoker next to water drinker(H1) → Blend ∈ H2. → **H2 smokes Blend**.
Remaining cigarette: Pall Mall for H3. From clue 6: Pall Mall → birds → **H3 keeps birds**.
From clue 10: Blend(H2) next to cat owner → cat ∈ H1 or H3. H3=birds → **H1 keeps cats**.
Remaining pet: fish → **H4 keeps fish**.

### Final Solution

| House | 1 | 2 | 3 | 4 | 5 |
|-------|---|---|---|---|---|
| Color | Yellow | Blue | Red | Green | White |
| Nation | Norwegian | Dane | Brit | German | Swede |
| Drink | Water | Tea | Milk | Coffee | Beer |
| Smoke | Dunhill | Blend | Pall Mall | Prince | Blue Master |
| Pet | Cat | Horse | Bird | **Fish** | Dog |

### Answer: The **German** keeps the fish.

### Verification
All 15 clues satisfied ✓. Solution is unique — at each branching point, alternatives lead to contradictions."""
),

]
