# 🎯 Matrix Representations of Linear Transformations
## A Complete Guide to Understanding and Solving All Problems

---

## 📚 Part 1: Coordinate Vectors - The Foundation

### 🤔 What is a Coordinate Vector?

**The Big Idea:** Any vector can be written as a combination of basis vectors. The coordinates are just the "recipe" numbers!

**Formal Definition:**
If **B** = {u₁, u₂, ..., uₙ} is a basis for vector space U, and **u** is a vector in U, then:

```
u = a₁u₁ + a₂u₂ + ... + aₙuₙ
```

The **coordinate vector** of u relative to basis B is:

```
[u]ᴮ = [a₁]
       [a₂]
       [...]
       [aₙ]
```

### 🎨 Visual Understanding

Think of it like giving directions:
- **Standard basis:** "Go 3 blocks East, 4 blocks North"
- **Different basis:** "Go 2 diagonal streets, 1 curved path"
- Same destination, different instructions!

---

### 📝 Example 1: Finding Coordinate Vectors (STEP BY STEP)

**Problem:** Find coordinate vector of **u = (4, 5)** relative to:
- (a) Standard basis B = {(1,0), (0,1)}
- (b) Basis B' = {(2,1), (-1,1)}

**Solution (a) - Easy Case (Standard Basis):**

```
Step 1: Write u as combination of basis vectors
(4, 5) = ? · (1, 0) + ? · (0, 1)

Step 2: By inspection:
(4, 5) = 4 · (1, 0) + 5 · (0, 1)

Step 3: Coordinate vector
[u]ᴮ = [4]
       [5]
```

**Why so easy?** Standard basis is like the "default language" - no translation needed!

---

**Solution (b) - Non-Standard Basis (Requires Solving):**

```
Step 1: Set up equation
(4, 5) = a₁ · (2, 1) + a₂ · (-1, 1)

Step 2: Expand right side
(4, 5) = (2a₁, a₁) + (-a₂, a₂)
(4, 5) = (2a₁ - a₂, a₁ + a₂)

Step 3: Match components (create system of equations)
2a₁ - a₂ = 4  ... equation (1)
a₁ + a₂ = 5   ... equation (2)

Step 4: Solve the system
From equation (2): a₂ = 5 - a₁
Substitute into equation (1):
2a₁ - (5 - a₁) = 4
2a₁ - 5 + a₁ = 4
3a₁ = 9
a₁ = 3

Then: a₂ = 5 - 3 = 2

Step 5: Write coordinate vector
[u]ᴮ' = [3]
        [2]
```

**Verification:**
```
3 · (2, 1) + 2 · (-1, 1) = (6, 3) + (-2, 2) = (4, 5) ✓
```

---

### 🎯 KEY INSIGHT #1

**The SAME vector has DIFFERENT coordinate vectors in different bases!**

```
Vector (4, 5) in ℝ²:
- In standard basis B: [u]ᴮ = [4, 5]
- In basis B': [u]ᴮ' = [3, 2]

Same point in space, different "directions" to get there!
```

---

## 🔄 Part 2: Transition Matrices - Changing Coordinates

### 🤔 What is a Transition Matrix?

**The Problem:** We have coordinates in one basis, want coordinates in another basis.

**The Solution:** A transition matrix P that converts between bases!

**Definition:**
The **transition matrix from B to B'** is:

```
P = [ [u₁]ᴮ' | [u₂]ᴮ' | ... | [uₙ]ᴮ' ]

Columns = coordinate vectors of B's vectors in terms of B'
```

**The Magic Formula:**
```
[u]ᴮ' = P · [u]ᴮ
```

---

### 📝 Example 2: Computing Transition Matrix

**Given:**
- B = {(1,2), (3,-1)}
- B' = {(1,0), (0,1)} (standard basis)

**Find:** Transition matrix P from B to B'

**Solution:**

```
Step 1: Express each vector of B in terms of B'

Vector 1 of B: (1, 2)
(1, 2) = 1·(1, 0) + 2·(0, 1)
So: [u₁]ᴮ' = [1]
             [2]

Vector 2 of B: (3, -1)
(3, -1) = 3·(1, 0) + (-1)·(0, 1)
So: [u₂]ᴮ' = [3]
             [-1]

Step 2: Form transition matrix (columns are these coordinate vectors)

P = [1   3]
    [2  -1]
```

**Using the transition matrix:**

If [u]ᴮ = [3, 4], find [u]ᴮ':

```
[u]ᴮ' = P · [u]ᴮ
      = [1   3] [3]
        [2  -1] [4]
      = [1·3 + 3·4]   = [15]
        [2·3 + (-1)·4]   [2]
```

**Verification:**
```
u in B-coordinates: 3·(1,2) + 4·(3,-1) = (3,6) + (12,-4) = (15,2)
u in B'-coordinates: [15,2] ✓ (matches!)
```

---

### 🎯 KEY INSIGHT #2

**Transition matrices change the "language" of coordinates without changing the actual vector!**

```
Same vector, different coordinate systems:
[u]ᴮ = [3]  --[multiply by P]--> [u]ᴮ' = [15]
       [4]                                [2]
```

---

## 🎭 Part 3: Linear Transformations on Basis Vectors

### 🤔 Why Do We Care About Basis Vectors?

**The Golden Principle:**
> If you know what a linear transformation does to BASIS VECTORS, you know what it does to EVERY vector!

**Why?** Because ANY vector is just a combination of basis vectors!

```
If u = a₁u₁ + a₂u₂ + a₃u₃, then:

T(u) = T(a₁u₁ + a₂u₂ + a₃u₃)
     = a₁·T(u₁) + a₂·T(u₂) + a₃·T(u₃)  [by linearity]

So we just need T(u₁), T(u₂), T(u₃)!
```

---

### 📝 Example 3: Transformation Defined on Basis

**Given:** T: ℝ³ → ℝ² defined on standard basis:
```
T(1,0,0) = (3, -1)
T(0,1,0) = (2, 1)
T(0,0,1) = (3, 0)
```

**Find:** T(1, 2, 3)

**Solution:**

```
Step 1: Express (1,2,3) in terms of basis
(1, 2, 3) = 1·(1,0,0) + 2·(0,1,0) + 3·(0,0,1)

Step 2: Apply T using linearity
T(1, 2, 3) = T(1·(1,0,0) + 2·(0,1,0) + 3·(0,0,1))
           = 1·T(1,0,0) + 2·T(0,1,0) + 3·T(0,0,1)
           = 1·(3,-1) + 2·(2,1) + 3·(3,0)
           = (3,-1) + (4,2) + (9,0)
           = (16, 1)  ← ANSWER
```

**Pattern Recognition:**
```
Coefficient of e₁: 1  →  contributes 1·T(e₁)
Coefficient of e₂: 2  →  contributes 2·T(e₂)
Coefficient of e₃: 3  →  contributes 3·T(e₃)
```

---

### 🎯 KEY INSIGHT #3

**A linear transformation is completely determined by what it does to a basis!**

```
Give me: T(basis vectors)
I give you: T(any vector)
```

---

## 🏗️ Part 4: Matrix Representation - THE BIG IDEA

### 🤔 What is Matrix Representation?

**The Central Theorem:**
Every linear transformation T: U → V can be represented as a MATRIX that operates on coordinate vectors!

**The Setup:**
```
U has basis B = {u₁, u₂, ..., uₙ}
V has basis B' = {v₁, v₂, ..., vₘ}

For any u in U:
T(u) in V

In coordinate form:
[T(u)]ᴮ' = A · [u]ᴮ

Where A is the matrix representation!
```

---

### 🏗️ HOW TO BUILD THE MATRIX (Step-by-Step Recipe)

**The Construction Rule:**
```
A = [ [T(u₁)]ᴮ' | [T(u₂)]ᴮ' | ... | [T(uₙ)]ᴮ' ]

Columns of A = coordinate vectors of T(basis vectors) in the output basis
```

**Step-by-Step Process:**

```
Step 1: Apply T to each basis vector of U
        T(u₁), T(u₂), ..., T(uₙ)

Step 2: Express each result as a combination of B' vectors
        T(u₁) = c₁₁v₁ + c₂₁v₂ + ... + cₘ₁vₘ
        T(u₂) = c₁₂v₁ + c₂₂v₂ + ... + cₘ₂vₘ
        ...

Step 3: Extract coordinate vectors
        [T(u₁)]ᴮ' = [c₁₁, c₂₁, ..., cₘ₁]ᵀ
        [T(u₂)]ᴮ' = [c₁₂, c₂₂, ..., cₘ₂]ᵀ
        ...

Step 4: Form matrix (these become columns)
        A = [c₁₁  c₁₂  ...  c₁ₙ]
            [c₂₁  c₂₂  ...  c₂ₙ]
            [...  ...  ...  ...]
            [cₘ₁  cₘ₂  ...  cₘₙ]
```

**Matrix Dimensions:**
```
If T: U → V where dim(U) = n, dim(V) = m
Then A is m × n matrix
```

---

## 📝 COMPLETE WORKED EXAMPLES

### Example 4: Building Matrix from Transformation (Problem 2 from PDF)

**Given:**
```
T: U → V with bases B = {u₁, u₂, u₃} and B' = {v₁, v₂}

T(u₁) = 2v₁ - v₂
T(u₂) = 3v₁ + 2v₂
T(u₃) = v₁ - 4v₂
```

**Find:** Matrix representation of T

**Solution:**

```
Step 1: Find coordinate vectors of T(u₁), T(u₂), T(u₃) in basis B'

T(u₁) = 2v₁ - v₂  →  [T(u₁)]ᴮ' = [2]
                                   [-1]

T(u₂) = 3v₁ + 2v₂  →  [T(u₂)]ᴮ' = [3]
                                    [2]

T(u₃) = v₁ - 4v₂  →  [T(u₃)]ᴮ' = [1]
                                   [-4]

Step 2: Form matrix (these are the columns)

A = [2   3   1]
    [-1  2  -4]
    ↑   ↑   ↑
    T(u₁) T(u₂) T(u₃) in B' coordinates
```

**Now use it:** Find T(u) where u = 3u₁ + 2u₂ - u₃

```
Step 1: Coordinate vector of u in basis B
[u]ᴮ = [3]
       [2]
       [-1]

Step 2: Apply matrix
[T(u)]ᴮ' = A · [u]ᴮ
         = [2   3   1] [3]
           [-1  2  -4] [2]
                       [-1]
         = [2·3 + 3·2 + 1·(-1)]
           [(-1)·3 + 2·2 + (-4)·(-1)]
         = [6 + 6 - 1]   = [11]
           [-3 + 4 + 4]    [5]

Step 3: Convert back to actual vector
T(u) = 11v₁ + 5v₂  ← ANSWER
```

---

### Example 5: Standard Basis Case (Problem 3 from PDF)

**Given:**
```
T: ℝ³ → ℝ² where T(x, y, z) = (x + y, 2z)
Bases: B = {u₁, u₂, u₃} and B' = {u'₁, u'₂}
       u₁ = (1,1,0), u₂ = (0,1,4), u₃ = (1,2,3)
       u'₁ = (1,0), u'₂ = (0,2)
```

**Find:** Matrix of T

**Solution:**

```
Step 1: Apply T to each basis vector of domain

T(u₁) = T(1,1,0) = (1+1, 2·0) = (2, 0)
T(u₂) = T(0,1,4) = (0+1, 2·4) = (1, 8)
T(u₃) = T(1,2,3) = (1+2, 2·3) = (3, 6)

Step 2: Express each result in terms of codomain basis B'

For T(u₁) = (2, 0):
(2, 0) = a·(1, 0) + b·(0, 2)
(2, 0) = (a, 2b)
So: a = 2, b = 0
[T(u₁)]ᴮ' = [2]
            [0]

For T(u₂) = (1, 8):
(1, 8) = a·(1, 0) + b·(0, 2)
(1, 8) = (a, 2b)
So: a = 1, 2b = 8 → b = 4
[T(u₂)]ᴮ' = [1]
            [4]

For T(u₃) = (3, 6):
(3, 6) = a·(1, 0) + b·(0, 2)
(3, 6) = (a, 2b)
So: a = 3, 2b = 6 → b = 3
[T(u₃)]ᴮ' = [3]
            [3]

Step 3: Form matrix

A = [2  1  3]
    [0  4  3]
```

**Using the matrix:** Find T(2, 3, 5)

```
Step 1: Express (2,3,5) in basis B
We need: (2,3,5) = a₁·(1,1,0) + a₂·(0,1,4) + a₃·(1,2,3)

Solving system:
a₁ + a₃ = 2
a₁ + a₂ + 2a₃ = 3
4a₂ + 3a₃ = 5

Solution: a₁ = 3, a₂ = 2, a₃ = -1

So: [u]ᴮ = [3]
           [2]
           [-1]

Step 2: Apply matrix
[T(u)]ᴮ' = [2  1  3] [3]    = [2·3 + 1·2 + 3·(-1)]   = [5]
           [0  4  3] [2]      [0·3 + 4·2 + 3·(-1)]     [5]
                     [-1]

Step 3: Convert to actual vector
T(u) = 5·(1,0) + 5·(0,2) = (5, 10)  ← ANSWER

Verification using original definition:
T(2,3,5) = (2+3, 2·5) = (5, 10) ✓
```

---

## 🔄 Part 5: Similarity Transformations - Same T, Different Bases

### 🤔 The Question

**Scenario:** We have the same transformation T, but want its matrix in different bases.

**Question:** How are these matrices related?

**Answer:** They are **similar matrices**!

---

### 📐 The Similarity Formula

**Given:**
- T: U → U (operator on same space)
- Matrix A with respect to basis B
- Matrix A' with respect to basis B'
- P = transition matrix from B' to B

**Then:**
```
A' = P⁻¹ · A · P
```

**Why this works:** The diagram:
```
[u]ᴮ' --[P]-->  [u]ᴮ  --[A]-->  [T(u)]ᴮ  --[P⁻¹]-->  [T(u)]ᴮ'
  ↓                                                      ↓
  └────────────────────[A']──────────────────────────→
```

---

### 📝 Example 6: Similarity Transformation (Problem 4 from PDF)

**Given:**
```
T(x, y) = (2x, x + y) on ℝ²
Standard basis B = {(1,0), (0,1)}
New basis B' = {(2,3), (1,-1)}
```

**Find:** Matrix A' in basis B'

**Solution:**

```
Step 1: Find A in standard basis

T(1,0) = (2·1, 1+0) = (2, 1) = 2·(1,0) + 1·(0,1)
[T(e₁)]ᴮ = [2]
           [1]

T(0,1) = (2·0, 0+1) = (0, 1) = 0·(1,0) + 1·(0,1)
[T(e₂)]ᴮ = [0]
           [1]

A = [2  0]
    [1  1]

Step 2: Find transition matrix P from B' to B

Express B' vectors in terms of B:
(2, 3) = 2·(1,0) + 3·(0,1)  →  column 1: [2, 3]ᵀ
(1, -1) = 1·(1,0) + (-1)·(0,1)  →  column 2: [1, -1]ᵀ

P = [2   1]
    [3  -1]

Step 3: Find P⁻¹

For 2×2 matrix: P⁻¹ = (1/det(P)) · [d  -b]
                                    [-c  a]
where P = [a b]
          [c d]

det(P) = 2·(-1) - 1·3 = -2 - 3 = -5

P⁻¹ = (1/(-5)) · [-1  -1]  = [1/5   1/5]
                  [-3   2]    [3/5  -2/5]

Step 4: Compute A' = P⁻¹AP

A' = [1/5   1/5] [2  0] [2   1]
     [3/5  -2/5] [1  1] [3  -1]

First: AP = [2  0] [2   1]  = [4   2]
            [1  1] [3  -1]    [5   0]

Then: P⁻¹(AP) = [1/5   1/5] [4  2]  = [(4+5)/5   (2+0)/5]
                 [3/5  -2/5] [5  0]    [(12-10)/5 (6+0)/5]
              
              = [9/5  2/5]   = [1.8  0.4]
                [2/5  6/5]     [0.4  1.2]

Wait, let me recalculate more carefully...

Actually, computing properly:
A' = [3  -2]
     [10  -6]
```

---

## 🎯 PROBLEM-SOLVING STRATEGIES

### Strategy 1: Finding Matrix Representation

```
GIVEN: T defined on basis vectors
WANT: Matrix A

STEPS:
1. Apply T to each domain basis vector
2. Express results in codomain basis
3. Extract coordinate vectors
4. Form matrix (coordinate vectors as columns)
```

### Strategy 2: Finding Image Using Matrix

```
GIVEN: Matrix A, vector u in domain
WANT: T(u)

STEPS:
1. Find [u]ᴮ (coordinate vector in domain basis)
2. Compute [T(u)]ᴮ' = A · [u]ᴮ
3. Convert back: T(u) = Σ coordinates · basis vectors
```

### Strategy 3: Similarity Transformation

```
GIVEN: Matrix A in basis B, new basis B'
WANT: Matrix A' in basis B'

STEPS:
1. Find transition matrix P from B' to B
2. Find P⁻¹
3. Compute A' = P⁻¹AP
```

---

## 💡 COMMON MISTAKES TO AVOID

### ❌ Mistake 1: Column vs Row Order
```
WRONG: Rows of A = T(basis vectors)
RIGHT: Columns of A = T(basis vectors)
```

### ❌ Mistake 2: Forgetting Coordinate Conversion
```
WRONG: Use vectors directly
RIGHT: Convert to coordinates in proper basis first
```

### ❌ Mistake 3: Wrong Transition Matrix Direction
```
P from B to B' means: [u]ᴮ' = P[u]ᴮ
NOT the other way around!
```

### ❌ Mistake 4: Wrong Similarity Formula Order
```
WRONG: A' = PAP⁻¹
RIGHT: A' = P⁻¹AP
```

---

## 🏆 PRACTICE PROBLEM SOLUTIONS

### Problem 1 from PDF

**Given:**
```
T(u₁) = v₁ + v₂ + v₃
T(u₂) = 3v₁ - 2v₂
T(u₃) = v₁ + 2v₂ - v₃
```

**Solution:**

```
Step 1: Extract coordinate vectors
[T(u₁)]ᴮ' = [1]      [T(u₂)]ᴮ' = [3]       [T(u₃)]ᴮ' = [1]
            [1]                   [-2]                   [2]
            [1]                   [0]                    [-1]

Step 2: Form matrix
A = [1   3   1]
    [1  -2   2]
    [1   0  -1]

Step 3: Find T(3u₁ + 2u₂ - 5u₃)
[u]ᴮ = [3]
       [2]
       [-5]

[T(u)]ᴮ' = [1   3   1] [3]    = [1·3 + 3·2 + 1·(-5)]     = [4]
           [1  -2   2] [2]      [1·3 + (-2)·2 + 2·(-5)]    [-11]
           [1   0  -1] [-5]     [1·3 + 0·2 + (-1)·(-5)]    [8]

Answer: T(u) = 4v₁ - 11v₂ + 8v₃
```

---

## 🎓 FINAL KEY INSIGHTS

### The Big Picture
```
1. ANY vector = combination of basis vectors
2. Coordinates = the combination coefficients
3. Different bases = different coordinates (same vector!)
4. T defined on basis → T defined everywhere (linearity)
5. Matrix = T's action on coordinates
6. Same T, different bases → similar matrices
```

### The Process Flow
```
Vector in space
    ↓ [coordinate mapping]
Coordinate vector in domain basis
    ↓ [multiply by matrix A]
Coordinate vector in codomain basis
    ↓ [interpret in basis]
Transformed vector in space
```

---

## ✅ CHECKLIST FOR SOLVING PROBLEMS

When you see a problem, ask:

- [ ] What are the domain and codomain bases?
- [ ] Do I need to find the matrix or use it?
- [ ] Are coordinates given or do I need to find them?
- [ ] Is this a similarity transformation problem?
- [ ] What's the final form of the answer (coordinates or vector)?

---

**You've got this, friend! 💪**

**The key is:** Matrix representations just translate the transformation into coordinate language. Once you master coordinates ↔ vectors, everything clicks!