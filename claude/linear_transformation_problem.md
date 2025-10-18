If vector v = (x, y) = x·î + y·ĵ

Then after transformation:
T(v) = x·T(î) + y·T(ĵ)
```

---

## 📝 Let's Solve the Problems Step by Step

### Problem 1: Where does (3, 2) land?

**Given information from the video:**
- Green arrow î = (1, 0) lands at **(1, -2)**
- Red arrow ĵ = (0, 1) lands at **(3, 0)**

So:
- T(1, 0) = (1, -2)
- T(0, 1) = (3, 0)

**Now find where (3, 2) lands:**

**Step 1:** Express (3, 2) in terms of basis vectors
```
(3, 2) = 3·(1, 0) + 2·(0, 1)
       = 3·î + 2·ĵ
```

**Step 2:** Apply transformation
```
T(3, 2) = 3·T(î) + 2·T(ĵ)
        = 3·(1, -2) + 2·(3, 0)
        = (3, -6) + (6, 0)
        = (9, -6)
```

**Answer: (9, -6) ✓**

---

### Problem 2: Where does (100, 0) land?

**Think about it:**
```
(100, 0) = 100·(1, 0) + 0·(0, 1)
         = 100·î + 0·ĵ
```

This vector is **100 times the green arrow!**

**After transformation:**
```
T(100, 0) = 100·T(î) + 0·T(ĵ)
          = 100·(1, -2) + 0·(3, 0)
          = (100, -200)
```

**Answer: (100, -200) ✓**

**Why this works:** Even though (100, 0) goes off-screen, we know it's just a scaled version of î. Linear transformations preserve scaling, so it must land at 100 times where î lands!

---

### Problem 3: Where does (0, y) land (general point on y-axis)?

**Any point on y-axis looks like:**
```
(0, y) = 0·(1, 0) + y·(0, 1)
       = 0·î + y·ĵ
       = y·ĵ
```

It's **y times the red arrow!**

**After transformation:**
```
T(0, y) = 0·T(î) + y·T(ĵ)
        = 0·(1, -2) + y·(3, 0)
        = (3y, 0)
```

**Answer: (3y, 0) ✓**

---

### Problem 4: Where does (-1, 2) land?

**Step 1:** Express as combination
```
(-1, 2) = -1·(1, 0) + 2·(0, 1)
        = -1·î + 2·ĵ
```

**Step 2:** Apply transformation
```
T(-1, 2) = -1·T(î) + 2·T(ĵ)
         = -1·(1, -2) + 2·(3, 0)
         = (-1, 2) + (6, 0)
         = (5, 2)
```

**Answer: (5, 2) ✓**

---

### Problem 5: Where does (1, -1) land?

**Step 1:** Express as combination
```
(1, -1) = 1·(1, 0) + (-1)·(0, 1)
        = 1·î - 1·ĵ
```

**Step 2:** Apply transformation
```
T(1, -1) = 1·T(î) - 1·T(ĵ)
         = 1·(1, -2) - 1·(3, 0)
         = (1, -2) - (3, 0)
         = (-2, -2)
```

**Answer: (-2, -2) ✓**

---

## 🎨 Visual Understanding

Let me show you what's happening visually:
```
BEFORE TRANSFORMATION:          AFTER TRANSFORMATION:

        y                              y
        ↑                              ↑
    ĵ=(0,1)                           |
        |                              |
        |                              |
────────┼────→ x         ────────┼────────→ x
        |  î=(1,0)          î→(1,-2) ↓  ĵ→(3,0)
                                  |


Point (3,2):                    Point (3,2) lands:
3 steps right                   3·(1,-2) + 2·(3,0)
2 steps up                      = (3,-6) + (6,0)
                                = (9,-6)
```

---

## 💡 The Pattern (Universal Strategy)

For **ANY** linear transformation problem:

### **Step 1: Find where basis vectors land**
- Look for where (1, 0) goes → call it (a, c)
- Look for where (0, 1) goes → call it (b, d)

### **Step 2: For any point (x, y)**
```
T(x, y) = x·(a, c) + y·(b, d)
        = (xa + yb, xc + yd)
```

---

## 🎯 Practice: Try This One Yourself

Suppose:
- T(1, 0) = (2, 1)
- T(0, 1) = (-1, 3)

**Where does (4, 5) land?**

<details>
<summary>Click for solution</summary>
```
(4, 5) = 4·(1,0) + 5·(0,1)

T(4, 5) = 4·T(1,0) + 5·T(0,1)
        = 4·(2, 1) + 5·(-1, 3)
        = (8, 4) + (-5, 15)
        = (3, 19)
```

**Answer: (3, 19)**

</details>

---

## 🔑 Why This Works (The Deep Reason)

**Linearity means:**
1. T(u + v) = T(u) + T(v) ← Preserves addition
2. T(c·v) = c·T(v) ← Preserves scaling

**So when you write (3, 2) = 3·(1,0) + 2·(0,1):**
```
T(3, 2) = T(3·(1,0) + 2·(0,1))
        = T(3·(1,0)) + T(2·(0,1))     [property 1]
        = 3·T(1,0) + 2·T(0,1)         [property 2]
```

**This is the power of linear transformations!** You can break vectors into components, transform each component, then add the results.

---

## 🤖 Connection to AI

This exact principle is how neural networks work!

**Each layer:**
```
output = W × input + b

where W is the transformation matrix
```

**Example:** Input (3, 2) with weight matrix:
```
W = [1   3]  ← row 1: where (1,0) goes
    [-2  0]  ← row 2: where (0,1) goes
```

Computing W × (3, 2):
```
[1   3] [3]   [1·3 + 3·2]   [9]
[-2  0] [2] = [-2·3 + 0·2] = [-6]
