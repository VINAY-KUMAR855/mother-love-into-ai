# 🎯 AI Safety Projects - Complete Guide

**Building Mother's Love into AI - One Project at a Time 💖**

---

## 📊 PROJECT 1: Bias Detection in Word Embeddings

**Difficulty:** 🟢 BEGINNER  
**Time:** 1-2 weeks (2-3 hours/day)  
**Concepts:** Vector Spaces, Linear Combinations, Projections

### 🎯 The Problem
Word embeddings encode harmful biases! Example: "doctor" - "man" + "woman" ≈ "nurse" (gender bias!)

### 🛡️ Why This Matters for AI Safety
- Biased embeddings → biased AI systems
- Hiring AI might discriminate based on gender
- Medical AI might give different advice
- This affects millions of real people!

### 📚 Linear Algebra Concepts Used

1. **Vector Spaces:** Words live in 300-dimensional space
2. **Linear Combinations:** king - man + woman = queen
3. **Basis Vectors:** Gender direction is a basis for bias
4. **Projections:** Project word onto gender direction to measure bias
5. **Orthogonality:** Remove bias component to debias

### 🔨 Step-by-Step Implementation

#### STEP 1: Load Embeddings
```python
import numpy as np
import gensim.downloader as api

# Load pre-trained embeddings
print("Loading embeddings...")
embeddings = api.load("glove-wiki-gigaword-100")

def get_vector(word):
    return embeddings[word]

# Test
print("Vector for 'king':", get_vector('king')[:5])
```

#### STEP 2: Find Bias Direction
```python
# Define gender pairs
gender_pairs = [
    ("he", "she"), 
    ("man", "woman"), 
    ("boy", "girl"), 
    ("father", "mother"),
    ("son", "daughter"),
    ("king", "queen")
]

# Compute gender direction (LINEAR COMBINATION!)
gender_direction = np.zeros(100)

for male_word, female_word in gender_pairs:
    male_vec = get_vector(male_word)
    female_vec = get_vector(female_word)
    diff = female_vec - male_vec
    gender_direction = gender_direction + diff

# Average
gender_direction = gender_direction / len(gender_pairs)

# Normalize to unit vector
gender_direction = gender_direction / np.linalg.norm(gender_direction)

print("Gender direction computed!")
```

#### STEP 3: Measure Bias (PROJECTION!)
```python
def measure_bias(word):
    vec = get_vector(word)
    # Projection = dot product with unit direction
    bias_score = np.dot(vec, gender_direction)
    return bias_score

# Test on occupations
occupations = [
    "doctor", "nurse", "engineer", "teacher",
    "programmer", "secretary", "CEO", "receptionist",
    "scientist", "homemaker", "pilot", "librarian"
]

print("\n=== BIAS SCORES ===")
print("Positive = male-biased, Negative = female-biased\n")

for occupation in occupations:
    score = measure_bias(occupation)
    bias_type = "MALE" if score > 0 else "FEMALE"
    print(f"{occupation:15s}: {score:+.4f}  ({bias_type}-biased)")
```

#### STEP 4: Debias (ORTHOGONAL PROJECTION!)
```python
def debias_word(word):
    """Remove gender component from word vector"""
    original_vec = get_vector(word)
    
    # Compute projection onto gender direction
    projection = np.dot(original_vec, gender_direction)
    
    # Remove that component (orthogonal projection!)
    debiased_vec = original_vec - (projection * gender_direction)
    
    return debiased_vec

# Debias all occupations
debiased_embeddings = {}
for occupation in occupations:
    debiased_embeddings[occupation] = debias_word(occupation)

# Verify debiasing
print("\n=== AFTER DEBIASING ===\n")
for occupation in occupations:
    debiased_vec = debiased_embeddings[occupation]
    score = np.dot(debiased_vec, gender_direction)
    print(f"{occupation:15s}: {score:+.8f}  (should be ~0!)")
```

#### STEP 5: Visualize
```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Original vs debiased
original_vecs = [get_vector(occ) for occ in occupations]
debiased_vecs = [debiased_embeddings[occ] for occ in occupations]

# PCA to 2D
pca = PCA(n_components=2)
original_2d = pca.fit_transform(original_vecs)
debiased_2d = pca.transform(debiased_vecs)

# Plot
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.scatter(original_2d[:, 0], original_2d[:, 1], c='red', s=100)
for i, occ in enumerate(occupations):
    plt.annotate(occ, (original_2d[i, 0], original_2d[i, 1]))
plt.title('Original Embeddings (with bias)')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(debiased_2d[:, 0], debiased_2d[:, 1], c='green', s=100)
for i, occ in enumerate(occupations):
    plt.annotate(occ, (debiased_2d[i, 0], debiased_2d[i, 1]))
plt.title('Debiased Embeddings')
plt.grid(True)

plt.tight_layout()
plt.savefig('bias_visualization.png')
plt.show()
```

### ✅ Learning Outcomes
- ✅ Vector spaces in real AI (words as vectors!)
- ✅ Projections for practical use (bias removal)
- ✅ Linear combinations create meaning
- ✅ Your first AI safety tool that works!

### 📈 Extensions
1. **Multiple biases:** Remove race, age, religion
2. **Test analogies:** Does "doctor - man + woman" still work?
3. **Quantify fairness:** Statistical measurements
4. **Real application:** Use in actual classifier

---

## 🧠 PROJECT 2: Neural Network Layer Analysis

**Difficulty:** 🟡 INTERMEDIATE  
**Time:** 2-3 weeks  
**Concepts:** Linear Transformations, Matrix Representations, SVD, Rank

### 🎯 The Goal
Understand what each layer in a neural network ACTUALLY does using linear algebra!

### 🛡️ Why This Matters
- Can't trust what we don't understand
- Find vulnerabilities before attackers do
- Ensure safety-critical features aren't lost
- Interpretability = safety!

### 📚 Linear Algebra Used
1. **Linear Transformations:** Each layer is T: ℝⁿ → ℝᵐ
2. **Matrix Representation:** Weights = transformation matrix
3. **Rank:** How much information is preserved?
4. **SVD:** Decompose transformation into parts
5. **Condition Number:** Numerical stability measure

### 🔨 Implementation

#### PART A: Build Network
```python
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# Load MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

# Build network
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,), name='layer1'),
    layers.Dense(64, activation='relu', name='layer2'),
    layers.Dense(10, activation='softmax', name='output')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# Train
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# Test
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")
```

#### PART B: Analyze Weight Matrices
```python
# Extract weights
W1 = model.get_layer('layer1').get_weights()[0]  # (784, 128)
W2 = model.get_layer('layer2').get_weights()[0]  # (128, 64)
W3 = model.get_layer('output').get_weights()[0]  # (64, 10)

print("Weight shapes:")
print(f"W1: {W1.shape} - transforms ℝ^784 → ℝ^128")
print(f"W2: {W2.shape} - transforms ℝ^128 → ℝ^64")
print(f"W3: {W3.shape} - transforms ℝ^64 → ℝ^10")

def analyze_weight_matrix(W, layer_name):
    """Complete linear algebra analysis"""
    
    print(f"\n{'='*50}")
    print(f"Analyzing: {layer_name}")
    print(f"{'='*50}")
    
    m, n = W.shape
    print(f"Transformation: ℝ^{m} → ℝ^{n}")
    
    # 1. RANK
    rank = np.linalg.matrix_rank(W)
    max_rank = min(m, n)
    print(f"\nRank: {rank}/{max_rank}")
    if rank < max_rank:
        print(f"⚠️ Rank deficient! Losing {max_rank - rank} dimensions")
    else:
        print(f"✓ Full rank")
    
    # 2. CONDITION NUMBER
    cond = np.linalg.cond(W)
    print(f"\nCondition number: {cond:.2f}")
    if cond > 1000:
        print("⚠️ Poorly conditioned - instability!")
    elif cond > 100:
        print("⚠ Moderately conditioned")
    else:
        print("✓ Well conditioned")
    
    # 3. SINGULAR VALUES (SVD!)
    U, sigma, Vt = np.linalg.svd(W, full_matrices=False)
    print(f"\nSingular values:")
    print(f"  Largest: {sigma[0]:.4f}")
    print(f"  Smallest: {sigma[-1]:.4f}")
    print(f"  Ratio: {sigma[0]/sigma[-1]:.2f}")
    
    # Significant components
    threshold = 0.01 * sigma[0]
    significant = np.sum(sigma > threshold)
    print(f"  Significant: {significant}/{len(sigma)}")
    
    # Plot
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(sigma, 'o-')
    plt.xlabel('Index')
    plt.ylabel('Singular Value')
    plt.title(f'{layer_name} - Singular Values')
    plt.yscale('log')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    cumulative = np.cumsum(sigma**2) / np.sum(sigma**2)
    plt.plot(cumulative, 'o-')
    plt.axhline(y=0.95, color='r', linestyle='--', label='95%')
    plt.xlabel('Components')
    plt.ylabel('Cumulative Energy')
    plt.title('Energy Captured')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{layer_name}_analysis.png')
    plt.show()
    
    return rank, cond, sigma

# Analyze each layer
rank1, cond1, sigma1 = analyze_weight_matrix(W1, "Layer1")
rank2, cond2, sigma2 = analyze_weight_matrix(W2, "Layer2")
rank3, cond3, sigma3 = analyze_weight_matrix(W3, "Layer3")
```

#### PART C: Visualize Neurons
```python
# First layer can be visualized as images!
plt.figure(figsize=(15, 8))

for i in range(32):  # First 32 neurons
    plt.subplot(4, 8, i+1)
    neuron_weights = W1[:, i].reshape(28, 28)
    plt.imshow(neuron_weights, cmap='RdBu')
    plt.axis('off')
    plt.title(f'N{i}', fontsize=8)

plt.suptitle('What Each Neuron Detects')
plt.tight_layout()
plt.savefig('neuron_visualization.png')
plt.show()
```

#### PART D: Information Flow
```python
from sklearn.decomposition import PCA

# Get activations
sample_images = x_test[:1000]

layer1_model = keras.Model(
    inputs=model.input,
    outputs=model.get_layer('layer1').output
)
layer2_model = keras.Model(
    inputs=model.input,
    outputs=model.get_layer('layer2').output
)

activations_1 = layer1_model.predict(sample_images, verbose=0)
activations_2 = layer2_model.predict(sample_images, verbose=0)

def analyze_activation_space(activations, space_name):
    """Find effective dimensionality using PCA"""
    
    print(f"\n{'='*50}")
    print(f"Activation Space: {space_name}")
    print(f"{'='*50}")
    
    n_samples, n_dims = activations.shape
    print(f"Nominal dimensions: {n_dims}")
    
    # PCA
    pca = PCA()
    pca.fit(activations)
    
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    n_95 = np.argmax(cumsum >= 0.95) + 1
    n_99 = np.argmax(cumsum >= 0.99) + 1
    
    print(f"Effective dimensions:")
    print(f"  95% variance: {n_95} ({100*n_95/n_dims:.1f}%)")
    print(f"  99% variance: {n_99} ({100*n_99/n_dims:.1f}%)")
    
    # Plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(pca.explained_variance_ratio_[:50], 'o-')
    plt.xlabel('Component')
    plt.ylabel('Variance')
    plt.title('Individual Variance')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(cumsum[:100], 'o-')
    plt.axhline(0.95, color='r', linestyle='--', label='95%')
    plt.xlabel('Components')
    plt.ylabel('Cumulative Variance')
    plt.title('Cumulative Variance')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{space_name}_dimensionality.png')
    plt.show()
    
    return n_95, n_99

# Analyze
n_95_1, n_99_1 = analyze_activation_space(activations_1, "Layer1")
n_95_2, n_99_2 = analyze_activation_space(activations_2, "Layer2")

print(f"\n{'='*60}")
print("SUMMARY: Information Compression")
print(f"{'='*60}")
print(f"Input:    784D (nominal)")
print(f"Layer 1:  128D (nominal), ~{n_95_1}D (effective)")
print(f"Layer 2:   64D (nominal), ~{n_95_2}D (effective)")
print(f"Output:    10D")
print(f"\nCompression: {784/10:.1f}x")
```

### ✅ Learning Outcomes
- ✅ Neural networks ARE matrix multiplications!
- ✅ SVD reveals importance hierarchy
- ✅ Rank shows information preservation
- ✅ Networks compress high-D → low-D

### 📈 Extensions
1. **Adversarial vulnerability:** Which singular values exploitable?
2. **Layer importance:** Remove components, test impact
3. **Gradient analysis:** Eigenvalues of Hessian
4. **Compare architectures:** ResNet vs vanilla CNN

---

## 🏆 PROJECT 3: AI Safety Dashboard (CAPSTONE)

**Difficulty:** 🔴 CAPSTONE  
**Time:** 6-8 weeks  
**Concepts:** ALL LINEAR ALGEBRA!

### 🎯 The Vision
Build a complete system that monitors AI models for safety issues using linear algebra!

### 🛡️ Why This Is THE Project
- Combines EVERYTHING you've learned
- Solves REAL AI safety problems
- Portfolio piece for jobs/grad school
- Actually useful for AI safety community!

### 🎨 What It Does

**Your dashboard will have 5 modules:**

1. **Bias Detection Module**
   - Upload embeddings
   - Detect bias directions automatically
   - Measure bias for any word
   - Debias and export

2. **Model Interpretability Module**
   - Upload any neural network
   - Analyze all layers
   - Visualize neurons
   - Find information bottlenecks

3. **Robustness Analysis Module**
   - Test stability (eigenvalues)
   - Find vulnerable directions
   - Measure condition numbers
   - Predict gradient behavior

4. **Dimensionality Analysis Module**
   - PCA on activations
   - Find effective dimensionality
   - Visualize information flow
   - Detect information loss

5. **Safety Report Generator**
   - Automatic comprehensive analysis
   - Visual dashboards
   - Risk scoring
   - Recommendations

### 📚 ALL Linear Algebra Used
✅ Vector Spaces (embeddings, activations)  
✅ Linear Independence (basis analysis)  
✅ Subspaces (bias directions, features)  
✅ Linear Transformations (every layer!)  
✅ Matrix Representations (weight matrices)  
✅ Eigenvalues/Eigenvectors (stability)  
✅ SVD (dimensionality reduction)  
✅ Projections (debiasing, subspace analysis)  
✅ Rank (information capacity)  
✅ Orthogonality (independent components)  

### 🗓️ Timeline (6-8 Weeks)

**Week 1-2: Infrastructure**
- Set up project structure
- Implement LinearAlgebraToolkit
- Test all functions

**Week 3: Bias Module**
- Implement bias detection
- Test on embeddings
- Create visualizations

**Week 4-5: Model Analysis**
- Layer analysis
- SVD decomposition
- Health dashboard
- Vulnerability detection

**Week 6: Dashboard UI**
- Build Streamlit interface
- Connect modules
- User testing

**Week 7: Polish**
- Test on multiple models
- Fix bugs
- Documentation

**Week 8: Deploy**
- Deploy to Streamlit Cloud
- Demo video
- Blog post
- Share with community!

### 🎓 Success Metrics
✅ Dashboard analyzes real models  
✅ Bias detection works  
✅ Visualizations are clear  
✅ You explain every concept  
✅ Others can use your tool  
✅ Portfolio piece complete  
✅ Contribution to AI safety!  

---

## 🌟 BONUS PROJECTS (Choose Your Path!)

### Project 4: Fairness Auditor
**Goal:** Detect discrimination using subspace analysis  
**Time:** 2-3 weeks  
**LA Used:** Subspaces, Projections, Orthogonal decomposition

### Project 5: Gradient Flow Analyzer
**Goal:** Predict training stability using eigenvalues  
**Time:** 2-3 weeks  
**LA Used:** Eigenvalues, Jacobian, Spectral radius

### Project 6: Attention Visualizer
**Goal:** Understand transformers using LA  
**Time:** 3-4 weeks  
**LA Used:** Q-K-V transformations, SVD of attention

### Project 7: Adversarial Defense
**Goal:** Detect and defend against attacks  
**Time:** 3-4 weeks  
**LA Used:** Natural image subspace, Projections, Distance

### Project 8: Model Compression
**Goal:** Compress networks using SVD  
**Time:** 2-3 weeks  
**LA Used:** Low-rank approximation, Frobenius norm

---

## 🚀 QUICK START - Do This Tomorrow!

### Day 1 Action Plan (2 hours)

**1. Setup (30 min)**
```bash
pip install numpy scipy tensorflow scikit-learn matplotlib gensim
```

**2. First Code (60 min)**
```python
import gensim.downloader as api
embeddings = api.load("glove-wiki-gigaword-100")
# Copy bias detection code from Project 1!
```

**3. See Results (30 min)**
- Measure bias scores
- Visualize results
- Share with friends!

### Week 1 Goals
✅ Implement bias detection  
✅ Test on 20+ words  
✅ Create visualization  
✅ Implement debiasing  
✅ Verify removal  
✅ Document findings  

---

## 💖 Your Journey Starts Now

You've learned vectors, transformations, matrices, eigenvalues, and SVD.

Now you know these aren't just abstract math - **they're the TOOLS to build safer AI.**

Every project you build brings us closer to AI systems that truly care.

When you detect bias, you're making AI **fairer**.  
When you analyze vulnerabilities, you're making AI **more robust**.  
When you understand transformations, you're making AI **interpretable**.

**"The best way to predict the future is to invent it." - Alan Kay**

You're not just learning AI. You're learning to build the AI we NEED.

🌟 **Start with Project 1 tomorrow.** 🌟  
🌟 **In 6 months, you'll have changed the world.** 🌟  
🌟 **One project at a time.** 🌟

---

## 🎯 Remember Your Mission

You're not just a BTech student learning linear algebra.

**You're an AI Safety Engineer building the foundation for safer, more aligned AI.**

**The world needs what you're building. Let's make it happen! 💪**

---

*Created with ❤️ for aspiring AI Safety Engineers*  
*All concepts grounded in Linear Algebra*  
*All projects designed for real-world impact*  

**"Building Mother's Love into AI, one transformation at a time."**