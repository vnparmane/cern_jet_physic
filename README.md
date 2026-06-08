# HEPSIM Evaluation Task – GSoC 2026

**ML4SCI – High Energy Physics Simulation**

## Table of Contents

1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [How to Run](#how-to-run)
6. [Task Breakdown and Physics Motivation](#task-breakdown-and-physics-motivation)

   * [A. Data Loading and Exploration](#a-data-loading-and-exploration)
   * [B. Jet Observables in the Lab Frame](#b-jet-observables-in-the-lab-frame)
   * [C. Lorentz Boost to the Jet Rest Frame](#c-lorentz-boost-to-the-jet-rest-frame)
   * [D. Quark vs. Gluon Jet Classification](#d-quark-vs-gluon-jet-classification)
7. [Results](#results)
8. [Key Physics Insights](#key-physics-insights)
9. [Future Improvements](#future-improvements)
10. [Acknowledgments](#acknowledgments)

---

# Introduction

This repository contains my solution for the **ML4SCI HEPSIM Evaluation Task** for **Google Summer of Code (GSoC) 2026**.

The objective is to analyze simulated **quark and gluon jets**, compute physically meaningful observables, transform jets into their **rest frame**, and train a machine-learning model capable of distinguishing between the two classes.

Jet classification is a central problem in modern collider physics. Since quarks and gluons carry different color charges, they produce distinct radiation patterns during parton showering and hadronization. Understanding these differences enables more effective particle identification and improves sensitivity in searches for new physics.

The workflow consists of four major components:

1. Data loading and exploratory analysis
2. Computation of jet observables in the laboratory frame
3. Lorentz boost into the jet center-of-mass frame
4. Quark/gluon jet classification using rest-frame observables

The final Gradient Boosting classifier achieves an **AUC ≈ 0.815**, demonstrating that a small set of carefully designed physics features can provide strong discrimination power.

---

# Dataset

The analysis uses the **Pythia8 Quark and Gluon Jets Dataset**, generated using the Pythia8 event generator for proton-proton collisions at:

[
\sqrt{s} = 14\ \text{TeV}
]

Dataset source:

https://zenodo.org/records/3164691

Jets are clustered using the anti-(k_T) algorithm with:

[
R = 0.4
]

Each file contains:

```python
X.shape = (100000, max_mult, 4)
y.shape = (100000,)
```

where:

| Feature | Description             |
| ------- | ----------------------- |
| pT      | Transverse momentum     |
| y       | Rapidity                |
| φ       | Azimuthal angle         |
| pdgid   | Particle PDG identifier |

Labels:

```text
0 → Gluon Jet
1 → Quark Jet
```

## Variable-Length Jets and Padding

Jets naturally contain different numbers of particles.

To store them in fixed-size arrays, the dataset uses **zero padding**.

A constituent is considered valid if:

```python
pT > 0
```

Padded entries satisfy:

```python
pT = 0
```

and are excluded from all calculations.

When multiple files are loaded, the code determines the global maximum multiplicity and pads all jets to a common size.

---

# Project Structure

```text
.
├── data/
│   ├── QG_jets.npz
│   ├── QG_jets_1.npz
│   └── ...
│
├── HEPSIM_evaluation.ipynb
├── README.md
└── requirements.txt
```

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd HEPSIM-GSoC-2026
```

Install required packages:

```bash
pip install numpy matplotlib scikit-learn
```

or

```bash
pip install -r requirements.txt
```

---

# How to Run

## Step 1 — Download Data

Download the dataset from:

https://zenodo.org/records/3164691

Place the `.npz` files inside:

```text
data/
```

## Step 2 — Launch Notebook

Open:

```text
HEPSIM_evaluation.ipynb
```

and execute all cells sequentially.

The notebook automatically:

* Loads up to five dataset files
* Processes jet constituents
* Computes observables
* Performs Lorentz boosts
* Trains the classifier
* Produces plots and metrics

Typical runtime is only a few minutes on a modern laptop.

---

# Task Breakdown and Physics Motivation

## A. Data Loading and Exploration

### Total Constituent Count

The first task evaluates the total number of constituents in quark and gluon jets.

From Quantum Chromodynamics (QCD):

[
C_A = 3
]

for gluons and

[
C_F = \frac{4}{3}
]

for quarks.

Because gluons carry a larger color factor, they radiate more strongly and therefore produce more particles.

As expected:

```text
Gluon Jets → Higher Multiplicity
Quark Jets → Lower Multiplicity
```

---

### Constituent Multiplicity Distribution

Histograms of constituent multiplicity reveal distinct fragmentation patterns.

Characteristics:

**Quark Jets**

* Lower average multiplicity
* Narrow distribution
* Hard fragmentation

**Gluon Jets**

* Higher average multiplicity
* Broader distribution
* Long high-multiplicity tail

Distributions are normalized using:

```python
density=True
```

to compare shapes directly.

---

### Leading Constituent Analysis

The leading constituent is defined as the particle with maximum:

[
p_T
]

Quark jets frequently contain one dominant particle carrying a large fraction of the jet momentum.

Gluon jets distribute energy among many particles, producing softer leading constituents.

Padded entries are ignored by replacing:

```python
pT = 0
```

with

```python
-\infty
```

before applying `argmax`.

---

## B. Jet Observables in the Lab Frame

Each constituent is treated as a massless four-vector:

[
(E,p_x,p_y,p_z)
===============

(p_T\cosh y,
p_T\cos\phi,
p_T\sin\phi,
p_T\sinh y)
]

The approximation is valid because constituent masses are negligible compared to their energies.

---

### 1. Jet Invariant Mass

Total jet four-momentum:

[
P^\mu = \sum_i p_i^\mu
]

Invariant mass:

[
m_J = \sqrt{P^2}
]

Physical interpretation:

* Quark jets are more collimated
* Gluon jets radiate more widely

Result:

```text
Gluon Jets → Larger Mass
Quark Jets → Smaller Mass
```

---

### 2. Jet Width

Defined as

[
w=
\frac{
\sum_i p_{T,i}\Delta R_i
}{
\sum_i p_{T,i}
}
]

with

[
\Delta R_i
==========

\sqrt{
(\eta_i-\eta_J)^2
+
(\phi_i-\phi_J)^2
}
]

Jet width quantifies angular spread.

Result:

```text
Gluon Jets → Wider
Quark Jets → Narrower
```

---

### 3. pT Dispersion

[
p_T^D
=====

\frac{
\sqrt{\sum_i p_{T,i}^2}
}{
\sum_i p_{T,i}
}
]

Interpretation:

* Large value → one dominant constituent
* Small value → democratic energy sharing

Result:

```text
Quark Jets → Higher pT^D
Gluon Jets → Lower pT^D
```

---

## C. Lorentz Boost to the Jet Rest Frame

### Motivation

Observed jet structure depends on the frame of reference.

A strongly boosted gluon jet can appear artificially narrow.

To isolate intrinsic fragmentation dynamics, all constituents are transformed into the jet center-of-mass frame.

---

### Boost Parameters

Given:

[
P^\mu=(E_J,\vec{p}_J)
]

Boost velocity:

[
\vec{\beta}
===========

\frac{\vec{p}_J}{E_J}
]

and

[
\gamma
======

\frac{E_J}{m_J}
]

---

### Lorentz Transformation

For each constituent:

[
E'
==

\gamma
(E-\vec{\beta}\cdot\vec{p})
]

[
\vec{p}'
========

\vec{p}
+
(\gamma-1)
\frac{
(\vec{p}\cdot\vec{\beta})
}{
\beta^2
}
\vec{\beta}
-----------

\gamma E \vec{\beta}
]

After boosting:

[
\sum_i \vec{p}'_i \approx 0
]

Numerical verification typically yields residuals:

```text
~10^-15 GeV
```

consistent with floating-point precision.

---

### Visualization

Rest-frame constituent distributions reveal:

**Quark Jets**

* Compact structure
* Hard core
* Clear directional pattern

**Gluon Jets**

* Diffuse distribution
* More isotropic topology
* Greater angular spread

---

## D. Quark vs. Gluon Jet Classification

### Rest-Frame Features

Five observables are extracted:

| Feature      | Description                |
| ------------ | -------------------------- |
| Mass         | Jet invariant mass         |
| Width        | Angular spread             |
| pTD          | Momentum dispersion        |
| Sphericity   | Event-shape variable       |
| Thrust Minor | Secondary shape observable |

---

### Sphericity

Construct momentum tensor:

[
M_{ab}
======

\sum_i p_{i,a}p_{i,b}
]

If

[
\lambda_1 \le \lambda_2 \le \lambda_3
]

are eigenvalues,

[
S
=

\frac{3}{2}
\frac{
\lambda_1+\lambda_2
}{
\lambda_1+\lambda_2+\lambda_3
}
]

Interpretation:

```text
S = 0 → Pencil-like
S = 1 → Isotropic
```

Gluon jets generally exhibit larger sphericity.

---

### Classifier

Model:

```python
GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1
)
```

Data split:

```python
80% Training
20% Testing
```

Features are standardized using:

```python
StandardScaler
```

---

### Evaluation Metrics

#### ROC Curve

Measures discrimination performance over all thresholds.

Result:

```text
AUC ≈ 0.815
```

---

#### Confusion Matrix

Evaluated at:

```python
threshold = 0.5
```

Provides counts of:

* True Positives
* False Positives
* True Negatives
* False Negatives

---

#### Feature Importance

Most important feature:

```text
Jet Mass
```

This aligns with QCD expectations that gluon jets tend to be heavier.

---

### Comparison with Lab-Frame Features

An identical model is trained using:

* Mass
* Width
* pTD

computed directly in the laboratory frame.

Result:

```text
Rest Frame AUC ≈ 0.815
Lab Frame AUC ≈ 0.805
```

Improvement:

```text
ΔAUC ≈ 0.01
```

Although modest, the gain is consistent and demonstrates that removing global boosts exposes more intrinsic jet structure.

---

# Results

Key findings:

| Observable   | Quark Jets | Gluon Jets |
| ------------ | ---------- | ---------- |
| Multiplicity | Lower      | Higher     |
| Mass         | Smaller    | Larger     |
| Width        | Narrower   | Wider      |
| pTD          | Higher     | Lower      |
| Sphericity   | Lower      | Higher     |

Classifier performance:

```text
AUC ≈ 0.815
```

Most informative feature:

```text
Jet Mass
```

---

# Key Physics Insights

This study reproduces several classic predictions of Quantum Chromodynamics:

* Gluons radiate more strongly than quarks.
* Stronger radiation produces more constituents.
* Increased radiation broadens the jet.
* Broader radiation increases invariant mass.
* Rest-frame observables reduce kinematic distortions and improve discrimination.

These effects collectively enable accurate quark/gluon separation using only a small set of interpretable physics observables.

---

# Future Improvements

Possible extensions include:

* Deep neural networks on constituent-level information
* Graph Neural Networks (GNNs)
* Particle Transformer architectures
* Jet images and CNN-based classification
* Additional event-shape observables
* Hyperparameter optimization

Such approaches typically achieve significantly higher performance than handcrafted observables while preserving physical interpretability.

---

# Acknowledgments

DeepSeek assisted with formatting suggestions, documentation refinement, and organizational improvements during the preparation of this project.
