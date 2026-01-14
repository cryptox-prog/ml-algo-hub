# ml-algo-hub

A hands-on machine learning repository featuring from-scratch C++ implementations and Python reference implementations of core ML algorithms, applied to real-world datasets.

This project focuses on understanding algorithms at a low level.

# Implemented Algorithms

Implemented in C++ (From Scratch)
Problem	Algorithm
California Housing	Linear Regression
Breast Cancer	Logistic Regression
Breast Cancer	Decision Tree (Entropy-based)

# C++ Highlights

- Custom matrix class (no external math libraries)
- Gradient Descent optimization
- Newton Raphson using hessian
- Entropy-based decision tree splitting
- Train/test dataset split utilities

Classification metrics (accuracy, precision, recall, F1). Python implementations serve as ground truth and validation for C++ results.

# Building & Running (C++)
```bash
cmake -DEXAMPLE_NAME=test_lin_reg -B build && cmake --build build && ./build/run_test
```

# Project Goals

- Learn ML algorithms by implementing them from scratch
- Compare low level C++ implementations with Python libraries
- Understand optimization, loss functions, and data handling
- Build reusable ML components (matrix, metrics, models)

# Future Work

- Random Forests
- KNN
- Support Vector Machines
- Gradient Boosting
- Model persistence
- Tree visualization