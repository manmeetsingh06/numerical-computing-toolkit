# Numerical Computing Toolkit

A command-line toolkit written in C that implements core numerical computing concepts from scratch — linear algebra, calculus tools, and machine learning optimization algorithms. No external ML libraries used beyond standard math.h.

Built out of curiosity about how the math behind machine learning actually works at the implementation level.

---

## What it can do

### Linear Algebra
Vectors and matrices with real user input — enter your own values and compute:
- Vector addition, subtraction, scaling, dot product
- Euclidean norm and unit vector
- Angle between vectors
- Matrix addition, subtraction, multiplication, transpose
- Determinant (any square matrix, recursive cofactor expansion)
- Inverse (2x2 and 3x3)
- Matrix-vector multiplication

### Calculus
Numerical methods on a set of built-in functions:
- Differentiation using central difference formula
- Gradient computation for f(x,y)
- Gradient descent to find minima — shows each iteration converging in real time

Functions available: x², x³-2x+1, sin(x), eˣ, paraboloid, sin(xy), Rosenbrock

### Activation & Loss Functions
- Sigmoid, ReLU, Leaky ReLU, Linear
- Softmax (with numerical stability via max subtraction)
- Mean Squared Error
- Cross Entropy loss

### Linear Regression
Three optimization variants, all working on user-provided CSV data:
- Batch Gradient Descent (BGD)
- Stochastic Gradient Descent (SGD) with Fisher-Yates shuffle
- Mini-Batch Gradient Descent (MBGD)

All three include data normalization for numerical stability and denormalization of results.

---

## Build

```bash
gcc -std=c11 -O2 -o toolkit src/main.c src/linear_algebra.c src/calculus.c src/activation.c src/regression.c -lm
```

Or with make:
```bash
make
```

Tested on Windows (MinGW) and Linux.

---

## Run

```bash
./toolkit
```

Navigate the menu to pick what you want to compute. Everything takes live input except gradient descent functions which use predefined equations.

For linear regression, prepare a CSV file with two columns (x, y):
```
1,3.1
2,5.9
3,9.2
```

Then enter the filename when prompted. A sample `data.csv` is included.

---

## Sample output

```
--- Gradient Descent ---
Iteration 1  : x = 10.000000, y = 10.000000
Iteration 2  : x = 6.900000,  y = 6.300000
...
Iteration 142: x = 1.666666,  y = -4.333332
Minima at: (1.666666, -4.333332)

--- Linear Regression (y = 3x + noise, 10 points) ---
BGD  -> w = 3.009697,  b = 0.006669
SGD  -> w = 3.007966,  b = 0.004345
MBGD -> w = 3.009697,  b = 0.006667
```

---

## Project structure

```
math-toolkit/
├── src/
│   ├── main.c            — menus and user interaction
│   ├── linear_algebra.c  — vector and matrix operations
│   ├── calculus.c        — differentiation, gradient, gradient descent
│   ├── activation.c      — activation functions and loss functions
│   └── regression.c      — BGD, SGD, Mini-Batch GD
├── include/
│   ├── linear_algebra.h
│   ├── calculus.h
│   ├── activation.h
│   └── regression.h
├── data.csv
├── Makefile
└── README.md
```
