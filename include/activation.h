#ifndef ACTIVATION_H
#define ACTIVATION_H

double linear_act(double x);
double sigmoid(double x);
double ReLU(double x);
double leakyReLU(double x);
double softmax(double* x, int i, int dim);
double mse(double* y, double* x, int dim);
double ce(double* y, double* x, int dim);

#endif
