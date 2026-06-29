#ifndef REGRESSION_H
#define REGRESSION_H

double* linear_regression_bgd(double* x, double* y, int n, double lr);
double* linear_regression_sgd(double* x, double* y, int n, double lr);
double* linear_regression_mbgd(double* x, double* y, int n, int k, double lr);

#endif
