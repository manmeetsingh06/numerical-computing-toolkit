#ifndef CALCULUS_H
#define CALCULUS_H

double differentiate(double (*f)(double), double x);
double* gradient(double (*f)(double, double), double x, double y);
double* minima(double (*f)(double, double), double x, double y, double lr);

#endif
