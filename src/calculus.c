#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/calculus.h"

#define MAX_ITER 10000
#define EPSILON 1e-6

double differentiate(double (*f)(double), double x){
	return (f(x+EPSILON)-f(x-EPSILON))/(2*EPSILON);
}

double* gradient(double (*f)(double,double), double x, double y){
	double* result=(double*)malloc(sizeof(double)*2);
	result[0]=(f(x+EPSILON,y)-f(x-EPSILON,y))/(2*EPSILON);
	result[1]=(f(x,y+EPSILON)-f(x,y-EPSILON))/(2*EPSILON);
return result;
}

double* minima(double (*f)(double,double), double x, double y, double lr){
	double* grad=gradient(f,x,y);
	double* result=(double*)malloc(sizeof(double)*2);
	int i=1;
	while(!(fabs(grad[0])<EPSILON && fabs(grad[1])<EPSILON) && (i<MAX_ITER)){
		printf("Iteration %d : x = %lf and y = %lf\n",i,x,y);
		x=x-lr*grad[0];
		y=y-lr*grad[1];
		free(grad);
		grad=gradient(f,x,y);
		i++;
	}
	result[0]=x;
	result[1]=y;
	printf("\nFinal Gradient : ( %lf , %lf )\n",grad[0],grad[1]);
	free(grad);
return result;
}
