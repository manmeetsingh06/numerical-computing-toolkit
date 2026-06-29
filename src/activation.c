#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/activation.h"

double linear_act(double x){
	return x;
}

double sigmoid(double x){
	return 1/(1+exp(-x));
}

double ReLU(double x){
	if(x>0) return x;
	else return 0;
}

double leakyReLU(double x){
	if(x>0) return x;
	else return 0.01*x;
}

double softmax(double* x, int i, int dim){
	double max=x[0];
	for(int k=1;k<dim;k++){
		if(x[k]>max) max=x[k];
	}
	double sum=0.0;
	for(int j=0;j<dim;j++) sum+=exp(x[j]-max);
return exp(x[i]-max)/sum;
}

double mse(double* y, double* x, int dim){
	double sum=0;
	for(int i=0;i<dim;i++) sum+=((y[i]-x[i])*(y[i]-x[i]));
return sum/(double)dim;
}


double ce(double* y, double* x, int dim){
	double sum=0;
	for(int i=0;i<dim;i++){
		double xi=x[i];
		if(xi<1e-15) xi=1e-15;
		if(xi>1-1e-15) xi=1-1e-15;
		sum+=(y[i]*log(xi))+((1-y[i])*log(1-xi));
	}
return -sum/(double)dim;
}
