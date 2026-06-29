#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "../include/regression.h"

#define MAX_ITER 10000
#define EPSILON 1e-6

static void swap(int* a, int* b){
	int temp=*a; *a=*b; *b=temp;
}

static void shuffle(int* idx, int size){
	for(unsigned int i=size-1;i>0;i--){
		int r=rand()%(i+1);
		swap(&idx[r],&idx[i]);
	}
}

// BGD
static double* gradient_bgd(double* x, double* y, int n, double w, double b){
	double* result=(double*)malloc(sizeof(double)*2);
	result[0]=0; result[1]=0;
	for(int i=0;i<n;i++){
		result[0]+=(-2)*(y[i]-w*x[i]-b)*x[i];
		result[1]+=(-2)*(y[i]-w*x[i]-b);
	}
	result[0]/=n;
	result[1]/=n;
return result;
}

double* linear_regression_bgd(double* x, double* y, int n, double lr){
	double* result=(double*)malloc(sizeof(double)*2);

	double* xc=(double*)malloc(sizeof(double)*n);
	double* yc=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<n;i++){xc[i]=x[i]; yc[i]=y[i];}

	double min_x=xc[0],max_x=xc[0],min_y=yc[0],max_y=yc[0];
	for(int i=0;i<n;i++){
		if(xc[i]>max_x) max_x=xc[i]; if(yc[i]>max_y) max_y=yc[i];
		if(xc[i]<min_x) min_x=xc[i]; if(yc[i]<min_y) min_y=yc[i];
	}
	double range_x=(max_x-min_x<1e-12)?1.0:max_x-min_x;
	double range_y=(max_y-min_y<1e-12)?1.0:max_y-min_y;
	for(int i=0;i<n;i++){
		xc[i]=(xc[i]-min_x)/range_x;
		yc[i]=(yc[i]-min_y)/range_y;
	}

	double w=1, b=0;
	double* grad=gradient_bgd(xc,yc,n,w,b);
	int epoch=1;
	while(!(fabs(grad[0])<EPSILON && fabs(grad[1])<EPSILON) && (epoch<MAX_ITER)){
		w-=lr*grad[0];
		b-=lr*grad[1];
		free(grad);
		grad=gradient_bgd(xc,yc,n,w,b);
		epoch++;
	}
	free(grad); free(xc); free(yc);

	result[0]=w*(range_y/range_x);
	result[1]=b*range_y+min_y-result[0]*min_x;
	printf("  BGD  -> w = %lf,  b = %lf  | epochs: %d\n", result[0], result[1], epoch);
return result;
}

//sgd
double* linear_regression_sgd(double* x, double* y, int n, double lr){
	int max_epoch;
	if(n<=1000) max_epoch=500;
	else if(n<=10000) max_epoch=300;
	else if(n<=100000) max_epoch=200;
	else max_epoch=100;

	double* xc=(double*)malloc(sizeof(double)*n);
	double* yc=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<n;i++){xc[i]=x[i]; yc[i]=y[i];}

	double min_x=xc[0],max_x=xc[0],min_y=yc[0],max_y=yc[0];
	for(int i=0;i<n;i++){
		if(xc[i]>max_x) max_x=xc[i]; if(yc[i]>max_y) max_y=yc[i];
		if(xc[i]<min_x) min_x=xc[i]; if(yc[i]<min_y) min_y=yc[i];
	}
	double range_x = (max_x-min_x < 1e-12) ? 1.0 : max_x-min_x;
	double range_y = (max_y-min_y < 1e-12) ? 1.0 : max_y-min_y;
	for(int i=0;i<n;i++){
		xc[i]=(xc[i]-min_x)/range_x;
		yc[i]=(yc[i]-min_y)/range_y;
	}

	double* result=(double*)malloc(sizeof(double)*2);
	double w=0, b=0;
	int* idx=(int*)malloc(sizeof(int)*n);
	for(int i=0;i<n;i++) idx[i]=i;
	double grad[2];

	for(int epoch=0;epoch<max_epoch;epoch++){
		shuffle(idx,n);
		for(int j=0;j<n;j++){
			int i=idx[j];
			grad[0]=(-2)*(yc[i]-w*xc[i]-b)*xc[i];
			grad[1]=(-2)*(yc[i]-w*xc[i]-b);
			w-=lr*grad[0];
			b-=lr*grad[1];
		}
	}

	result[0]=w*(range_y/range_x);
	result[1]=b*range_y+min_y-result[0]*min_x;
	printf("  SGD  -> w = %lf,  b = %lf  | epochs: %d\n", result[0], result[1], max_epoch);
	free(idx); free(xc); free(yc);
return result;
}
static void gradient_mbgd(double* x, double* y, double w, double b, int i, int k, int n, double grad[2], int* idx){
	int j;
	grad[0]=0; grad[1]=0;
	for(int it=i*k;it<k+i*k && it<n;it++){
		j=idx[it];
		grad[0]+=(y[j]-w*x[j]-b)*x[j];
		grad[1]+=(y[j]-w*x[j]-b);
	}
	grad[0]*=(-2.0)/(double)k;
	grad[1]*=(-2.0)/(double)k;
}

//mgbd
double* linear_regression_mbgd(double* x, double* y, int n, int k, double lr){
	int max_epoch=(5000*k)/n;
	if(max_epoch<1) max_epoch=1;

	double* xc=(double*)malloc(sizeof(double)*n);
	double* yc=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<n;i++){xc[i]=x[i]; yc[i]=y[i];}

	double min_x=xc[0],max_x=xc[0],min_y=yc[0],max_y=yc[0];
	for(int i=0;i<n;i++){
		if(xc[i]>max_x) max_x=xc[i]; if(yc[i]>max_y) max_y=yc[i];
		if(xc[i]<min_x) min_x=xc[i]; if(yc[i]<min_y) min_y=yc[i];
	}
	double range_x = (max_x-min_x < 1e-12) ? 1.0 : max_x-min_x;
	double range_y = (max_y-min_y < 1e-12) ? 1.0 : max_y-min_y;
	for(int i=0;i<n;i++){
		xc[i]=(xc[i]-min_x)/range_x;
		yc[i]=(yc[i]-min_y)/range_y;
	}

	double* result=(double*)malloc(sizeof(double)*2);
	double w=0, b=0;
	int* idx=(int*)malloc(sizeof(int)*n);
	for(int i=0;i<n;i++) idx[i]=i;
	double grad[2];

	for(int epoch=0;epoch<max_epoch;epoch++){
		shuffle(idx,n);
		for(int j=0;j<(n+k-1)/k;j++){
			gradient_mbgd(xc,yc,w,b,j,k,n,grad,idx);
			w-=lr*grad[0];
			b-=lr*grad[1];
		}
	}

	result[0]=w*(range_y/range_x);
	result[1]=b*range_y+min_y-result[0]*min_x;
	printf("  MBGD -> w = %lf,  b = %lf  | epochs: %d  (batch size: %d)\n", result[0], result[1], max_epoch, k);
	free(idx); free(xc); free(yc);
return result;
}
