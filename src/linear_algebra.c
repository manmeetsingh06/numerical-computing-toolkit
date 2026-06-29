#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/linear_algebra.h"

//  ****Vector Algebra****

double* add_vec(double* a, double* b, int dim){
	double* c=(double*)malloc(sizeof(double)*dim);
	for(int i=0;i<dim;i++) c[i]=a[i]+b[i];
return c;
}

double* subtract_vec(double* a, double* b, int dim){
	double* c=(double*)malloc(sizeof(double)*dim);
	for(int i=0;i<dim;i++) c[i]=a[i]-b[i];
return c;
}

double* scale_vector(double scale, double* a, int dim){
	double* result=(double*)malloc(sizeof(double)*dim);
	for(int i=0;i<dim;i++) result[i]=scale*a[i];
return result;
}

double dot_product(double* a, double* b, int dim){
	double sum=0;
	for(int i=0;i<dim;i++) sum+=a[i]*b[i];
return sum;
}

double euclidean_norm(double* x, int dim){
	double norm = sqrt(dot_product(x,x,dim));
return norm;
}

double* unit_vector(double* x, int dim){
	double* result=(double*)malloc(sizeof(double)*dim);
	double norm = euclidean_norm(x,dim);
	for(int i=0;i<dim;i++) result[i]=x[i]/norm;
return result;
}

double angle_between(double* x, double* y, int dim){
	double* X=unit_vector(x,dim);
	double* Y=unit_vector(y,dim);
	double cosine=dot_product(X,Y,dim);
	free(X); free(Y);
	if(cosine>1.0) cosine=1.0;
	if(cosine<-1.0) cosine=-1.0;
return acos(cosine);
}

void print_vector(double* x, int dim){
	printf("\n (");
	for(int i=0;i<dim;i++) printf(" %lf ,",x[i]);
	printf("\b)\n");
}

// ****Matrices/Transformations****

double** add_matrices(double** a, double** b, int m, int n){
	double** result=(double**)malloc(sizeof(double*)*m);
	for(int i=0;i<m;i++) result[i]=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<m;i++)
		for(int j=0;j<n;j++)
			result[i][j]=a[i][j]+b[i][j];
return result;
}

double** subtract_matrices(double** a, double** b, int m, int n){
	double** result=(double**)malloc(sizeof(double*)*m);
	for(int i=0;i<m;i++) result[i]=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<m;i++)
		for(int j=0;j<n;j++)
			result[i][j]=a[i][j]-b[i][j];
return result;
}

double** scale_matrix(double scale, double** a, int m, int n){
	double** result=(double**)malloc(sizeof(double*)*m);
	for(int i=0;i<m;i++) result[i]=(double*)malloc(sizeof(double)*n);
	for(int i=0;i<m;i++)
		for(int j=0;j<n;j++)
			result[i][j]=scale*a[i][j];
return result;
}

double** multiply_matrices(double** a, double** b, int m, int n, int p){
	double** result=(double**)malloc(sizeof(double*)*m);
	for(int i=0;i<m;i++) result[i]=(double*)malloc(sizeof(double)*p);
	double sum=0;
	for(int i=0;i<m;i++){
		for(int j=0;j<p;j++){
			sum=0;
			for(int k=0;k<n;k++) sum+=a[i][k]*b[k][j];
			result[i][j]=sum;
		}
	}
return result;
}

double** transpose(double** a, int m, int n){
	double** result=(double**)malloc(sizeof(double*)*n);
	for(int i=0;i<n;i++) result[i]=(double*)malloc(sizeof(double)*m);
	for(int i=0;i<m;i++)
		for(int j=0;j<n;j++)
			result[j][i]=a[i][j];
return result;
}

double** reduce_matrix(double** A, int n, int r, int p){
	double** result=(double**)malloc(sizeof(double*)*(n-1));
	for(int i=0;i<n-1;i++) result[i]=(double*)malloc(sizeof(double)*(n-1));
	int temp1=0, temp2=0;
	for(int i=0;i<n;i++){
		if(i==p){temp2=1; continue;}
		for(int j=0;j<n;j++){
			if(j==r){temp1=1; continue;}
			result[i-temp2][j-temp1]=A[i][j];
		}
		temp1=0;
	}
return result;
}

double det(double** A, int n){
	double sum=0;
	if(n==1) return A[0][0];
	for(int j=0;j<n;j++){
		double** a=reduce_matrix(A,n,j,0);
		if(j%2==0) sum+=A[0][j]*det(a,n-1);
		else sum+=(-1)*A[0][j]*det(a,n-1);
		for(int x=0;x<n-1;x++) free(a[x]);
		free(a);
	}
return sum;
}

double** inverse2(double** A){
	double determinant=(A[0][0]*A[1][1])-(A[0][1]*A[1][0]);
	if(fabs(determinant)<1e-12) return NULL;
	double** result=(double**)malloc(sizeof(double*)*2);
	for(int i=0;i<2;i++) result[i]=(double*)malloc(sizeof(double)*2);
	result[0][0]=(1.0/determinant)*A[1][1];
	result[0][1]=(-1)*(1.0/determinant)*A[0][1];
	result[1][0]=(-1)*(1.0/determinant)*A[1][0];
	result[1][1]=(1.0/determinant)*A[0][0];
return result;
}

double** inverse3(double** A){
	double determinant=(A[0][0]*(A[1][1]*A[2][2]-A[2][1]*A[1][2]))-(A[0][1]*(A[1][0]*A[2][2]-A[2][0]*A[1][2]))+(A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]));
	if(fabs(determinant)<1e-12) return NULL;
	double** result=(double**)malloc(sizeof(double*)*3);
	for(int i=0;i<3;i++) result[i]=(double*)malloc(sizeof(double)*3);
	result[0][0]=(1.0/determinant)*(A[1][1]*A[2][2]-A[2][1]*A[1][2]);
	result[0][1]=(-1)*(1.0/determinant)*(A[0][1]*A[2][2]-A[2][1]*A[0][2]);
	result[0][2]=(1.0/determinant)*(A[0][1]*A[1][2]-A[1][1]*A[0][2]);
	result[1][0]=(-1)*(1.0/determinant)*(A[1][0]*A[2][2]-A[2][0]*A[1][2]);
	result[1][1]=(1.0/determinant)*(A[0][0]*A[2][2]-A[2][0]*A[0][2]);
	result[1][2]=(-1)*(1.0/determinant)*(A[0][0]*A[1][2]-A[1][0]*A[0][2]);
	result[2][0]=(1.0/determinant)*(A[1][0]*A[2][1]-A[2][0]*A[1][1]);
	result[2][1]=(-1)*(1.0/determinant)*(A[0][0]*A[2][1]-A[2][0]*A[0][1]);
	result[2][2]=(1.0/determinant)*(A[0][0]*A[1][1]-A[1][0]*A[0][1]);
return result;
}

double* left_multiply(double** A, double* x, int m, int n){
	double* result=(double*)malloc(sizeof(double)*m);
	for(int i=0;i<m;i++) result[i]=dot_product(A[i],x,n);
return result;
}

void print_matrix(double** a, int m, int n){
	printf("| ");
	for(int i=0;i<m;i++){
		for(int j=0;j<n;j++) printf("  %lf  ",a[i][j]);
		printf(" |\n| ");
	}
	printf("\b ");
}

void free_matrix(double** a, int m){
	for(int i=0;i<m;i++) free(a[i]);
	free(a);
}
