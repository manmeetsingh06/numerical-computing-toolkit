#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "../include/linear_algebra.h"
#include "../include/calculus.h"
#include "../include/activation.h"
#include "../include/regression.h"

// ── predefined functions for calculus ──────────────────────

static double f_square(double x)       { return x*x; }
static double f_cube(double x)         { return x*x*x - 2*x + 1; }
static double f_sin(double x)          { return sin(x); }
static double f_exp(double x)          { return exp(x); }

static double f_paraboloid(double x, double y) { return x*x + y*y + x*y + x + 7*y + 3; }
static double f_sinxy(double x, double y)      { return sin(x*y); }
static double f_rosenbrock(double x, double y) { return (1-x)*(1-x) + 100*(y-x*x)*(y-x*x); }

// ── helper: read a matrix from user ────────────────────────

double** read_matrix(int m, int n) {
    double** A = (double**)malloc(sizeof(double*)*m);
    for(int i=0;i<m;i++) A[i]=(double*)malloc(sizeof(double)*n);
    printf("  Enter values row by row:\n");
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++){
            printf("  A[%d][%d]: ", i, j);
            scanf("%lf", &A[i][j]);
        }
    return A;
}

double* read_vector(int dim) {
    double* v = (double*)malloc(sizeof(double)*dim);
    for(int i=0;i<dim;i++){
        printf("  v[%d]: ", i);
        scanf("%lf", &v[i]);
    }
    return v;
}

// ── LINEAR ALGEBRA MENU ─────────────────────────────────────

void menu_linear_algebra() {
    int choice;
    do {
        printf("\n  Linear Algebra\n");
        printf("  --------------------------------\n");
        printf("  1. Vector operations\n");
        printf("  2. Matrix addition / subtraction\n");
        printf("  3. Matrix multiplication\n");
        printf("  4. Transpose\n");
        printf("  5. Determinant\n");
        printf("  6. Inverse (2x2 or 3x3)\n");
        printf("  7. Matrix-vector multiplication\n");
        printf("  0. Back\n");
        printf("  Choice: ");
        scanf("%d", &choice);

        if(choice==1){
            int dim;
            printf("  Enter dimension: ");
            scanf("%d", &dim);
            printf("  Vector a:\n");
            double* a = read_vector(dim);
            printf("  Vector b:\n");
            double* b = read_vector(dim);

            double* s = add_vec(a,b,dim);
            printf("  a + b ="); print_vector(s,dim); free(s);
            double* d = subtract_vec(a,b,dim);
            printf("  a - b ="); print_vector(d,dim); free(d);
            printf("  dot(a,b) = %lf\n", dot_product(a,b,dim));
            printf("  norm(a)  = %lf\n", euclidean_norm(a,dim));
            printf("  norm(b)  = %lf\n", euclidean_norm(b,dim));
            if(euclidean_norm(a,dim) < 1e-12 || euclidean_norm(b,dim) < 1e-12)
                printf("  angle(a,b) = undefined (zero vector)\n");
            else
                printf("  angle(a,b) = %lf radians\n", angle_between(a,b,dim));
            free(a); free(b);
        }
        else if(choice==2){
            int m,n;
            printf("  Rows: "); scanf("%d",&m);
            printf("  Cols: "); scanf("%d",&n);
            printf("  Matrix A:\n"); double** A=read_matrix(m,n);
            printf("  Matrix B:\n"); double** B=read_matrix(m,n);
            double** S=add_matrices(A,B,m,n);
            double** D=subtract_matrices(A,B,m,n);
            printf("  A + B:\n"); print_matrix(S,m,n); printf("\n");
            printf("  A - B:\n"); print_matrix(D,m,n); printf("\n");
            free_matrix(A,m); free_matrix(B,m);
            free_matrix(S,m); free_matrix(D,m);
        }
        else if(choice==3){
            int m,n,p;
            printf("  A is (m x n), B is (n x p)\n");
            printf("  m: "); scanf("%d",&m);
            printf("  n: "); scanf("%d",&n);
            printf("  p: "); scanf("%d",&p);
            printf("  Matrix A (%dx%d):\n",m,n); double** A=read_matrix(m,n);
            printf("  Matrix B (%dx%d):\n",n,p); double** B=read_matrix(n,p);
            double** C=multiply_matrices(A,B,m,n,p);
            printf("  A x B:\n"); print_matrix(C,m,p); printf("\n");
            free_matrix(A,m); free_matrix(B,n); free_matrix(C,m);
        }
        else if(choice==4){
            int m,n;
            printf("  Rows: "); scanf("%d",&m);
            printf("  Cols: "); scanf("%d",&n);
            printf("  Matrix A:\n"); double** A=read_matrix(m,n);
            double** T=transpose(A,m,n);
            printf("  Transpose:\n"); print_matrix(T,n,m); printf("\n");
            free_matrix(A,m); free_matrix(T,n);
        }
        else if(choice==5){
            int n;
            printf("  Size (n x n): "); scanf("%d",&n);
            printf("  Matrix A:\n"); double** A=read_matrix(n,n);
            printf("  det(A) = %lf\n", det(A,n));
            free_matrix(A,n);
        }
        else if(choice==6){
            int n;
            printf("  Size (2 or 3): "); scanf("%d",&n);
            if(n!=2 && n!=3){ printf("  Only 2x2 and 3x3 supported.\n"); continue; }
            printf("  Matrix A:\n"); double** A=read_matrix(n,n);
            double** inv = (n==2) ? inverse2(A) : inverse3(A);
            if(inv){ printf("  Inverse:\n"); print_matrix(inv,n,n); printf("\n"); free_matrix(inv,n); }
            else printf("  Matrix is singular (determinant = 0), no inverse.\n");
            free_matrix(A,n);
        }
        else if(choice==7){
            int m,n;
            printf("  Matrix rows: "); scanf("%d",&m);
            printf("  Matrix cols: "); scanf("%d",&n);
            printf("  Matrix A:\n"); double** A=read_matrix(m,n);
            printf("  Vector x (size %d):\n",n); double* x=read_vector(n);
            double* result=left_multiply(A,x,m,n);
            printf("  A * x ="); print_vector(result,m);
            free_matrix(A,m); free(x); free(result);
        }
    } while(choice!=0);
}

// ── CALCULUS MENU ───────────────────────────────────────────

void menu_calculus() {
    int choice;
    do {
        printf("\n  Calculus Tools\n");
        printf("  --------------------------------\n");
        printf("  1. Differentiate f(x) at a point\n");
        printf("  2. Gradient of f(x,y) at a point\n");
        printf("  3. Find minima of f(x,y) using gradient descent\n");
        printf("  0. Back\n");
        printf("  Choice: ");
        scanf("%d",&choice);

        if(choice==1){
            printf("\n  Choose function:\n");
            printf("  1. x^2\n");
            printf("  2. x^3 - 2x + 1\n");
            printf("  3. sin(x)\n");
            printf("  4. e^x\n");
            printf("  Function: ");
            int fc; scanf("%d",&fc);
            double x;
            printf("  Enter x: "); scanf("%lf",&x);
            double (*f)(double) = NULL;
            if(fc==1) f=f_square;
            else if(fc==2) f=f_cube;
            else if(fc==3) f=f_sin;
            else if(fc==4) f=f_exp;
            if(f) printf("  f'(%.4lf) = %lf\n", x, differentiate(f,x));
            else printf("  Invalid choice.\n");
        }
        else if(choice==2){
            printf("\n  Choose function:\n");
            printf("  1. x^2 + y^2 + xy + x + 7y + 3\n");
            printf("  2. sin(xy)\n");
            printf("  3. Rosenbrock: (1-x)^2 + 100(y-x^2)^2\n");
            printf("  Function: ");
            int fc; scanf("%d",&fc);
            double x,y;
            printf("  Enter x: "); scanf("%lf",&x);
            printf("  Enter y: "); scanf("%lf",&y);
            double (*f)(double,double) = NULL;
            if(fc==1) f=f_paraboloid;
            else if(fc==2) f=f_sinxy;
            else if(fc==3) f=f_rosenbrock;
            if(f){
                double* g=gradient(f,x,y);
                printf("  grad f(%.4lf, %.4lf) = (%lf, %lf)\n", x, y, g[0], g[1]);
                free(g);
            } else printf("  Invalid choice.\n");
        }
        else if(choice==3){
            printf("\n  Choose function:\n");
            printf("  1. x^2 + y^2 + xy + x + 7y + 3  (minima at ~1.667, -4.333)\n");
            printf("  2. Rosenbrock: (1-x)^2 + 100(y-x^2)^2  (minima at 1, 1)\n");
            printf("  Function: ");
            int fc; scanf("%d",&fc);
            double x,y,lr;
            printf("  Start x: "); scanf("%lf",&x);
            printf("  Start y: "); scanf("%lf",&y);
            printf("  Learning rate (e.g. 0.1): "); scanf("%lf",&lr);
            double (*f)(double,double) = NULL;
            if(fc==1) f=f_paraboloid;
            else if(fc==2) f=f_rosenbrock;
            if(f){
                double* m=minima(f,x,y,lr);
                printf("  Minima at: (%lf, %lf)\n", m[0], m[1]);
                free(m);
            } else printf("  Invalid choice.\n");
        }
    } while(choice!=0);
}

// ── ACTIVATION MENU ─────────────────────────────────────────

void menu_activation() {
    int choice;
    do {
        printf("\n  Activation & Loss Functions\n");
        printf("  --------------------------------\n");
        printf("  1. Activation functions on a value\n");
        printf("  2. Softmax on a vector\n");
        printf("  3. MSE loss\n");
        printf("  4. Cross Entropy loss\n");
        printf("  0. Back\n");
        printf("  Choice: ");
        scanf("%d",&choice);

        if(choice==1){
            double x;
            printf("  Enter x: "); scanf("%lf",&x);
            printf("  sigmoid(x)   = %lf\n", sigmoid(x));
            printf("  ReLU(x)      = %lf\n", ReLU(x));
            printf("  leakyReLU(x) = %lf\n", leakyReLU(x));
            printf("  linear(x)    = %lf\n", linear_act(x));
        }
        else if(choice==2){
            int dim;
            printf("  Vector size: "); scanf("%d",&dim);
            double* v=(double*)malloc(sizeof(double)*dim);
            for(int i=0;i<dim;i++){
                printf("  v[%d]: ",i); scanf("%lf",&v[i]);
            }
            printf("  softmax = [");
            for(int i=0;i<dim;i++) printf(" %lf", softmax(v,i,dim));
            printf(" ]\n");
            free(v);
        }
        else if(choice==3){
            int dim;
            printf("  Vector size: "); scanf("%d",&dim);
            double* yt=(double*)malloc(sizeof(double)*dim);
            double* yp=(double*)malloc(sizeof(double)*dim);
            printf("  True values:\n");
            for(int i=0;i<dim;i++){ printf("  y_true[%d]: ",i); scanf("%lf",&yt[i]); }
            printf("  Predicted values:\n");
            for(int i=0;i<dim;i++){ printf("  y_pred[%d]: ",i); scanf("%lf",&yp[i]); }
            printf("  MSE = %lf\n", mse(yt,yp,dim));
            free(yt); free(yp);
        }
        else if(choice==4){
            int dim;
            printf("  Vector size: "); scanf("%d",&dim);
            double* yt=(double*)malloc(sizeof(double)*dim);
            double* yp=(double*)malloc(sizeof(double)*dim);
            printf("  True values:\n");
            for(int i=0;i<dim;i++){ printf("  y_true[%d]: ",i); scanf("%lf",&yt[i]); }
            printf("  Predicted values (probabilities 0-1):\n");
            for(int i=0;i<dim;i++){ printf("  y_pred[%d]: ",i); scanf("%lf",&yp[i]); }
            printf("  Cross Entropy = %lf\n", ce(yt,yp,dim));
            free(yt); free(yp);
        }
    } while(choice!=0);
}

// ── REGRESSION MENU ─────────────────────────────────────────

void menu_regression() {
    srand((unsigned)time(NULL));

    char filename[256];
    printf("\n  Enter CSV filename (two columns: x,y) or press Enter for built-in demo: ");
    int c; while((c=getchar())!='\n' && c!=EOF);
    fgets(filename, sizeof(filename), stdin);
    int len=(int)strlen(filename);
    if(len>0 && filename[len-1]=='\n') filename[len-1]='\0';

    double* x=NULL;
    double* y=NULL;
    int n=0;

    if(strlen(filename)==0){
        n=6;
        x=(double*)malloc(sizeof(double)*n);
        y=(double*)malloc(sizeof(double)*n);
        double xd[]={1,2,3,4,5,6};
        double yd[]={3.1,5.9,9.2,11.8,15.1,18.2};
        for(int i=0;i<n;i++){x[i]=xd[i]; y[i]=yd[i];}
        printf("  Using built-in demo: y ~ 3x  (%d points)\n\n", n);
    } else {
        FILE* f=fopen(filename,"r");
        if(!f){ printf("  Error: cannot open '%s'\n", filename); return; }
        double tx,ty;
        while(fscanf(f,"%lf,%lf\n",&tx,&ty)==2) n++;
        rewind(f);
        if(n==0){ printf("  Error: no valid data found.\n"); fclose(f); return; }
        x=(double*)malloc(sizeof(double)*n);
        y=(double*)malloc(sizeof(double)*n);
        for(int i=0;i<n;i++) fscanf(f,"%lf,%lf\n",&x[i],&y[i]);
        fclose(f);
        printf("  Loaded %d data points from '%s'\n\n", n, filename);
    }

    int choice;
    do {
        printf("\n  Linear Regression\n");
        printf("  --------------------------------\n");
        printf("  1. Batch Gradient Descent (BGD)\n");
        printf("  2. Stochastic Gradient Descent (SGD)\n");
        printf("  3. Mini-Batch Gradient Descent (MBGD)\n");
        printf("  4. Run all three\n");
        printf("  0. Back\n");
        printf("  Choice: ");
        scanf("%d",&choice);

        if(choice==1){
            double lr;
            printf("  Learning rate (recommended 0.01): "); scanf("%lf",&lr);
            double* r=linear_regression_bgd(x,y,n,lr);
            free(r);
        }
        else if(choice==2){
            double lr;
            printf("  Learning rate (recommended 0.1): "); scanf("%lf",&lr);
            double* r=linear_regression_sgd(x,y,n,lr);
            free(r);
        }
        else if(choice==3){
            int k; double lr;
            printf("  Batch size (recommended 10): "); scanf("%d",&k);
            printf("  Learning rate (recommended 0.1): "); scanf("%lf",&lr);
            double* r=linear_regression_mbgd(x,y,n,k,lr);
            free(r);
        }
        else if(choice==4){
            printf("  Running all three with recommended settings...\n");
            double* r1=linear_regression_bgd(x,y,n,0.01); free(r1);
            double* r2=linear_regression_sgd(x,y,n,0.1); free(r2);
            double* r3=linear_regression_mbgd(x,y,n,10,0.1); free(r3);
        }
    } while(choice!=0);

    free(x); free(y);
}

// ── MAIN ────────────────────────────────────────────────────

int main(){
    int choice;
    do {
        printf("\n========================================\n");
        printf("       Numerical Computing Toolkit\n");
        printf("========================================\n");
        printf("  1. Linear Algebra\n");
        printf("  2. Calculus\n");
        printf("  3. Activation & Loss Functions\n");
        printf("  4. Linear Regression\n");
        printf("  0. Exit\n\n");
        printf("  Enter choice: ");
        scanf("%d",&choice);

        if(choice==1) menu_linear_algebra();
        else if(choice==2) menu_calculus();
        else if(choice==3) menu_activation();
        else if(choice==4) menu_regression();
    } while(choice!=0);

    printf("  Goodbye.\n");
    return 0;
}
