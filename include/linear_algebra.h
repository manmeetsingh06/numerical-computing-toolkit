#ifndef LINEAR_ALGEBRA_H
#define LINEAR_ALGEBRA_H

double* add_vec(double* a, double* b, int dim);
double* subtract_vec(double* a, double* b, int dim);
double* scale_vector(double scale, double* a, int dim);
double dot_product(double* a, double* b, int dim);
double euclidean_norm(double* x, int dim);
double* unit_vector(double* x, int dim);
double angle_between(double* x, double* y, int dim);
void print_vector(double* x, int dim);

double** add_matrices(double** a, double** b, int m, int n);
double** subtract_matrices(double** a, double** b, int m, int n);
double** scale_matrix(double scale, double** a, int m, int n);
double** multiply_matrices(double** a, double** b, int m, int n, int p);
double** transpose(double** a, int m, int n);
double** reduce_matrix(double** A, int n, int r, int p);
double det(double** A, int n);
double** inverse2(double** A);
double** inverse3(double** A);
double* left_multiply(double** A, double* x, int m, int n);
void print_matrix(double** a, int m, int n);
void free_matrix(double** a, int m);

#endif
