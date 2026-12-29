#ifndef LINEAR_H
#define LINEAR_H

typedef struct{
    float* values;
    int size;
} Vector;


typedef struct{
    float* values;
    int rows;
    int cols;
} Matrix;

float magnitude_vector(Vector v1);
Vector element_wise_mul(Vector v1, Vector v2);
void matrix_transpose(Matrix* A, Matrix* B);
void mul_matrix(Matrix* A , Matrix* B, Matrix* C);
Vector scale_vector(Vector v1, float scaler);
Vector add_vectors(Vector v1, Vector v2);
Vector transform_vector(Matrix* A, Vector x);
float dot_product(Vector v_1, Vector v_2);
float read_matrix_index(Matrix* A, int row, int col);
void insert_matrix_index(Matrix* A, int row, int col, float value);
float read_matrix_index(Matrix* A, int row, int col);
float max_element(Vector v1);
Vector access_row(Matrix* A, int row);
Vector copy_vector(Vector v1);
#endif





