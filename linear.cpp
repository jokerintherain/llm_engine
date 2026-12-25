#include <iostream>
#include "linear.h"

void insert_matrix_index(Matrix* A, int row, int col, float value){

    A->values[A->cols*(row-1) + (col-1)] = value;

}
float read_matrix_index(Matrix* A, int row, int col){
    return A->values[A->cols*(row-1) + (col-1) ];
}


float dot_product(Vector v_1, Vector v_2){
    float result = 0;

    for(int i = 0; i < v_1.size; i++)
        result += v_1.values[i]*v_2.values[i];

}


Vector transform_vector(Matrix* A, Vector* x){
    Vector result = {(float*)malloc(sizeof(float) * x->size),x->size};



    for(int row = 1; row <= A->rows; row++){
        for(int col = 1; col <= A->cols; col++){
            result.values[row-1] += read_matrix_index(A,row,col)*x->values[col-1];


        }


    }

    return result;
}

Vector add_vectors(Vector v1, Vector v2){
    Vector v3;
    v3.values = (float*)malloc(sizeof(float)*v1.size);
    v3.size = v1.size;
    for(int i = 0; i < v1.size;i++)
        v3.values[i] = v1.values[i] + v2.values[i];
    return v3;


}


Vector scale_vector(Vector v1, float scaler){
    for(int i = 0; i < v1.size;i++)
        v1.values[i] *= scaler;
    return v1;
}



void mul_matrix(Matrix* A , Matrix* B, Matrix* C){
    C->rows = A->rows;
    C->cols = B->cols;
    C->values = (float*)malloc(sizeof(float)*C->rows*C->cols);
    float buff;
    int col_result = 1;
    for(int row = 1; i <= A->rows; row++){
        buff = 0;
        if(col_result > C->cols) col_result = 1;
        for(int col = 1; i <= A->cols; col++){
            buff += read_matrix_index(A,row,col)*read_matrix_index(B,col,row);



        }

        insert_matrix_index(C,row,col_result,buff);
        col_result++;

    }



}

void matrix_transpose(Matrix* A, Matrix* B){
    B->rows = A->cols;
    B->cols = A->rows;
    B->values = (float*)malloc(sizeof(float)*A->cols*A->rows);

    for(int row = 1; row <= A->rows; row++){
        for(int col = 1; col <= A->cols; col++){
            insert_matrix_index(B,col,row,read_matrix_index(A,row,col));



        }


    }



}

Vector element_wise_mul(Vector v1, Vector v2){
    for(int i = 0; i < v1.size;i++)
        v1.values[i] *= v2.values[i];
    return v1;
}






