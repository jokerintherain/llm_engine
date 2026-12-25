#include <iostream>
#include "linear.h"


float read_matrix_index(Matrix* A, int row, int col){
    return A->values[A->cols*(row-1) + col ];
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











