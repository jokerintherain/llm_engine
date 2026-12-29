#include <iostream>
#include <cmath>
#include "linear.h"

void insert_matrix_index(Matrix* A, int row, int col, float value){

    A->values[A->cols*(row) + (col)] = value;

}
float read_matrix_index(Matrix* A, int row, int col){
    return A->values[A->cols*(row) + (col) ];
}


float dot_product(Vector v_1, Vector v_2){
    float result = 0;

    for(int i = 0; i < v_1.size; i++)
        result += v_1.values[i]*v_2.values[i];
    return result;
}


Vector transform_vector(Matrix* A, Vector* x){
    Vector result = {(float*)malloc(sizeof(float) * x->size),x->size};



    for(int row = 0; row <= A->rows; row++){
        for(int col = 0; col <= A->cols; col++){
            result.values[row] += read_matrix_index(A,row,col)*x->values[col];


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
    int col_result = 0;
    for(int row = 0; row <= A->rows; row++){
        buff = 0;
        if(col_result > C->cols) col_result = 0;
        for(int col = 0; col <= A->cols; col++){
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

    for(int row = 0; row <= A->rows; row++){
        for(int col = 0; col <= A->cols; col++){
            insert_matrix_index(B,col,row,read_matrix_index(A,row,col));



        }


    }



}




Vector copy_vector(Vector v1){
    Vector new_v = {(float*)malloc(sizeof(float)*v1.size),v1.size};


    //copy the elements
    for(int i = 0; i < v1.size; i++)
        new_v.values[i] = v1.values[i];

    return new_v;


}







Vector element_wise_mul(Vector v1, Vector v2){
    for(int i = 0; i < v1.size;i++)
        v1.values[i] *= v2.values[i];
    return v1;
}


float magnitude_vector(Vector v1){
    float magnitude = 0;
    for(int i = 0; i < v1.size; i++)
        magnitude += v1.values[i]*v1.values[i];

    return std::sqrt(magnitude);


}
Vector access_row(Matrix* A, int row){
    Vector v = {(float*)malloc(sizeof(float)*A->cols),A->cols};

    for(int i = 0; i < v.size; i++)
        v.values[i] = read_matrix_index(A,row,i);


    return v;




}
float max_element(Vector v1){
    float max = *v1.values;
    for(int i = 0; i < v1.size;i++)
        if(v1.values[i] > max) max = v1.values[i];
    return max;



}
