#include <iostream>
#include "linear.h"



Vector rms_norm(Vector v1, Vector v2){
    float norm_factor = (1/std::sqrt((1e-5 + magnitude_vector(activation_vector)/model_data.dim_num)));

    v1 = scale_vector(v1,norm_factor);




    v1 = element_wise_mul(v1,v2);
    return v1;
}



void softmax_vector(v1){
    float sum = 0;


    float max = max_element(v1);
    for(int i = 0; i < v1.size; i++){
        v1.values[i] = std::exp(v1.values[i] - max);

        sum += v1.values[i];

    }
    for(int i = 0; i < v1.size;i++){
        v1.values[i] /= sum;
    }







}
float sigmoid_function(float x){

    return 1/(1+std::exp(-x));

}


Vector silu_function(Vector v1){
    for(int i = 0; i < v1.size;i++){
        v1.values[i] *= sigmoid_function(v1.values[i]);


    }


    return v1;

}



Vector rope(Vector v1, Matrix* sin_matrix, Matrix* cos_matrix,
            int token_pos, int heads_num, int head_size) {

    Vector sin_vec = access_row(sin_matrix, token_pos + 1);
    Vector cos_vec = access_row(cos_matrix, token_pos + 1);

    float original_v1;
    float original_v2;

    for (int i = 0; i < v1.size - 1; i += 2) {

        int j = (i / 2) % (head_size / 2);

        original_v1 = v1.values[i];
        original_v2 = v1.values[i + 1];

        v1.values[i] = cos_vec.values[j] * original_v1
        - sin_vec.values[j] * original_v2;

        v1.values[i + 1] = sin_vec.values[j] * original_v1
        + cos_vec.values[j] * original_v2;
    }

    return v1;
            }

