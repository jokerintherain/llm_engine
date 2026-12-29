#ifndef MACHINE_LEARNING_H
#define MACHINE_LEARNING_H
#include "linear.h"


Vector rms_norm(Vector v1, Vector v2);
void softmax_vector(Vector v1);
float sigmoid_function(float x);
Vector silu_function(Vector v1);
Vector rope(Vector v1, Matrix* sin_matrix, Matrix* cos_matrix, int token_pos, int heads_num, int head_size);


#endif
