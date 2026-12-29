#ifndef LLM_H
#define LL_H
#include "linear.h"
typedef struct{
    Matrix query_matrix;
    Matrix key_matrix;
    Matrix value_matrix;




} Self_Attention;


typedef struct{
    int dim_num;
    int hidden_dim_num;
    int layers_num;
    int query_heads_num;

    int kv_heads_number;
    int vocab_size;
    int context_size;

    bool shared_classifier;

} Model_specifications;



typedef struct{
    Matrix ffn_norm_matrix;
    Matrix weight_matrix[3];

} FF_Network;
typedef struct{
    Matrix attention_norm_matrix;
    Self_Attention multi_head_attention_matrix;
    Matrix output_matrix;
    FF_Network ff_net;



} Transformer_block;

typedef struct{
    Matrix embedding_matrix;
    Transformer_block transformer_block[6];
    Matrix final_norm_matrix;
    Matrix freqs_cos_matrix;
    Matrix freqs_sin_matrix;
} Model_param;



typedef struct{




} Runtime_state;


#endif
