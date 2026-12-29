#ifndef LLM_H
#define LL_H
#include <cmath>
#include <cstring>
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
    int token_num;

    Matrix embedded_vectors;



} Runtime_state;




typedef struct{
    char* file_name;
    int max_token_length;
    int vocab_size;
    float* scores;
    int* lengths;
    char** tokens;







    void initialize_tokenizer(Model_specifications* model_data,const char* file_name_1){



        FILE* file_ptr = fopen(file_name_1,"rb");
        fread(&max_token_length,sizeof(int),1,file_ptr);
        vocab_size = model_data->vocab_size;
        scores = (float*)malloc(sizeof(float)*model_data->vocab_size);
        lengths = (int*)malloc(sizeof(int)*model_data->vocab_size);
        tokens = (char**)malloc(sizeof(char*)*model_data->vocab_size);





        for(int i = 0; i < model_data->vocab_size;i++){

            fread(scores+i,sizeof(float),1,file_ptr);
            fread(lengths+i,sizeof(int),1,file_ptr);
            tokens[i] = (char*)malloc(sizeof(char)*lengths[i] + 1);

            fread(tokens[i],sizeof(char),lengths[i],file_ptr);
            tokens[i][lengths[i]] = '\0'; // add null character
        }
        fclose(file_ptr);


    }

    int vocab_look_up(const char* token){
        int token_id = -1;
        for(int i = 0; i < vocab_size;i++ ){

            if(strcmp(token,tokens[i]) == 0){
                token_id = i;
                break;
            }

        }

        return token_id;
    }



} Tokenizer;







#endif
