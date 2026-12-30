#ifndef LLM_H
#define LLM_H
#include <cmath>
#include <cstring>
#include "linear.h"



#define NEGATIVE_INF -1e20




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

    Vector activation_vector;
    Vector activation_vector_residual;
    Vector attention_output_vector;
    Vector ffn_activation_residual;

    Matrix key_cache[6];
    Matrix value_cache[6];


    float* attention_scores;


    void initialize_runtime(Model_specifications* model_data){

        token_num = 0;
        activation_vector = {(float*)malloc(sizeof(float)*model_data->dim_num),model_data->dim_num};

        activation_vector_residual = {
            (float*)malloc(model_data->dim_num * sizeof(float)),
            model_data->dim_num

        };
        attention_output_vector = {(float*)calloc(model_data->dim_num,sizeof(float)),model_data->dim_num};

        ffn_activation_residual = {(float*)malloc(model_data->dim_num * sizeof(float)), model_data->dim_num};

        for(int i = 0; i < 6; i++){
            key_cache[i] = {(float*)malloc(sizeof(float)*model_data->dim_num*model_data->context_size),model_data->context_size,model_data->dim_num};


        }

        for(int i = 0; i < 6; i++){
            value_cache[i] = {(float*)malloc(sizeof(float)*model_data->dim_num*model_data->context_size),model_data->context_size,model_data->dim_num};

        }

        attention_scores = (float*)malloc(sizeof(float)*model_data->context_size);

    }





} Runtime_state;




typedef struct{
    const char* file_name;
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

    int* tokenization(const char* prompt, int prompt_length, int* token_count, int context_size){

        int* token_id = (int*)malloc(sizeof(int)*context_size);
        char token_buff[2] = "";
        for(int i = 0; i < prompt_length;i++){
            token_buff[0] = prompt[i];
            token_id[i] = vocab_look_up(token_buff);

        }

        int token_id_1;
        int token_id_2;
        int token_id_result;
        std::string buff;


        float highest_score = NEGATIVE_INF;
        int highest_index;
        int highest_token_id;
        bool valid_merge;
        *token_count = prompt_length;

        do{
            valid_merge = false;
            highest_score = NEGATIVE_INF;
            for(int i = 0; i < *token_count-1; i++){
                token_id_1 = token_id[i];
                token_id_2 = token_id[i + 1];
                buff = std::string(tokens[token_id_1]) + std::string(tokens[token_id_2]);
                token_id_result = vocab_look_up(buff.c_str());

                //check for invalid merges
                if(token_id_result == -1)
                    continue;


                if(scores[token_id_result] > highest_score){
                    highest_score = scores[token_id_result];
                    highest_index = i;
                    highest_token_id = token_id_result;
                    valid_merge = true;
                }

                std::cout << "Token id: " << token_id_result <<   "for merging token " << token_id[i] <<" and " << token_id[i+1] << " is: " << scores[token_id_result] << "\n";

                std::cout << "resulting token: " << tokens[token_id_result] << "\n";



            }

            //shift proceeding elements to the left

            //check for valid merge
            if(valid_merge){



                std::cout << "highrst score: " << highest_score << "and new token is: " << tokens[highest_token_id] << "\n";
                token_id[highest_index] = highest_token_id;
                for(int i = highest_index + 1; i < *token_count - 1;i++){
                    token_id[i] = token_id[i + 1];

                }
                (*token_count)--;

            }

        }while(valid_merge);




        return token_id;

    }

} Tokenizer;







#endif
