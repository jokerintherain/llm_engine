#include <iostream>
#include <stdlib.h>
#include <string>
#include "linear.h"
#include "llm.h"
#include "machine_learning.h"







int main(int argc, char* argv[]){
    std::cout << argv[1] << "\n";
    FILE* file_ptr = fopen(argv[1],"rb");
    Model_specifications model_data;

    if(file_ptr != NULL){

        fread(&model_data,sizeof(int),7,file_ptr);



        std::cout << "Model data:\n \tNumber of dimensions: " << model_data.dim_num << "\n\tNumber of hidden dimensions: " << model_data.hidden_dim_num << "\n\tNumber of layers: " << model_data.query_heads_num << "\n\tNumber of KV heads number: " << model_data.kv_heads_number << "\n\tVocab size: " << model_data.vocab_size << "\n\tContext size: " << model_data.context_size << "\n";


        Model_param model_weights;

        model_weights.embedding_matrix.rows = model_data.vocab_size;
        model_weights.embedding_matrix.cols = model_data.dim_num;



        //initialize the embedding matrix
        model_weights.embedding_matrix.values = (float*)malloc(model_data.vocab_size*model_data.dim_num*sizeof(float));


        int rows = model_data.vocab_size;
        int cols = model_data.dim_num;

        int embeddings_read = fread(model_weights.embedding_matrix.values,sizeof(float),rows*cols,file_ptr);



        int norm_weights_reads;



        // initialize norm matricies

        for(int i = 0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].attention_norm_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num);
            model_weights.transformer_block[i].attention_norm_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].attention_norm_matrix.cols = 1;

            norm_weights_reads = fread(model_weights.transformer_block[i].attention_norm_matrix.values,sizeof(float),model_data.dim_num,file_ptr);


        }

        int query_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].multi_head_attention_matrix.query_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num*model_data.dim_num);
            model_weights.transformer_block[i].multi_head_attention_matrix.query_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].multi_head_attention_matrix.query_matrix.cols = model_data.dim_num;

            query_matrix_reads = fread(model_weights.transformer_block[i].multi_head_attention_matrix.query_matrix.values,sizeof(float),model_data.dim_num*model_data.dim_num,file_ptr);


        }



        int key_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].multi_head_attention_matrix.key_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num*model_data.dim_num);
            model_weights.transformer_block[i].multi_head_attention_matrix.key_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].multi_head_attention_matrix.key_matrix.cols = model_data.dim_num;

            key_matrix_reads = fread(model_weights.transformer_block[i].multi_head_attention_matrix.key_matrix.values,sizeof(float),model_data.dim_num*model_data.dim_num,file_ptr);


        }

        int value_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].multi_head_attention_matrix.value_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num*model_data.dim_num);
            model_weights.transformer_block[i].multi_head_attention_matrix.value_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].multi_head_attention_matrix.value_matrix.cols = model_data.dim_num;

            value_matrix_reads = fread(model_weights.transformer_block[i].multi_head_attention_matrix.value_matrix.values,sizeof(float),model_data.dim_num*model_data.dim_num,file_ptr);


        }
        int output_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].output_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num*model_data.dim_num);
            model_weights.transformer_block[i].output_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].output_matrix.cols = model_data.dim_num;

            output_matrix_reads = fread(model_weights.transformer_block[i].output_matrix.values,sizeof(float),model_data.dim_num*model_data.dim_num,file_ptr);


        }



        int ff_norm_matrix_reads;

        for(int i = 0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].ff_net.ffn_norm_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num);
            model_weights.transformer_block[i].ff_net.ffn_norm_matrix.rows = model_data.dim_num;
            model_weights.transformer_block[i].ff_net.ffn_norm_matrix.cols = 1;
            ff_norm_matrix_reads = fread(model_weights.transformer_block[i].ff_net.ffn_norm_matrix.values,sizeof(float),model_data.dim_num,file_ptr);


        }


        int w1_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].ff_net.weight_matrix[0].values = (float*)malloc(sizeof(float)*model_data.hidden_dim_num*model_data.dim_num);
            model_weights.transformer_block[i].ff_net.weight_matrix[0].rows = model_data.hidden_dim_num;
            model_weights.transformer_block[i].ff_net.weight_matrix[0].cols = model_data.dim_num;

            w1_matrix_reads = fread(model_weights.transformer_block[i].ff_net.weight_matrix[0].values,sizeof(float),model_data.hidden_dim_num*model_data.dim_num,file_ptr);
        }


        int w2_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].ff_net.weight_matrix[1].values = (float*)malloc(sizeof(float)*model_data.hidden_dim_num*model_data.dim_num);
            model_weights.transformer_block[i].ff_net.weight_matrix[1].rows = model_data.dim_num;
            model_weights.transformer_block[i].ff_net.weight_matrix[1].cols = model_data.hidden_dim_num;

            w2_matrix_reads = fread(model_weights.transformer_block[i].ff_net.weight_matrix[1].values,sizeof(float),model_data.hidden_dim_num*model_data.dim_num,file_ptr);
        }

        int w3_matrix_reads;
        for(int i =0; i < model_data.layers_num;i++){
            model_weights.transformer_block[i].ff_net.weight_matrix[2].values = (float*)malloc(sizeof(float)*model_data.hidden_dim_num*model_data.dim_num);
            model_weights.transformer_block[i].ff_net.weight_matrix[2].rows = model_data.hidden_dim_num;
            model_weights.transformer_block[i].ff_net.weight_matrix[2].cols = model_data.dim_num;

            w3_matrix_reads = fread(model_weights.transformer_block[i].ff_net.weight_matrix[2].values,sizeof(float),model_data.hidden_dim_num*model_data.dim_num,file_ptr);
        }



        int final_norm_reads;

        model_weights.final_norm_matrix.values = (float*)malloc(sizeof(float)*model_data.dim_num);
        model_weights.final_norm_matrix.rows = model_data.dim_num;
        model_weights.final_norm_matrix.cols = 1;
        final_norm_reads = fread(model_weights.final_norm_matrix.values,sizeof(float),model_data.dim_num,file_ptr);
        int freq_cos_matrix_reads;
        model_weights.freqs_cos_matrix.values = (float*)malloc(sizeof(float)*model_data.context_size*24);
        model_weights.freqs_cos_matrix.rows = model_data.context_size;
        model_weights.freqs_cos_matrix.cols = 24;
        freq_cos_matrix_reads = fread(model_weights.freqs_cos_matrix.values,sizeof(float),model_data.context_size*24,file_ptr);

        int freq_sin_matrix_reads;

        model_weights.freqs_sin_matrix.values = (float*)malloc(sizeof(float)*model_data.context_size*24);
        model_weights.freqs_sin_matrix.rows = model_data.context_size;
        model_weights.freqs_sin_matrix.cols = 24;
        freq_sin_matrix_reads = fread(model_weights.freqs_sin_matrix.values,sizeof(float),model_data.context_size*24,file_ptr);



        std::cout << "Embedding matrix: " << embeddings_read << "read sucessfully\n";
        std::cout << "Normalization matrix: " << norm_weights_reads*model_data.layers_num<< " read successfully" << "\n";
        std::cout << "Query matrix: " << query_matrix_reads*model_data.layers_num<< " read successfully" << "\n";
        std::cout << "Key matrix: " << key_matrix_reads<< " read successfully" << "\n";
        std::cout << "Value matrix: " << value_matrix_reads*model_data.layers_num << " read successfully" << "\n";
        std::cout << "Output matrix: " << output_matrix_reads*model_data.layers_num << " read successfully" << "\n";
        std::cout << "FFN normalization: " << final_norm_reads << " read successfully\n";
        std::cout << "W1 matrix: " << w1_matrix_reads << " read successfully\n";
        std::cout << "W2 matrix: " << w2_matrix_reads << " read successfully\n";
        std::cout << "W3 matrix: " << w3_matrix_reads << " read successfully\n";

        std::cout << "Freqs cos: " << freq_cos_matrix_reads << " read successfully\n";
        std::cout << "Freqs sin: " << freq_sin_matrix_reads << " read successfully\n";







        Vector activation_vector;
        int token_id = 5;
        activation_vector = access_row(&model_weights.embedding_matrix,token_id);





        //cast the matrix norm into a vector
        Vector norm_vector = {
            model_weights.transformer_block[0].attention_norm_matrix.values
            ,model_data.dim_num

        };

        //attention norm
        activation_vector = rms_norm(activation_vector,norm_vector);



        Vector query_vector = transform_vector(&model_weights.transformer_block[0].multi_head_attention_matrix.query_matrix,activation_vector);
        Vector key_vector = transform_vector(&model_weights.transformer_block[0].multi_head_attention_matrix.key_matrix,activation_vector);

        Vector value_vector = transform_vector(&model_weights.transformer_block[0].multi_head_attention_matrix.value_matrix,activation_vector);



        for(int i = 0; i < activation_vector.size; i++){
            std::cout << "query: " << query_vector.values[i] << "\n";
            std::cout << "key: " << key_vector.values[i] << "\n";
            std::cout << "value: " << value_vector.values[i] << "\n";

        }

        int token_pos = 2; // random
        int heads_num = model_data.query_heads_num;
        Vector rope_vector_query = rope(query_vector,&model_weights.freqs_sin_matrix,&model_weights.freqs_cos_matrix,token_pos,heads_num,model_data.dim_num/heads_num);

        for(int i = 0; i < rope_vector_query.size;i++)
            std::cout << "rope: " << rope_vector_query.values[i] << ", ";



        //initalize tokernizer

        Tokenizer tokenizer;
        tokenizer.file_name = "tokenizer.bin";


        tokenizer.initialize_tokenizer(&model_data,"tokenizer.bin");
        for(int i = 259; i < 300; i++){

            std::cout << "id: " << i << " score: " << tokenizer.scores[i] << " token length: " << tokenizer.lengths[i] << " token: " << tokenizer.tokens[i] << "\n";
        }

        std::cout << " ' t' has id of: " << tokenizer.vocab_look_up(" t") << "\n";
        std::cout << " 'er' has id of: " << tokenizer.vocab_look_up("er") << "\n";
        std::cout << " ' the' has id of: " << tokenizer.vocab_look_up(" the") << "\n";
        std::cout << " 'ing' has id of: " << tokenizer.vocab_look_up("ing") << "\n";




        int token_count;
        int* token_ids = tokenizer.tokenization("hello, world!",13,&token_count);
        std::cout << "Token count is: " << token_count << "\n";
        for(int i = 0; i < token_count; i++)
            std::cout << "token: " << tokenizer.tokens[token_ids[i]] << " id: " << token_ids[i] << "\n";


        }


    return 0;
}
