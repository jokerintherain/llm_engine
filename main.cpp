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
            model_weights.transformer_block[i].ff_net.weight_matrix[1].rows = model_data.dim_num ;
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










        // intialize runtime_State

        Runtime_state runtime_state;
        runtime_state.initialize_runtime(&model_data);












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



        int head_size = model_data.dim_num / model_data.query_heads_num;



        //embedding part
        runtime_state.activation_vector = access_row(&model_weights.embedding_matrix, token_ids[current_token]);
        runtime_state.activation_vector_residual = access_row(&model_weights.embedding_matrix, token_ids[current_token]); // save activation vector for residual







        //loop through tokens
        for(int i = 0; i < token_count;i++){
            //transformer processing
            for(int transformer_num = 0; transformer_num < model_data.layers; transformer_num++){
                //config variables
                int current_token = runtime_state.token_num;











                Vector norm_vector = {
                    model_weights.transformer_block[transformer_num].attention_norm_matrix.values
                    ,model_data.dim_num

                };





                runtime_state.activation_vector = rms_norm(runtime_state.activation_vector,norm_vector);


                Vector activation_vector = {
                    runtime_state.activation_vector.values,
                    runtime_state.activation_vector.size
                };


                Vector attention_vector = {
                    runtime_state.attention_vector.values,
                    runtime_state.attention_vector.size
                };




                Vector query_vector = transform_vector(&model_weights.transformer_block[transformer_num].multi_head_attention_matrix.query_matrix,activation_vector);
                Vector key_vector = transform_vector(&model_weights.transformer_block[transformer_num].multi_head_attention_matrix.key_matrix,activation_vector);
                Vector value_vector = transform_vector(&model_weights.transformer_block[transformer_num].multi_head_attention_matrix.value_matrix,activation_vector);
                Vector rope_query = rope(query_vector,&model_weights.freqs_sin_matrix,&model_weights.freqs_cos_matrix,runtime_state.token_num,model_data.query_heads_num,head_size);
                Vector rope_key = rope(key_vector,&model_weights.freqs_sin_matrix,&model_weights.freqs_cos_matrix,runtime_state.token_num,model_data.query_heads_num,head_size);


                //push to kv cache
                for(int i = 0; i < model_data.dim_num;i++){
                    int index = current_token * model_data.dim_num + i
                    runtime_state.key_cache[transformer_num].values[index] = rope_key.values[i];
                    runtime_state.value_cache[transformer_num].values[index] = value_vector.values[i];

                }



                // declare some buffers
                Vector query_head = {
                    (float*)malloc(head_size * sizeof(float)),
                    head_size
                };
                Vector cached_key = {
                    (float*)malloc(head_size * sizeof(float)),
                    head_size

                };

                // make a softmax vector pointg to the attention score array
                Vector soft_max_attention_vector = {
                    runtime_state.attention_scores,
                    current_token + 1


                };


                Vector cached_value = {
                    (float*)malloc(head_size * sizeof(float)),
                    head_size


                };

                Vector attention_output = {
                    (float*)malloc(head_size * sizeof(float)),
                    head_size

                };


                //attention block processing
                for(int head = 0; head < model_data.query_heads_num; head++){

                    //update the query head

                    for(int i = 0; i < head_size;i++){

                        query_head.values[i] = rope_query.values[head * head_size + i];

                    }







                    //extracting cached key
                    //select token
                    for(int token_pos = 0; token_pos <= runtime_state.token_num; token_pos++){


                        //populate the cache vector buff
                        for(int i = 0; i < head_size; i++){
                            int index = model_data.dim_num * token_pos + head * head_size + i;


                            cached_key.values[i] = runtime_state.key_cache[transformer_num].values[index];


                        }

                        // calcualte attention scores

                        float attention_score = dot_product(query_head,cached_key) / std::sqrt(head_size);


                        // populate the softmax vector, updates attention scores concurrently
                        soft_max_attention_vector.values[token_pos] = attention_score;



                    }

                    //apply softmax


                    softmax_vector(soft_max_attention_vector);


                    //cacluate weighted sum




                    // first must reset the output attention
                    for(int i = 0; i < head_size; i++)
                        attention_output.values[i] = 0.0f;



                    for(int token_pos = 0; token_pos <= runtime_state.token_num; token_pos++){
                        //populate the cached value vector
                        for(int i = 0; i < head_size; i++){
                            int index = token_pos * model_data.dim_num + head * head_size + i;
                            cached_value.values[i] = runtime_state.value_cache[transformer_num].values[index];



                        }

                        //scale the vectors
                        float attention_scaler = runtime_state.attention_scores[token_pos];
                        cached_value = scale_vector(cached_value,attention_scaler);

                        attention_output = add_vectors(attention_output,cached_value);




                    }

                    // save the results to runtime attention output

                    for(int i = 0; i < head_size; i++){
                        int index = head * head_size + i;

                        runtime_state.attention_output_vector.values[index] = attention_output.values[i];



                    }





                }

                // output matrix

                Vector projected_attention = transform_vector(
                    &model_weights.transformer_block[transformer_num].output_matrix,
                    runtime_state.attention_output_vector

                );


                // add residual
                projected_attention = add_vectors(projected_attention,runtime_state.activation_vector_residual);


                //save projected attention in ffn reisudal

                for(int i = 0; i < model_data.dim_num; i++)
                    runtime_state.ffn_activation_residual.values[i] = projected_attention.values[i];



                //cast the ffn norm matrix to vector

                Vector ffn_norm_vec = {
                    model_weights.transformer_block[transformer_num].ff_net.ffn_norm_matrix.values,
                    model_data.dim_num

                };

                projected_attention = rms_norm(projected_attention,ffn_norm_vec);

                Vector w1_vec = transform_vector(&model_weights.transformer_block[transformer_num].ff_net.weight_matrix[0],projected_attention);
                Vector w3_vec = transform_vector(&model_weights.transformer_block[transformer_num].ff_net.weight_matrix[2],projected_attention);

                w1_vec = silu_function(w1_vec);

                w1_vec = element_wise_mul(w1_vec,w3_vec);

                Vector w2_vec = transform_vector(&model_weights.transformer_block[transformer_num].ff_net.weight_matrix[1],w2_vec);




                w2_vec = add_vectors(w2_vec,runtime_state.ffn_activation_residual);

                runtime_state.activation_vector = w2_vec; // save the final output vec




            } // end of transformer blocks





            //cast final norm matrix to a vec
            Vector final_norm_vec = {
                model_weights.final_norm_matrix.values,
                model_data.dim_num
            };


            runtime_state.activation_vector = rms_norm(
                runtime_state.activation_vector,
                final_norm_vec
            );


            //output classifer
            Vector logits_vec = transform_vector(
                &model_weights.embedding_matrix,
                runtime_State.activation_vector
            );



            //aply softmax
            softmax_vector(logits_vec);



            //simple greedy decoder for testing
            int next_token = 0;

            for(int i = 1; i < model_data.vocab_size;i++){
                if(logits_vec.values[i] > logits_vec.values[next_token])
                    next_token = i;

            }

            std::cout << "next token: " << tokenizer.tokens[next_token];


            //increment token num

            runtime_state.token_num++;







        }







    }

    return 0;
}
