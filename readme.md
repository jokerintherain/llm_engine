# llm engine

a simple llm inference engine written from scratch in c++. the goal of this project is to understand how llms work at a mathematical and computational level without relying on existing ml frameworks.

## v1 - cpu inference

the first version supports karpathy's stories15m model and implements the entire transformer forward pass using a custom linear algebra library.

- bpe tokenization
- multi-head self-attention
- rotary positional embeddings (rope)
- kv caching
- rms normalization
- swiglu feed-forward network
- greedy decoding

## build and run

```bash
g++ -O3 -march=native main.cpp linear.cpp machine_learning.cpp -o inference
./inference stories15M.bin
```

requires `stories15M.bin` and `tokenizer.bin` from [llama2.c](https://github.com/karpathy/llama2.c).

## what's next?

for v2, the plan is to move the linear algebra library to cuda and restructure the inference engine to take advantage of gpu parallelism.

## references

- [karpathy's llama2.c](https://github.com/karpathy/llama2.c)
