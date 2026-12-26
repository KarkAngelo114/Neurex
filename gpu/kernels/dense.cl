typedef __global const float* floatBuffer_ptr;
typedef __global float* mutableBuffer_ptr;

__kernel void matmul(
    __global const float* input,
    __global const float* weights,
    __global const float* biases,
    __global float* output_tensor_template,
    const int inputSize,
    const int outputSize)
{
    int j = get_global_id(0);
    
    if (j >= outputSize) return;

    float acc = biases[j];

    for (int i = 0; i < inputSize; ++i) {
        acc += input[i] * weights[i * outputSize + j];
    }

    output_tensor_template[j] = acc;
}

__kernel void delta_matmul(
    __global const float* delta,
    __global const float* weights,
    __global float* output,
    const int inputSize,
    const int outputSize)
{
    int i = get_global_id(0);
    if (i >= inputSize) return;

    float sum = 0.0f;
    int offset = i * outputSize;
    for (int j = 0; j < outputSize; ++j) {
        sum += weights[offset + j] * delta[j];
    }
    output[i] = sum;
}

__kernel void batchedMatMul(
    floatBuffer_ptr X_term,
    floatBuffer_ptr W_term,
    floatBuffer_ptr B_term,
    mutableBuffer_ptr output,
    const int batchSize,
    const int inputSize,
    const int outputSize
) {
    int batch = get_global_id(0);
    int j = get_global_id(1);

    if (batch >= batchSize || j >= outputSize) return;

    float sum = B_term[j];
    int inputOffset = batch * inputSize;

    for (int i = 0; i < inputSize; ++i) {
        sum += X_term[inputOffset + i] * W_term[i * outputSize + j];
    }

    output[batch * outputSize + j] = sum;
}

// Projects every timestep of a delta sequence through the weights in one launch.
// deltas: [batchSize, outputSize], weights: [inputSize, outputSize], output: [batchSize, inputSize]
__kernel void batchedDeltaMatMul(
    floatBuffer_ptr deltas,
    floatBuffer_ptr W_term,
    mutableBuffer_ptr output,
    const int batchSize,
    const int inputSize,
    const int outputSize
) {
    int batch = get_global_id(0);
    int i = get_global_id(1);

    if (batch >= batchSize || i >= inputSize) return;

    float sum = 0.0f;
    int weightOffset = i * outputSize;
    int deltaOffset = batch * outputSize;

    for (int j = 0; j < outputSize; ++j) {
        sum += W_term[weightOffset + j] * deltas[deltaOffset + j];
    }

    output[batch * inputSize + i] = sum;
}