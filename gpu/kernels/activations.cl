// linear
__kernel void linear_op(
    __global const float* input,
    __global float* output,
    const int inputSize
) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    // write to output buffer
    output[i] = input[i];
}

// relu
__kernel void relu_op(
    __global const float* input, 
    __global float* output,
    const int inputSize
) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    output[i] = input[i] > 0.0f ? input[i] : 0.0f;
}


// sigmoid
__kernel void sigmoid_op(
    __global const float* input, 
    __global float* output, 
    const int inputSize
) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    output[i] = 1.0f / (1.0f + exp(-input[i]));
}

// tanh
__kernel void tanh_op(
    __global const float* input, 
    __global float* output, 
    const int inputSize
) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    output[i] = tanh(input[i]);
}

// softmax
__kernel void softmax_op(
    __global const float* input, 
    __global float* output, 
    const float maxVal, 
    const float sum, 
    const int inputSize
) {
    
    int i = get_global_id(0);

    if (i >= inputSize) return;

    output[i] = exp(input[i] - maxVal) / sum;
}

//====================== derivatives ==============================//
__kernel void drelu(__global const float* input, __global float* output, const int inputSize) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    output[i] = input[i] > 0.0f ? 1.0f : 0.0f;
}

__kernel void dsigmoid(__global const float* input, __global float* output, const int inputSize) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    float sigmoidOutput = 1.0f / (1.0f + exp(-input[i]));
    output[i] = sigmoidOutput * (1.0f - sigmoidOutput);

}

__kernel void dtanh(__global const float* input, __global float* output, const int inputSize) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    float tanhOutput = tanh(input[i]);

    output[i] = 1.0f - (tanhOutput * tanhOutput);
}

__kernel void dlinear(
    __global const float* input,
    __global float* output,
    const int inputSize
) {
    int i = get_global_id(0);

    if (i >= inputSize) return;

    // write to output buffer
    output[i] = 1.0f;
}

__kernel void dsoftmax(
    __global const float* probabilities,
    __global const float* delta,
    __global float* output,
    const float dotProduct_val,
    const int size
) {

    int i = get_global_id(0);

    if (i >= size) return;

    output[i] = probabilities[i] * (delta[i] - dotProduct_val);

}

// Softmax backward over a full sequence. One work item per row computes that row's dot product.
// probabilities and deltas: [batchSize, units], dotProducts: [batchSize]
__kernel void batchedSoftmaxDot(
    __global const float* probabilities,
    __global const float* deltas,
    __global float* dotProducts,
    const int units
) {
    int batch = get_global_id(0);
    int offset = batch * units;

    float dotValue = 0.0f;
    for (int i = 0; i < units; ++i) {
        dotValue += probabilities[offset + i] * deltas[offset + i];
    }

    dotProducts[batch] = dotValue;
}

// Softmax derivative over a full sequence, using the precomputed row dot products.
// global size is (batchSize, units)
__kernel void batchedDSoftmax(
    __global const float* probabilities,
    __global const float* deltas,
    __global const float* dotProducts,
    __global float* output,
    const int units
) {
    int batch = get_global_id(0);
    int i = get_global_id(1);

    if (i >= units) return;

    int offset = batch * units + i;
    output[offset] = probabilities[offset] * (deltas[offset] - dotProducts[batch]);
}