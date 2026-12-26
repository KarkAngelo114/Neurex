__kernel void accumulateWeightsAndBiasGradsDense (
    __global const float* activations,
    __global const float* deltas,
    __global float* weightGrads,
    __global float* biasGrads,
    const int inputSize,
    const int outputSize
) {

    int i = get_global_id(0); // input size
    int j = get_global_id(1); // output size

    if (i < inputSize && j < outputSize) {
        float input = activations[i];
        int offset = i * outputSize;
        weightGrads[offset + j] += input * deltas[j];
        if (i == 0) {
            biasGrads[j] += deltas[j];
        }
    }

}

// Adds the gradients of every timestep into the shared weight and bias gradient buffers.
// inputs: [batchSize, inputSize], deltas: [batchSize, outputSize]
__kernel void accumulateWeightsAndBiasGradsDenseBatched (
    __global const float* inputs,
    __global const float* deltas,
    __global float* weightGrads,
    __global float* biasGrads,
    const int batchSize,
    const int inputSize,
    const int outputSize
) {
    int i = get_global_id(0); // input size
    int j = get_global_id(1); // output size

    if (i >= inputSize || j >= outputSize) return;

    float weightSum = 0.0f;
    for (int t = 0; t < batchSize; ++t) {
        weightSum += inputs[t * inputSize + i] * deltas[t * outputSize + j];
    }
    weightGrads[i * outputSize + j] += weightSum;

    // bias gradient is written once per output unit by the i == 0 work item
    if (i == 0) {
        float biasSum = 0.0f;
        for (int t = 0; t < batchSize; ++t) {
            biasSum += deltas[t * outputSize + j];
        }
        biasGrads[j] += biasSum;
    }
}