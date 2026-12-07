// ==================== Recurrent (RNN) kernels ====================

/**
 * Computes the pre-activation values (z) of one timestep:
 *   z[j] = bias[j] + sum_i input_t[i] * W_in[i * units + j]
 *                 + sum_h h_{t-1}[h] * W_rec[h * units + j]
 * `weights` holds the layer's [ W_in (featureSize x units) | W_rec (units x units) ]
 * blocks back to back, which is the same layout used by the CPU implementation.
 * `z_out` is written at `zOffset` so the caller can store the whole sequence in one buffer.
 */
__kernel void recurrent_step(
    __global const float* input,
    __global const float* weights,
    __global const float* biases,
    __global const float* hidden_states,
    __global float* z_out,
    const int featureSize,
    const int units,
    const int inputOffset,
    const int zOffset,
    const int previousHiddenOffset,
    const int hasPreviousHidden)
{
    int j = get_global_id(0);
    if (j >= units) return;

    float z = biases[j];

    for (int i = 0; i < featureSize; ++i) {
        z += input[inputOffset + i] * weights[i * units + j];
    }

    if (hasPreviousHidden) {
        int recurrentWeightOffset = featureSize * units;
        for (int h = 0; h < units; ++h) {
            z += hidden_states[previousHiddenOffset + h] * weights[recurrentWeightOffset + h * units + j];
        }
    }

    z_out[zOffset + j] = z;
}

/**
 * Builds delta_t for one timestep from the element-wise activation derivative.
 *
 * When `deltaIncludesDerivative` is set the future delta already went through the
 * activation derivative, so it is only scaled one more time and the direct upper
 * delta is added on top. Otherwise the future and upper deltas are summed first and
 * the derivative is applied to that total.
 */
__kernel void recurrent_delta(
    __global const float* derivative,
    __global const float* upper_delta,
    __global const float* future_delta,
    __global float* delta_out,
    const int units,
    const int hasUpperDelta,
    const int deltaIncludesDerivative)
{
    int j = get_global_id(0);
    if (j >= units) return;

    if (deltaIncludesDerivative) {
        delta_out[j] = (hasUpperDelta ? upper_delta[j] : 0.0f) + derivative[j] * future_delta[j];
    } else {
        float totalDelta = future_delta[j] + (hasUpperDelta ? upper_delta[j] : 0.0f);
        delta_out[j] = derivative[j] * totalDelta;
    }
}

/**
 * Softmax flavour of the delta computation. `probabilities` is the activation output
 * of the timestep (softmax probabilities) and `delta_vector` is either the future
 * delta (when it already includes the derivative) or the total delta of the timestep.
 * `dot_product` is the host-side reduction of probabilities . delta_vector, matching
 * the CPU `DSOFTMAX` helper.
 */
__kernel void recurrent_softmax_delta(
    __global const float* probabilities,
    __global const float* delta_vector,
    __global const float* upper_delta,
    __global float* delta_out,
    const int units,
    const float dot_product,
    const int hasUpperDelta,
    const int deltaIncludesDerivative)
{
    int j = get_global_id(0);
    if (j >= units) return;

    float softmaxDelta = probabilities[j] * (delta_vector[j] - dot_product);

    // In the "delta already includes the derivative" mode the direct upper delta is added
    // after the derivative has been applied to the future delta.
    delta_out[j] = softmaxDelta + ((deltaIncludesDerivative && hasUpperDelta) ? upper_delta[j] : 0.0f);
}

/**
 * Projects delta_t back onto the layer input and accumulates the input weight gradients:
 *   inputDelta[t][i]      = sum_j W_in[i * units + j] * delta_t[j]
 *   weightGrads[i*units+j] += input_t[i] * delta_t[j]
 */
__kernel void recurrent_input_gradient(
    __global const float* delta,
    __global const float* weights,
    __global const float* input,
    __global float* weight_grads,
    __global float* input_delta,
    const int featureSize,
    const int units,
    const int inputOffset)
{
    int i = get_global_id(0);
    if (i >= featureSize) return;

    float inputGradient = 0.0f;
    int weightRowOffset = i * units;
    float inputValue = input[inputOffset + i];

    for (int j = 0; j < units; ++j) {
        inputGradient += weights[weightRowOffset + j] * delta[j];
        weight_grads[weightRowOffset + j] += inputValue * delta[j];
    }

    input_delta[inputOffset + i] = inputGradient;
}

/**
 * Projects delta_t back through the recurrent weights and accumulates the recurrent
 * weight gradients and bias gradients:
 *   futureDelta[i]            = sum_j W_rec[i * units + j] * delta_t[j]
 *   weightGrads[offset+i*units+j] += h_{t-1}[i] * delta_t[j]
 *   biasGrads[i]              += delta_t[j]
 */
__kernel void recurrent_hidden_gradient(
    __global const float* delta,
    __global const float* weights,
    __global const float* hidden_states,
    __global float* weight_grads,
    __global float* bias_grads,
    __global float* future_delta,
    const int units,
    const int recurrentWeightOffset,
    const int previousHiddenOffset,
    const int hasPreviousHidden)
{
    int i = get_global_id(0);
    if (i >= units) return;

    float previousHiddenDelta = 0.0f;
    int weightRowOffset = recurrentWeightOffset + i * units;
    float previousHiddenValue = hasPreviousHidden ? hidden_states[previousHiddenOffset + i] : 0.0f;

    for (int j = 0; j < units; ++j) {
        previousHiddenDelta += weights[weightRowOffset + j] * delta[j];
        weight_grads[weightRowOffset + j] += previousHiddenValue * delta[j];
    }

    bias_grads[i] += delta[i];
    future_delta[i] = previousHiddenDelta;
}
