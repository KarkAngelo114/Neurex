const { unpackQKVO, transpose2D, concatenateFloat32Array } = require("../../../utils/utils");

const Relu = (arr) => {
   const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        output[i] = Math.max(arr[i], 0);
    }

    return output;
};

const Sigmoid = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        output[i] = 1 / (1 + Math.exp(-arr[i]));
    }

    return output;
};

const Tanh = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        output[i] = Math.tanh(arr[i]);
    }

    return output;
};

const Softmax = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    const maxVal = Math.max(...arr);
    let sum = 0;

    for (let i = 0; i < output.length; i++) {
        output[i] = Math.exp(arr[i] - maxVal);
        sum += output[i];
    }

    for (let i = 0; i < output.length; i++) {
        output[i] /= sum;
    }

    return output;
};

const Linear = (arr) => arr;

const DLinear = (arr) => {
    const output = new Float32Array(arr.length);
    output.fill(1);
    return output;
};

const DReLu = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        output[i] = arr[i] > 0 ? 1 : 0;
    }

    return output;
};

const DSigmoid = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        const s = 1 / (1 + Math.exp(-arr[i]));
        output[i] = s * (1 - s);
    }
    
    return output;
};

const DTanh = (arr) => {
    const output = new Float32Array(arr.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        const t = Math.tanh(arr[i]);
        output[i] = 1 - t * t;
    }

    return output;
};

const DSoftmax = (arr1, arr2) => {
    const output = new Float32Array(arr1.length).fill(0);

    let dot_product = 0;
    for (let i = 0; i < arr1.length; i++) {
        dot_product += arr2[i] * arr1[i];
    }

    for (let i = 0; i < arr1.length; i++) {
        output[i] = arr1[i] * (arr2[i] - dot_product);
    }

    return output;
};

const element_wise_mul = (arr1, arr2) => {
    const output = new Float32Array(arr1.length).fill(0);

    for (let i = 0; i < arr1.length; i++) {
        output[i] = arr1[i] * arr2[i];
    }

    return output;
};

const scaleDiff = (arr1, arr2, arr3) => {
    let output = new Float32Array(arr1.length);
    const scale = 2.0 / output.length;

    for (let i = 0; i < output.length; i++) {
        output[i] = (arr1[i] - arr2[i]) * arr3[i] * scale;
    }

    return output;
};

const element_wise_sub = (arr1, arr2) => {
    const output = new Float32Array(arr1.length).fill(0);

    for (let i = 0; i < output.length; i++) {
        output[i] = arr1[i] - arr2[i];
    }

    return output;
};

const element_wise_add = (arr1, arr2) => {
    const output = new Float32Array(arr1.length);

    for (let i = 0; i < arr1.length; i++) {
        output[i] = arr1[i] + arr2[i];
    }

    return output;
}

const getEmbeddings = (tokenVector, embeddingDim, lookup) => {

    const output = new Float32Array(tokenVector.length * embeddingDim);

    // helper function
    const getRow = (tokenID) => {
        const start = tokenID * embeddingDim;

        return lookup.subarray(start, start + embeddingDim);
    }

    const sequence_length = tokenVector.length;

    for (let i = 0; i < sequence_length; i++) {
        const row = getRow(tokenVector[i]);

        output.set(row, i * embeddingDim);
    }

    return output;
}

const returnEmbeddings = (activation_outputs, delta, weightGrads, dim) => {
    
    const embeddingDim = dim;
    
    for (let i = 0; i < activation_outputs.length; i++) {
        const tokenId = activation_outputs[i];
    
        if (tokenId === 0) continue;  // skip whos IDs are reserved index which is 0s <PAD>
    
        const gradOffset = tokenId * embeddingDim;
        const deltaOffset = i * embeddingDim;
    
        for (let d = 0; d < embeddingDim; d++) {
            weightGrads[gradOffset + d] += delta[deltaOffset + d];
        }
    }
    
    return weightGrads;
}

const MatMul = (input, inputSize, outputSize, weights, biases) => {

    const output = new Float32Array(outputSize);

    output.set(biases);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = input[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const weightRow = weights.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * weightRow[j];
        }
    }

    return output;
};

const DenseForward = (input, weightShape, activationFuncType, weights, biases) => {
    const [inputSize, outputSize] = weightShape;
    // this function must be translated to C++ too for bulk operation. This function returns an object which is the z_values and the activated_output
    // For GPU branch, this must be implemented in kernel level so that one native call, two process in one go before moving the next layer type.
    
    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(outputSize);

    output.set(biases);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = input[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const weightRow = weights.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * weightRow[j];
        }
    }

    return {
        z_values: output,
        activated_output: activationFunction[activationFuncType](output)
    };
}

const DeltaMatMul = (delta, inputSize, outputSize, weights) => {
    const prevDelta = new Float32Array(inputSize);

    for (let i = 0; i < inputSize; i++) {
        const start = i * outputSize;
        const end = start + outputSize;

        const weight = weights.subarray(start, end);
        let sum = 0;

        for (let j = 0; j < outputSize; j++) {
            sum += delta[j] * weight[j];
        }

        prevDelta[i] = sum;
    }

    return prevDelta;
}

const accumulateWeightsAndBiasGradsForConnectedLayer = (activations, delta, weightGrads, biasGrads, weightShape) => {
    const [inputSize, outputSize] = weightShape;

    for (let i = 0; i < delta.length; i++) {
        biasGrads[i] += delta[i];
    }

    for (let i = 0; i < inputSize; i++) {
        const inputVal = activations[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const gradRow = weightGrads.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            gradRow[j] += inputVal * delta[j];
        }
    }

    return {
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }
}

const fusedFinalDeltaProjector_ForDense = (zs, layerInput, layerOutput, incoming_delta, weight_grads, bias_grads, weightShape, activationFuncType, applyActivationDerivative = true) => {
    const activationFunction = {
        "relu": DReLu,
        "sigmoid":DSigmoid,
        "tanh":DTanh,
        "linear":DLinear
    }

    let finalDelta = incoming_delta;
    if (applyActivationDerivative) {
        if (activationFuncType === "softmax") {
            finalDelta = DSoftmax(layerOutput, incoming_delta);
        } else {
            const derivative = activationFunction[activationFuncType];
            if (!derivative) {
                throw new TypeError(`Unsupported dense activation derivative: ${activationFuncType}`);
            }
            finalDelta = element_wise_mul(derivative(zs), incoming_delta);
        }
    }

    const {weightGrads, biasGrads} = accumulateWeightsAndBiasGradsForConnectedLayer(layerInput, finalDelta, weight_grads, bias_grads, weightShape)
    
    return {
        delta: finalDelta,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }

}

const scale = (input, scalingValue) => {
    const output = input;

    for (let i = 0; i < input.length; i++) {
        output[i] /= scalingValue;
    }

    return output;
}

const gradientClipping_old = (grads, threshold) => {
    let norm = 0;
    
    for (let i = 0; i < grads.length; i++) {
        norm += grads[i] * grads[i];
    }
    norm = Math.sqrt(norm);

    if (norm > threshold) {
        let scalingValue = threshold / norm;
        for (let i = 0; i < grads.length; i++) {
            grads[i] *= scalingValue;
        }
    }

    return grads;
}

const gradientClipping = (weightGrads, biasGrads, threshold, useBias) => {
    let weightGrads_norm = 0;
    let biasGrads_norm = 0;
    
    for (let i = 0; i < weightGrads.length; i++) {
        weightGrads_norm += weightGrads[i] * weightGrads[i];
    }

    weightGrads_norm = Math.sqrt(weightGrads_norm);
   
    if (weightGrads_norm > threshold) {
        let scalingValue = threshold / weightGrads_norm;
        for (let i = 0; i < weightGrads.length; i++) {
            weightGrads[i] *= scalingValue;
        }
    }

    if (useBias) {
        for (let i = 0; i < biasGrads.length; i++) {
            biasGrads_norm += biasGrads[i] * biasGrads[i];
        }

        biasGrads_norm = Math.sqrt(biasGrads_norm);

        if (biasGrads_norm > threshold) {
            let scalingValue = threshold / biasGrads_norm;
            for (let i = 0; i < biasGrads.length; i++) {
                biasGrads[i] *= scalingValue;
            }
        }
    }

    return {
        weightGrads: weightGrads,
        biasGrads: biasGrads
    };
}

const SGD = (weights, weightGrads, weightVelocity, biases, biasGrads, biasVelocity, lr, momentum = 0.9, batchSize = 1, useBias = true) => {
    for (let i = 0; i < weights.length; i++) {
        weightVelocity[i] = momentum * weightVelocity[i] + (weightGrads[i] / batchSize);
        weights[i] -= lr * weightVelocity[i];
    }

    if (useBias) {
        for (let i = 0; i < biases.length; i++) {
            biasVelocity[i] = momentum * biasVelocity[i] + (biasGrads[i] / batchSize);
            biases[i] -= lr * biasVelocity[i];
        }
    }

    return {
        weights: weights,
        weightVelocity: weightVelocity,
        biases: biases,
        biasVelocity: biasVelocity
    };
};

const Adam = (weights, weightGrads, biases, biasGrads, m_weights, m_biases, v_weights, v_biases, t, learning_rate, beta1, beta2, epsilon, batchSize, useBias) => {

    for (let i = 0; i < weights.length; i++) {
        let g = (weightGrads[i] / batchSize);

        m_weights[i] = beta1 * m_weights[i] + (1 - beta1) * g;
        v_weights[i] = beta2 * v_weights[i] + (1 - beta2) * g * g;

        let mHat = m_weights[i] / (1.00 - Math.pow(beta1, t));
        let vHat = v_weights[i] / (1.00 - Math.pow(beta2, t));

        weights[i] -= learning_rate * mHat / (Math.sqrt(vHat) + epsilon);

    }

    if (useBias) {
        for (let i = 0; i < biases.length; i++) {
            let g = (biasGrads[i] / batchSize);

            m_biases[i] = beta1 * m_biases[i] + (1 - beta1) * g;
            v_biases[i] = beta2 * v_biases[i] + (1 - beta2) * g * g;

            let mHat = m_biases[i] / (1.00 - Math.pow(beta1, t));
            let vHat = v_biases[i] / (1.00 - Math.pow(beta2, t));

            biases[i] -= learning_rate * mHat / (Math.sqrt(vHat) + epsilon);

        }
    }
    

    return {
        weights: weights,
        biases: biases,
        m_weights: m_weights,
        m_biases: m_biases,
        v_weights: v_weights,
        v_biases: v_biases
        
    }
}

const RMSProp = (weights, weightGrads, biases , biasGrads, sqAvg_weights, sqAvg_biases, lr, epsilon, decayRate, batchSize, useBias) => {

    for (let i = 0; i < weights.length; i++) {
        const g = (weightGrads[i] / batchSize);
        sqAvg_weights[i] = decayRate * sqAvg_weights[i] + (1 - decayRate) * (g * g);
        weights[i] -= (lr / (Math.sqrt(sqAvg_weights[i]) + epsilon)) * g;
    }

    if (useBias) {
        for (let i = 0; i < biases.length; i++) {
            const g = (biasGrads[i] / batchSize);
            sqAvg_biases[i] = decayRate * sqAvg_biases[i] + (1 - decayRate) * (g * g);
            biases[i] -= (lr / (Math.sqrt(sqAvg_biases[i]) + epsilon)) * g;
        }
    }

    return {
        weights: weights,
        biases: biases,
        sqAvg_weights: sqAvg_weights,
        sqAvg_biases: sqAvg_biases
    }
}

const ConvolveForward = (input, inputShape, outputShape, kernelShape, activationFuncType, weights, biases) => {
    const [f, kh, kw, d] = kernelShape;
    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(oH * oW * oD);
    const padTop = oH === iH ? Math.floor((kh - 1) / 2) : 0;
    const padLeft = oW === iW ? Math.floor((kw - 1) / 2) : 0;

    for (let h = 0; h < oH; h++) {
        for (let w = 0; w < oW; w++) {
            for (let filter = 0; filter < f; filter++) {
                let sum = biases ? biases[filter] : 0;

                for (let kernelH = 0; kernelH < kh; kernelH++) {
                    const inputH = h + kernelH - padTop;
                    if (inputH < 0 || inputH >= iH) continue;

                    for (let kernelW = 0; kernelW < kw; kernelW++) {
                        const inputW = w + kernelW - padLeft;
                        if (inputW < 0 || inputW >= iW) continue;

                        const inputBase = (inputH * iW + inputW) * iD;
                        const weightBase = ((filter * kh + kernelH) * kw + kernelW) * d;
                        const channelLimit = d - (d % 4);

                        for (let channel = 0; channel < channelLimit; channel += 4) {
                            sum += input[inputBase + channel] * weights[weightBase + channel];
                            sum += input[inputBase + channel + 1] * weights[weightBase + channel + 1];
                            sum += input[inputBase + channel + 2] * weights[weightBase + channel + 2];
                            sum += input[inputBase + channel + 3] * weights[weightBase + channel + 3];
                        }

                        for (let channel = channelLimit; channel < d; channel++) {
                            sum += input[inputBase + channel] * weights[weightBase + channel];
                        }
                    }
                }

                output[(h * oW + w) * oD + filter] = sum;
            }
        }
    }

    const activatedOutput = activationFunction[activationFuncType](output);

    return {
        z_values: output,
        activated_output: activatedOutput
    };
}

const ConvolveBackward = (input, OutputProjectionShape, deltaInputShape, kernelShape, kernels) => {
    const [inputH, inputW, inputD] = OutputProjectionShape;
    const [deltaH, deltaW, deltaD] = deltaInputShape;
    const [f, kh, kw, d] = kernelShape;

    const padTop = deltaH === inputH ? Math.floor((kh - 1) / 2) : 0;
    const padLeft = deltaW === inputW ? Math.floor((kw - 1) / 2) : 0;
    const output = new Float32Array(inputH * inputW * inputD);

    for (let h = 0; h < deltaH; h++) {
        for (let w = 0; w < deltaW; w++) {
            const deltaBase = (h * deltaW + w) * deltaD;

            for (let filter = 0; filter < f; filter++) {
                const deltaValue = input[deltaBase + filter];

                for (let kernelH = 0; kernelH < kh; kernelH++) {
                    const outputH = h + kernelH - padTop;
                    if (outputH < 0 || outputH >= inputH) continue;

                    for (let kernelW = 0; kernelW < kw; kernelW++) {
                        const outputW = w + kernelW - padLeft;
                        if (outputW < 0 || outputW >= inputW) continue;

                        const outputBase = (outputH * inputW + outputW) * inputD;
                        const weightBase = ((filter * kh + kernelH) * kw + kernelW) * d;

                        for (let channel = 0; channel < d; channel++) {
                            output[outputBase + channel] += deltaValue * kernels[weightBase + channel];
                        }
                    }
                }
            }
        }
    }

    return output;
}

const AccumulateWeightAndBiasGradsForConv = (activations_outputs, delta, weightGrads, biasGrads, inputShape, outputShape, kernelShape, stride) => {
    const [inputH, inputW, Cin] = inputShape;
    const [H, W, Cout] = outputShape;
    const [numFilters, Kh, Kw, d] = kernelShape;

    const padH = H === inputH ? Math.floor((Kh - 1) / 2) : 0;
    const padW = W === inputW ? Math.floor((Kw - 1) / 2) : 0;

    for (let f = 0; f < Cout; f++) {
        for (let kh = 0; kh < Kh; kh++) {
            for (let kw = 0; kw < Kw; kw++) {
                const kernelRowOffset = (f * Kh + kh) * Kw + kw;

                let c = 0;
                for (; c <= Cin - 4; c += 4) {
                    let sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;

                    for (let h = 0; h < H; h++) {
                        for (let w = 0; w < W; w++) {
                            const inH = (h * stride) + kh - padH;
                            const inW = (w * stride) + kw - padW;

                            if (inH >= 0 && inH < inputH && inW >= 0 && inW < inputW) {
                                const baseInputIndex = (inH * inputW + inW) * Cin;
                                const deltaIndex = (h * W + w) * Cout + f;
                                const deltaVal = delta[deltaIndex];

                                sum0 += activations_outputs[baseInputIndex + c] * deltaVal;
                                sum1 += activations_outputs[baseInputIndex + c + 1] * deltaVal;
                                sum2 += activations_outputs[baseInputIndex + c + 2] * deltaVal;
                                sum3 += activations_outputs[baseInputIndex + c + 3] * deltaVal;
                            }
                        }
                    }

                    weightGrads[kernelRowOffset * Cin + c] += sum0;
                    weightGrads[kernelRowOffset * Cin + c + 1] += sum1;
                    weightGrads[kernelRowOffset * Cin + c + 2] += sum2;
                    weightGrads[kernelRowOffset * Cin + c + 3] += sum3;
                }

                // Process remaining channels
                for (; c < Cin; c++) {
                    let sum = 0;

                    for (let h = 0; h < H; h++) {
                        for (let w = 0; w < W; w++) {
                            const inH = (h * stride) + kh - padH;
                            const inW = (w * stride) + kw - padW;

                            if (inH >= 0 && inH < inputH && inW >= 0 && inW < inputW) {
                                const inputIndex = (inH * inputW + inW) * Cin + c;
                                const deltaIndex = (h * W + w) * Cout + f;
                                sum += activations_outputs[inputIndex] * delta[deltaIndex];
                            }
                        }
                    }

                    const gradIndex = kernelRowOffset * Cin + c;
                    weightGrads[gradIndex] += sum;
                }
            }
        }
    }

    for (let f = 0; f < numFilters; f++) {
        let sum = 0;

        for (let h = 0; h < H; h++) {
            for (let w = 0; w < W; w++) {
                const idx = (h * W + w) * numFilters + f;
                sum += delta[idx];
            }
        }

        biasGrads[f] += sum;
    }

    return {
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }

}

const fusedFinalDeltaProjector_ForConv = (zs, layerInput, layerOutput, incoming_delta, weight_grads, bias_grads, inputShape, outputShape, kernelShape, strides, activationFuncType, applyActivationDerivative = true) => {
    const activationFunction = {
        "relu": DReLu,
        "sigmoid":DSigmoid,
        "tanh":DTanh,
        "linear":DLinear
    }

    let finalDelta = incoming_delta;
    if (applyActivationDerivative) {
        if (activationFuncType === "softmax") {
            finalDelta = DSoftmax(layerOutput, incoming_delta);
        } else {
            const derivative = activationFunction[activationFuncType];
            if (!derivative) {
                throw new TypeError(`Unsupported convolution activation derivative: ${activationFuncType}`);
            }
            finalDelta = element_wise_mul(derivative(zs), incoming_delta);
        }
    }

    const {weightGrads, biasGrads} = AccumulateWeightAndBiasGradsForConv(layerInput, finalDelta, weight_grads, bias_grads, inputShape, outputShape, kernelShape, strides);
    
    return {
        delta: finalDelta,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }

}

const MaxPooling = (arr, pool_size, inputShape, outputShape, strides) => {
    const [poolH, poolW] = pool_size;
    const [inputH, inputW, inputD] = inputShape;
    const [outputH, outputW, outputD] = outputShape;

    const output =  new Float32Array(outputH * outputW * outputD);
    const maxIdexes = new Int32Array(outputH * outputW * outputD);

    for (let d = 0; d < inputD; d++) {
        for (let i = 0; i < outputH; i++) {
            for (let j = 0; j < outputW; j++) {
                let maxVal = -Infinity;
                let maxIdx = -1;
                // Define the window boundaries based on strides
                const startH = i * strides;
                const startW = j * strides;

                for (let ph = 0; ph < poolH; ph++) {
                    for (let pw = 0; pw < poolW; pw++) {
                        const currH = startH + ph;
                        const currW = startW + pw;

                        // Check bounds to handle cases where window might exceed input dimensions
                        if (currH < inputH && currW < inputW) {
                            // Calculate index in the flattened 1D array
                            const idx = (currH * inputW * inputD) + (currW * inputD) + d;
                            const val = arr[idx];
                            if (val > maxVal) {
                                maxVal = val;
                                maxIdx = idx;
                            };
                        }
                    }
                }
                // Set the max value in the output array
                const outIdx = (i * outputW * outputD) + (j * outputD) + d;
                output[outIdx] = maxVal === -Infinity ? 0 : maxVal;
                maxIdexes[outIdx] = maxIdx;
            }
        }
    }
    return {
        output: output,
        maxIndices: maxIdexes
    };
}

const MaxPoolDelta = (delta, indices, H, W, D) => {
    const output = new Float32Array(H * W * D);

    for (let i = 0; i < indices.length; i++) {
        let idx = indices[i];
        output[idx] += delta[i];
    }

    return output;

}

const mse = (predictions, actuals) => {
    let occurrence = predictions.length;
    let sum = 0;
    for (let i = 0; i < occurrence; i++) {
        let difference = predictions[i] - actuals[i];
        sum += difference * difference;
    }

    return sum / occurrence;
}   

const mae = (predictions, actuals) => {
    let occurrence = predictions.length;
    let sum = 0;
    
    for (let i = 0; i < occurrence; i++) {
        sum += Math.abs(predictions[i] - actuals[i]);
    }

    return sum / occurrence;
}

const categorical_cross_entropy = (predictions, actuals, epsilon) => {
    let loss = 0;
    for (let i = 0; i < predictions.length; i++) {
        loss -= actuals[i] * Math.log(Math.max(predictions[i], epsilon));
    }

    return loss;
}

const sparse_categorical_cross_entropy = (predictions, actuals, epsilon, ignore_indexes) => {
    let loss = 0;
    let validCount = 0;

    for (let i = 0; i < actuals.length; i++) {
        if (ignore_indexes?.includes(actuals[i])) continue;

        const p = Math.max(predictions[actuals[i]], epsilon);
        loss -= Math.log(p);
        validCount++;
    }

    return validCount === 0 ? 0 : loss / validCount;
}

const binary_cross_entropy = (predictions, actuals, epsilon) => {
    let sum = 0;
    for (let i = 0; i < predictions.length; i++) {
        const p = Math.max(Math.min(predictions[i], 1 - epsilon), epsilon);
        sum -= actuals[i] * Math.log(p) + (1 - actuals[i]) * Math.log(1 - p);
    }
    return sum / predictions.length;
}

const recurrentMatMul = (input, prevHiddenState, weightShape, input_weights, recurrent_weights, biases) => {

    const [inputSize, units] = weightShape 

    const output = new Float32Array(units);

    for (let j = 0; j < units; j++) {
        let z = biases[j];

        for (let i = 0; i < inputSize; i++) {
            z += input[i] * input_weights[i * units + j];
        }

        for (let h = 0; h < units; h++) {
            z += prevHiddenState[h] * recurrent_weights[h * units + j];
        }

        output[j] = z;
    }

    return output;
}

const recurrentForward = (input, weightShape, weights, biases, seqLen, activationFunc) => {

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const [featureSize, units] = weightShape; // [featureSize, units, units, units] or just [featureSize, units]. Featuresize * units is for input recurrent weights and units * units is for recurrent weights.

    const input_weights_Size = featureSize * units;
    const recurrent_weights_size = units * units;

    const input_weights = weights.subarray(0, input_weights_Size);
    const recurrent_weights = weights.subarray(-recurrent_weights_size); // get the remaining weights

    // initialized hidden state
    let hidden_state = new Float32Array(units).fill(0);

    const all_z_values = new Float32Array(units * seqLen);
    const all_hidden_states = new Float32Array(units * seqLen);

    // loop through sequence
    for (let t = 0; t < seqLen; t++) {
        const input_featureOffset = t * featureSize;
        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

        // run recurrent matmul
        const z_per_timeStep = recurrentMatMul(input_feature, hidden_state, weightShape, input_weights, recurrent_weights, biases);

        // after the recurrent matmul, perform the activation function and it will become the prev hidden state
        hidden_state = activationFunction[activationFunc](z_per_timeStep);

        // write the z_per_timeStep (the pre-activated vector) to the `all_z_values` buffer for backprop derivative and BPTT
        all_z_values.set(z_per_timeStep, t * units);
        // write the hidden state to the `all_hidden_state` buffer.
        all_hidden_states.set(hidden_state, t * units);
    }

    return {
        activatedOutput: all_hidden_states,
        z_values: all_z_values
    }

}

const recurrentBackward = (
    delta,
    input,
    zValues,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationFunc,
    returnSequence,
    deltaAlreadyIncludesActivationDerivative = false
) => {

    const activation = {
        "relu": Relu,
        "sigmoid": Sigmoid,
        "tanh": Tanh,
        "linear": Linear,
        "softmax": Softmax
    };

    const [featureSize, units] = weightShape;
    const inputWeightCount = featureSize * units;
    const recurrentWeightOffset = inputWeightCount;

    const inputWeights = weights.subarray(0, inputWeightCount);
    const recurrentWeights = weights.subarray(recurrentWeightOffset);
    const hiddenStates = new Float32Array(seqLen * units);
    const inputDelta = new Float32Array(seqLen * featureSize);
    const initialHiddenState = new Float32Array(units);
    let deltaFromFuture = new Float32Array(units);

    for (let t = 0; t < seqLen; t++) {
        const offset = t * units;
        hiddenStates.set(activation[activationFunc](zValues.subarray(offset, offset + units)), offset);
    }

    for (let t = seqLen - 1; t >= 0; t--) {
        const timestepOffset = t * units;
        const z_t = zValues.subarray(timestepOffset, timestepOffset + units);
        const h_t = hiddenStates.subarray(timestepOffset, timestepOffset + units);

        const hasDirectDelta = returnSequence || t === seqLen - 1;
        const dUpper = hasDirectDelta ? returnSequence ? delta.subarray(timestepOffset, timestepOffset + units) : delta : initialHiddenState;
        let delta_t;

        if (deltaAlreadyIncludesActivationDerivative && hasDirectDelta) {
            const futureDelta = activationFunc === "softmax"
                ? DSoftmax(h_t, deltaFromFuture)
                : element_wise_mul(deltaFromFuture, activationDerivative[activationFunc](z_t));
            
            delta_t = element_wise_add(dUpper, futureDelta);
        }
        else {
            const totalHiddenDelta = element_wise_add(dUpper, deltaFromFuture);
            delta_t = activationFunc === "softmax" ?
                DSoftmax(h_t, totalHiddenDelta) : 
                element_wise_mul(totalHiddenDelta, activationDerivative[activationFunc](z_t));
        }

        const previousHiddenState = t === 0 ? initialHiddenState : hiddenStates.subarray((t - 1) * units, t * units);

        const inputOffset = t * featureSize;

        for (let i = 0; i < featureSize; i++) {
            let inputGradient = 0;
            const weightRowOffset = i * units;
            for (let j = 0; j < units; j++) {
                inputGradient += inputWeights[weightRowOffset + j] * delta_t[j];
                weightGrads[weightRowOffset + j] += input[inputOffset + i] * delta_t[j];
            }
            inputDelta[inputOffset + i] = inputGradient;
        }

        for (let i = 0; i < units; i++) {
            let previousHiddenDelta = 0;
            const weightRowOffset = i * units;
            for (let j = 0; j < units; j++) {
                previousHiddenDelta += recurrentWeights[weightRowOffset + j] * delta_t[j];
                weightGrads[recurrentWeightOffset + weightRowOffset + j] += previousHiddenState[i] * delta_t[j];
            }
            biasGrads[i] += delta_t[i];
            deltaFromFuture[i] = previousHiddenDelta;
        }
    }

    return {
        delta: inputDelta,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    };
}


const transConvForward = (input, inputShape, outputShape, strides, filters, weightShape, activationType, weights, biases) => {
    
    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;
    const [f, kh, kw, d] = weightShape;

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(oH * oW * oD);

    // Sanity checks
    if (d !== iD) {
        throw new Error(`TransConv: weight input depth (${d}) != input depth (${iD})`);
    }

    if (f !== oD) {
        throw new Error(`TransConv: number of filters (${f}) != output depth (${oD})`);
    }

    if (filters !== f) {
        throw new Error(`TransConv: filters (${filters}) != weightShape[0] (${f})`);
    }

    // Clear output first (just in case)
    output.fill(0);

    /*
     * Bias is added ONCE per output element
     */
    for (let y = 0; y < oH; y++) {
        for (let x = 0; x < oW; x++) {

            const outputBase = (y * oW + x) * f;

            for (let filter = 0; filter < f; filter++) {
                output[outputBase + filter] += biases[filter];
            }
        }
    }

    const padH = Math.max(0, (iH - 1) * strides + kh - oH);
    const padW = Math.max(0,(iW - 1) * strides + kw - oW);
    const padTop = Math.floor(padH / 2);
    const padLeft = Math.floor(padW / 2);

    for (let iy = 0; iy < iH; iy++) {
        for (let ix = 0; ix < iW; ix++) {

            const inputBase = (iy * iW + ix) * iD;

            for (let ky = 0; ky < kh; ky++) {

                const oy = iy * strides + ky - padTop;

                // Kernel row falls outside output.
                if (oy < 0 || oy >= oH) continue;

                for (let kx = 0; kx < kw; kx++) {

                    const ox = ix * strides + kx - padLeft;

                    // Kernel column falls outside output.
                    if (ox < 0 || ox >= oW) continue;

                    const outputBase = (oy * oW + ox) * f;

                    /*
                     * For every output filter, accumulate the
                     * input channels multiplied by the kernel.
                     */
                    for (let filter = 0; filter < f; filter++) {

                        let sum = 0;

                        const weightBase = ((filter * kh + ky) * kw + kx) * d;

                        for (let c = 0; c < d; c++) {
                            sum += input[inputBase + c] * weights[weightBase + c];
                        }

                        output[outputBase + filter] += sum;
                    }
                }
            }
        }
    }

    const activatedOutput = activationFunction[activationType](output);

    return {
        z_values: output,
        activated_output: activatedOutput 
    };
};

const transConvBackward = (delta, inputShape, outputShape, strides, filters, weightShape, weights) => {

    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;
    const [f, kh, kw, d] = weightShape;

    const deltaInput = new Float32Array(iH * iW * iD);

    const padH = Math.max(0, (iH - 1) * strides + kh - oH);

    const padW = Math.max(0, (iW - 1) * strides + kw - oW);

    const padTop = Math.floor(padH / 2);
    const padLeft = Math.floor(padW / 2);

    const deltaOutputIndex = (y, x, f) => (y * oW + x) * oD + f;

    for (let iy = 0; iy < iH; iy++) {
        for (let ix = 0; ix < iW; ix++) {
            for (let ky = 0; ky < kh; ky++) {
                const oy = iy * strides + ky - padTop;

                if (oy < 0 || oy >= oH) continue;

                for (let kx = 0; kx < kw; kx++) {

                    const ox = ix * strides + kx - padLeft;

                    if (ox < 0 || ox >= oW) continue;

                    for (let filter = 0; filter < f; filter++) {

                        const deltaY = delta[deltaOutputIndex(oy, ox, filter)];
                        const weightBase = ((filter * kh + ky) * kw + kx) * d;
                        const inputBase = (iy * iW + ix) * iD;

                        for (let c = 0; c < d; c++) {

                            deltaInput[inputBase + c] += deltaY * weights[weightBase + c];
                        }
                    }
                }
            }
        }
    }

    return deltaInput;
}

const accumulateWeightandBiasGradsForTransConv = (activation_outputs, deltas, weightGrads, biasGrads, inputShape, outputShape, weightShape, strides,) => {
    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;
    const [filters, kh, kw, d] = weightShape;

    const padH = Math.max(0, (iH - 1) * strides + kh - oH);
    const padW = Math.max(0, (iW - 1) * strides + kw - oW);
    const padTop = Math.floor(padH / 2);
    const padLeft = Math.floor(padW / 2);

    for (let iy = 0; iy < iH; iy++) {
        for (let ix = 0; ix < iW; ix++) {
            const inputBase = (iy * iW + ix) * iD;

            for (let ky = 0; ky < kh; ky++) {
                const oy = iy * strides + ky - padTop;
                if (oy < 0 || oy >= oH) continue;

                for (let kx = 0; kx < kw; kx++) {
                    const ox = ix * strides + kx - padLeft;
                    if (ox < 0 || ox >= oW) continue;

                    const deltaBase = (oy * oW + ox) * filters;

                    for (let filter = 0; filter < filters; filter++) {
                        const deltaVal = deltas[deltaBase + filter];
                        const gradBase = ((filter * kh + ky) * kw + kx) * iD;

                        for (let c = 0; c < iD; c++) {
                            weightGrads[gradBase + c] += activation_outputs[inputBase + c] * deltaVal;
                        }
                    }
                }
            }
        }
    }

    for (let f = 0; f < filters; f++) {
        let sum = 0;

        for (let h = 0; h < oH; h++) {
            for (let w = 0; w < oW; w++) {
                const idx = (h * oW + w) * filters + f;
                sum += deltas[idx];
            }
        }

        biasGrads[f] += sum;
    }

    return {
        weightGrads: weightGrads,
        biasGrads: biasGrads
    };
}

const fusedFinalDeltaProjector_ForTransConv = (zs, layerInput, layerOutput, incoming_delta, weight_grads, bias_grads, inputShape, outputShape, kernelShape, strides, activationFuncType, applyActivationDerivative = true) => {
    const activationFunction = {
        "relu": DReLu,
        "sigmoid":DSigmoid,
        "tanh":DTanh,
        "linear":DLinear
    }

    let finalDelta = incoming_delta;
    if (applyActivationDerivative) {
        if (activationFuncType === "softmax") {
            finalDelta = DSoftmax(layerOutput, incoming_delta);
        } else {
            const derivative = activationFunction[activationFuncType];
            if (!derivative) {
                throw new TypeError(`Unsupported transposed convolution activation derivative: ${activationFuncType}`);
            }
            finalDelta = element_wise_mul(derivative(zs), incoming_delta);
        }
    }

    const {weightGrads, biasGrads} = accumulateWeightandBiasGradsForTransConv(layerInput, finalDelta, weight_grads, bias_grads, inputShape, outputShape, kernelShape, strides);
    
    return {
        delta: finalDelta,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }
}

const dotProduct = (arr1, arr2, inputSize, outputSize) => {
    const output = new Float32Array(outputSize);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = arr1[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const inputVal2 = arr2.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * inputVal2[j];
        }
    }

    return output;
}

const computelayerNorm = (input, size, gamma, beta, eps) => {
    let mean = 0;

    for (let i = 0; i < size; i++) {
        mean += input[i];
    };

    mean /= size;

    let variance = 0;
    for (let i = 0; i < size; i++) {
        variance += (input[i] - mean) ** 2;
    }

    variance /= size;

    const std = Math.sqrt(variance + eps);
    const outputs = new Float32Array(size);

    for (let i = 0; i < size; i++) {
        const xHat = (input[i] - mean) / std;
        outputs[i] = gamma[i] * xHat + beta[i];
    }

    return outputs;
}

const AccumulateGammaAndBetaGrads = (gammaGrads, dGamma, betaGrads, dBeta) => {

    for (let i = 0; i < dGamma.length; i++) {
        gammaGrads[i] += dGamma[i];
        betaGrads[i] += dBeta[i];
    }

    return {
        gammaGrads: gammaGrads,
        betaGrads: betaGrads
    }
}

const computeLayerNormBackward = (dY, X, gamma, weightGrads, biasGrads, size, eps) => {
    const dX = new Float32Array(size);
    const dGamma = new Float32Array(size);
    const dBeta = new Float32Array(size);

    // 1. Recompute forward statistics (Mean & Variance)
    let mean = 0;
    for (let i = 0; i < size; i++) {
        mean += X[i];
    }

    mean /= size;

    let variance = 0;
    for (let i = 0; i < size; i++) {
        variance += (X[i] - mean) ** 2;
    }
    variance /= size;

    const stdInv = 1.0 / Math.sqrt(variance + eps);

    // 2. Compute normalized values (xHat) and intermediate parameter gradients
    const xHat = new Float32Array(size);
    let sumDy = 0;
    let sumDyXhat = 0;

    for (let i = 0; i < size; i++) {
        xHat[i] = (X[i] - mean) * stdInv;
        
        // Parameter Gradients
        dBeta[i] = dY[i];
        dGamma[i] = dY[i] * xHat[i];

        // Accumulate scalar sums for input gradient equation
        let dyGamma = dY[i] * gamma[i]; 
        sumDy += dyGamma;
        sumDyXhat += dyGamma * xHat[i];
    }

    // 3. Compute Input Gradient (dX) using closed-form formula
    const invSize = 1.0 / size;
    for (let i = 0; i < size; i++) {
        const dyGamma = dY[i] * gamma[i];
        dX[i] = stdInv * (dyGamma - (sumDy * invSize) - (xHat[i] * sumDyXhat * invSize));
    }

    const {gammaGrads, betaGrads} = AccumulateGammaAndBetaGrads(weightGrads, dGamma, biasGrads, dBeta);

    return {
        delta: dX,
        weightGrads: gammaGrads,
        biasGrads: betaGrads
    }
}

const accumulate_element_wise_mul = (arr1, arr2, arr3) => {
    for (let i = 0; i < arr1.length; i++) {
        arr3[i] += arr2[i] * arr1[i];
    }
    return arr3;
}

const projectToQKV = (
    input, 
    Q_weights, 
    Q_bias,
    K_weights, 
    K_bias,
    V_weights,
    V_bias,
    embeddingDim,
    sequenceLen
) => {
    const Q = new Float32Array(sequenceLen * embeddingDim);
    const K = new Float32Array(sequenceLen * embeddingDim);
    const V = new Float32Array(sequenceLen * embeddingDim);

    for (let t = 0; t < sequenceLen; t++) {
        const tokenVec = input.subarray(t * embeddingDim, (t + 1) * embeddingDim);
        Q.set(MatMul(tokenVec, embeddingDim, embeddingDim, Q_weights, Q_bias), t * embeddingDim);
        K.set(MatMul(tokenVec, embeddingDim, embeddingDim, K_weights, K_bias), t * embeddingDim);
        V.set(MatMul(tokenVec, embeddingDim, embeddingDim, V_weights, V_bias), t * embeddingDim);
    }

    return {
        Q: Q,
        K: K,
        V: V
    }
}

const CoreSimpleAttention = (input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking) => {
    const {Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias} = unpackQKVO(weights, biases, null, null, embedDim);

    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

    const transpose_K = transpose2D(K, seqLen, embedDim);

    const scores = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const Qrow = Q.subarray(t * embedDim, (t + 1) * embedDim);
        const rowScores = dotProduct(Qrow, transpose_K, embedDim, seqLen); // inputSize=embedDim, outputSize=seqLen
        scores.set(rowScores, t * seqLen);
    }

    const scaledvals = scale(scores, dkRoot);

    const softmaxOutput = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const row = scaledvals.subarray(t * seqLen, (t + 1) * seqLen);

        if (useCausalMasking) {
            for (let future = t + 1; future < seqLen; future++) {
                row[future] = -1e9;
            }
        }
        softmaxOutput.set(Softmax(row), t * seqLen);
    }

    const output = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
        const orow = dotProduct(srow, V, seqLen, embedDim); // inputSize=seqLen, outputSize=embedDim
        output.set(orow, t * embedDim);
    }

    const output_object = {
        Q: Q, 
        K: K, 
        V: V,
        S: softmaxOutput,
        output: output
    };

    return output_object;
}

const accumulate_simple_attention_gradients = (dQ, dK, dV, activatedOutput, weight_grads, bias_grads, embedDim, seqLen) => {
    const {Q_weightGrads, K_weightGrads, V_weightGrads, Q_biasGrads, K_biasGrads, V_biasGrads} = unpackQKVO(null, null, weight_grads, bias_grads, embedDim);

    let QwG, KwG, VwG, QbG, KbG, VbG;

    for (let t = 0; t < seqLen; t++) {
        const Xrow  = activatedOutput.subarray(t * embedDim, (t + 1) * embedDim);
        const dQrow = dQ.subarray(t * embedDim, (t + 1) * embedDim);
        const dKrow = dK.subarray(t * embedDim, (t + 1) * embedDim);
        const dVrow = dV.subarray(t * embedDim, (t + 1) * embedDim);
        const weightShape = [embedDim, embedDim];

        const {weightGrads: a_QwG, biasGrads: a_QbG} = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dQrow, Q_weightGrads, Q_biasGrads, weightShape);
        const {weightGrads: a_KwG, biasGrads: a_KbG}  = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dKrow, K_weightGrads, K_biasGrads, weightShape);
        const {weightGrads: a_VwG, biasGrads: a_VbG}  = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dVrow, V_weightGrads, V_biasGrads, weightShape);

        QwG = a_QwG;
        KwG = a_KwG;
        VwG = a_VwG;
        QbG = a_QbG;
        KbG = a_KbG;
        VbG = a_VbG;

    } 

    return {
        weightGrads: concatenateFloat32Array([QwG, KwG, VwG]),
        biasGrads: concatenateFloat32Array([QbG, KbG, VbG]),
    }
}

const CoreSimpleAttentionBackward = (incomingDelta, Q, K, V, storedS, weights, weight_grads, bias_grads, layerInput, embedDim, seqLen, dkRoot, useCausalMasking) => {
    // just like in feedforward, we unpack the weights, but we pass "null" to the 2nd - 4th argument of the function because we only want the weights for QKV
    const {Q_weights, K_weights, V_weights} = unpackQKVO(weights, null, null, null, embedDim);

    const transpose_V = transpose2D(V, seqLen, embedDim); 
    const dS = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const deltaRow = incomingDelta.subarray(t * embedDim, (t + 1) * embedDim);
        dS.set(dotProduct(deltaRow, transpose_V, embedDim, seqLen), t * seqLen);
    }

    const transpose_S = transpose2D(storedS, seqLen, seqLen); // Sᵀ
    const dV = new Float32Array(seqLen * embedDim);
    for (let k = 0; k < seqLen; k++) {
        const sCol = transpose_S.subarray(k * seqLen, (k + 1) * seqLen);
        dV.set(dotProduct(sCol, incomingDelta, seqLen, embedDim), k * embedDim);
    }

    // apply the softmax derivative (Jacobian matrix)
    const dScaled = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const sRow = storedS.subarray(t * seqLen, (t + 1) * seqLen);
        const dSRow = dS.subarray(t * seqLen, (t + 1) * seqLen);
        
        // we pass the sRow (storedS during feedfoward) and dSRow
        const dScaledRow = DSoftmax(sRow, dSRow);
        if (useCausalMasking) {
            for (let future = t + 1; future < seqLen; future++) {
                dScaledRow[future] = 0;
            }
        }

        dScaled.set(dScaledRow, t * seqLen);
    }

    const dScores = scale(dScaled, dkRoot);

    const dQ = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const dScoreRow = dScores.subarray(t * seqLen, (t + 1) * seqLen);
        dQ.set(dotProduct(dScoreRow, K, seqLen, embedDim), t * embedDim);
    }

    const transpose_dScores = transpose2D(dScores, seqLen, seqLen);
    const dK = new Float32Array(seqLen * embedDim);
    for (let k = 0; k < seqLen; k++) {
        const col = transpose_dScores.subarray(k * seqLen, (k + 1) * seqLen);
        dK.set(dotProduct(col, Q, seqLen, embedDim), k * embedDim);
    }

    const transpose_Qw = transpose2D(Q_weights, embedDim, embedDim);
    const transpose_Kw = transpose2D(K_weights, embedDim, embedDim);
    const transpose_Vw = transpose2D(V_weights, embedDim, embedDim);

    const dX = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const dQrow = dQ.subarray(t * embedDim, (t + 1) * embedDim);
        const dKrow = dK.subarray(t * embedDim, (t + 1) * embedDim);
        const dVrow = dV.subarray(t * embedDim, (t + 1) * embedDim);

        const fromQ = dotProduct(dQrow, transpose_Qw, embedDim, embedDim);
        const fromK = dotProduct(dKrow, transpose_Kw, embedDim, embedDim);
        const fromV = dotProduct(dVrow, transpose_Vw, embedDim, embedDim);

        for (let d = 0; d < embedDim; d++) {
            dX[t * embedDim + d] = fromQ[d] + fromK[d] + fromV[d];
        }
    }

    const {weightGrads, biasGrads} = accumulate_simple_attention_gradients(dQ, dK, dV, layerInput, weight_grads, bias_grads, embedDim, seqLen);

    return {
        delta: dX,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }
}

const CoreMultiHeadAttention = (input, weights, biases, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking) => {
    // 1. Unpack Q, K, V, and O
    const { Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, O_weights, O_bias } = unpackQKVO(weights, biases, null, null, embedDim, true);

    // 2. Project Input to Q, K, V [seqLen, embedDim]
    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

    const mhaOutput = new Float32Array(seqLen * embedDim);

    const scoresPerHead = seqLen * seqLen;
    const S_per_head = new Float32Array(numHeads * scoresPerHead);

    // 3. Process Each Head Independently
    for (let h = 0; h < numHeads; h++) {
        const headOffset = h * headDim;

        // Extract Head-specific Q, K, V slices [seqLen, headDim]
        const Q_h = new Float32Array(seqLen * headDim);
        const K_h = new Float32Array(seqLen * headDim);
        const V_h = new Float32Array(seqLen * headDim);

        for (let t = 0; t < seqLen; t++) {
            Q_h.set(Q.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            K_h.set(K.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            V_h.set(V.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
        }

        // just like in simple attention, we ran dot product each Q * (K^T)
        const transpose_K_h = transpose2D(K_h, seqLen, headDim);
        const scores = new Float32Array(seqLen * seqLen);
        for (let t = 0; t < seqLen; t++) {
            const Qrow = Q_h.subarray(t * headDim, (t + 1) * headDim);
            const rowScores = dotProduct(Qrow, transpose_K_h, headDim, seqLen);
            scores.set(rowScores, t * seqLen);
        }
        
        // scale scores
        const scaledVals = scale(scores, dkRoot);

        if (useCausalMasking) {
            for (let i = 0; i < seqLen; i++) {
                for (let j = i + 1; j < seqLen; j++) {
                    scores[i * seqLen + j] = -1e9;
                }
            }
        }
        
        // apply softmax to scaled scores
        const softmaxOutput = new Float32Array(seqLen * seqLen);
        for (let t = 0; t < seqLen; t++) {
            const row = scaledVals.subarray(t * seqLen, (t + 1) * seqLen);
            const softmaxRow = Softmax(row);
            softmaxOutput.set(softmaxRow, t * seqLen);
        }
        S_per_head.set(softmaxOutput, h * scoresPerHead);

        // Multiply Softmax Scores with V_h & Write Back to Concatenated Array
        for (let t = 0; t < seqLen; t++) {
            const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
            const headOutRow = dotProduct(srow, V_h, seqLen, headDim);
            
            // Insert back into the target head position in mhaOutput
            const targetIdx = t * embedDim + headOffset;
            mhaOutput.set(headOutRow, targetIdx);
        }
    }

    // Step 4. Final Linear Projection (W_O) [seqLen, embedDim]
    let finalOutput = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const mhaRow = mhaOutput.subarray(t * embedDim, (t + 1) * embedDim);
        finalOutput.set(MatMul(mhaRow, embedDim, embedDim, O_weights, O_bias), t * embedDim);
    }

    const output_object = {
        X: input,
        Q: Q, 
        K: K, 
        V: V,
        mhaOutput: mhaOutput,
        S_perHead: S_per_head,
        finalOutput: finalOutput
    };

    return output_object;
}

const accumulate_MHA_WeightsAndBiasGrads = (dQ, dK, dV, dMhaOutput, mhaOutput, activation_outputs, weightGrads, biasGrads, embedDim, seqLen) => {
    
    const {Q_weightGrads, K_weightGrads, V_weightGrads, O_weightGrads, Q_biasGrads, K_biasGrads, V_biasGrads, O_biasGrads} = unpackQKVO(null, null, weightGrads, biasGrads, embedDim, true);
    let QwG, KwG, VwG, OwG, QbG, KbG, VbG, ObG;

    for (let t = 0; t < seqLen; t++) {
        let start = t * embedDim, end = (t + 1) * embedDim;

        const Xrow  = activation_outputs.subarray(start, end);
        const dQrow = dQ.subarray(start, end);
        const dKrow = dK.subarray(start, end);
        const dVrow = dV.subarray(start, end);
        const mhaRow = mhaOutput.subarray(start, end);
        const dMhaRow = dMhaOutput.subarray(start, end);
        
        // QwG and QbG
        const {weightGrads: a_QwG, biasGrads: a_QbG} = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dQrow, Q_weightGrads, Q_biasGrads, [embedDim, embedDim]);
        // KwG and KbG
        const {weightGrads: a_KwG, biasGrads: a_KbG} = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dKrow, K_weightGrads, K_biasGrads, [embedDim, embedDim]);
        // VwG and VbG
        const {weightGrads: a_VwG, biasGrads: a_VbG} = accumulateWeightsAndBiasGradsForConnectedLayer(Xrow, dVrow, V_weightGrads, V_biasGrads, [embedDim, embedDim]);
        // OwG and ObG
        const {weightGrads: a_OwG, biasGrads: a_ObG} = accumulateWeightsAndBiasGradsForConnectedLayer(mhaRow, dMhaRow, O_weightGrads, O_biasGrads, [embedDim, embedDim]);

        QwG = a_QwG;
        QbG = a_QbG;
        KwG = a_KwG;
        KbG = a_KbG;
        VwG = a_VwG;
        VbG = a_VbG;
        OwG = a_OwG;
        ObG = a_ObG;

    }

    return {
        weightGrads: concatenateFloat32Array([QwG, KwG, VwG, OwG]),
        biasGrads: concatenateFloat32Array([QbG, KbG, VbG, ObG])
    }

}

const CoreMultiHeadAttentionBackward = (incomingDelta, weights, Q, K, V, S_perHead, mhaOutput, layerInput, weight_grads, bias_grads, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking) => {
    const {Q_weights, K_weights, V_weights, O_weights} = unpackQKVO(weights, null, null, null, embedDim, true);

    // first we get the dMHAoutput by projecting the incoming delta to transposed O_weights
    const transposed_O = transpose2D(O_weights, embedDim, embedDim);
    const dMhaOutput = new Float32Array(embedDim * seqLen);

    for (let i = 0; i < seqLen; i++) {
        const incomingDeltaRow = incomingDelta.subarray(i * embedDim, (i + 1) * embedDim);
        dMhaOutput.set(dotProduct(incomingDeltaRow, transposed_O, embedDim, embedDim), i * embedDim);
    }

    // Per head
    const dQ = new Float32Array(seqLen * embedDim);
    const dK = new Float32Array(seqLen * embedDim);
    const dV = new Float32Array(seqLen * embedDim);

    for (let h = 0; h < numHeads; h++) {
        const headOffset = h * headDim;

        const S = S_perHead.subarray(h * seqLen * seqLen, (h + 1) * seqLen * seqLen);

        // slice this head's Q_h, K_h, V_h, and its share of dMhaOutput
        const Q_h = new Float32Array(seqLen * headDim);
        const K_h = new Float32Array(seqLen * headDim);
        const V_h = new Float32Array(seqLen * headDim);
        const dHeadOut = new Float32Array(seqLen * headDim);

        for (let t = 0; t < seqLen; t++) {
            Q_h.set(Q.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            K_h.set(K.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            V_h.set(V.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            dHeadOut.set(dMhaOutput.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
        }

        const transpose_Vh = transpose2D(V_h, seqLen, headDim);
        const dS = new Float32Array(seqLen * seqLen);

        for (let t = 0; t < seqLen; t++) {
            dS.set(dotProduct(dHeadOut.subarray(t * headDim, (t + 1) * headDim), transpose_Vh, headDim, seqLen), t * seqLen);
        }

        const transpose_S = transpose2D(S, seqLen, seqLen);

        const dV_h = new Float32Array(seqLen * headDim);

        for (let k = 0; k < seqLen; k++) {
            dV_h.set(dotProduct(transpose_S.subarray(k * seqLen, (k + 1) * seqLen), dHeadOut, seqLen, headDim), k * headDim);
        }

        const dScaled = new Float32Array(seqLen * seqLen);

        for (let t = 0; t < seqLen; t++) {
            const sRow = S.subarray(t * seqLen, (t + 1) * seqLen);
            const dSRow = dS.subarray(t * seqLen, (t + 1) * seqLen);
            dScaled.set(DSoftmax(sRow, dSRow), t * seqLen);
        }

        const dScores = scale(dScaled, dkRoot);

        if (useCausalMasking) {
            for (let i = 0; i < seqLen; i++) {
                for (let j = i + 1; j < seqLen; j++) {
                    dScores[i * seqLen + j] = 0;
                }
            }
        }

        const dQ_h = new Float32Array(seqLen * headDim);

        for (let t = 0; t < seqLen; t++) {
            dQ_h.set(dotProduct(dScores.subarray(t * seqLen, (t + 1) * seqLen), K_h, seqLen, headDim), t * headDim);
        }
        
        const transpose_dScores = transpose2D(dScores, seqLen, seqLen);
        const dK_h = new Float32Array(seqLen * headDim);
        for (let k = 0; k < seqLen; k++) {
            dK_h.set(dotProduct(transpose_dScores.subarray(k * seqLen, (k + 1) * seqLen), Q_h, seqLen, headDim), k * headDim);
        }

        // write this head's contribution back into the FULL embedDim-wide buffers
        for (let t = 0; t < seqLen; t++) {
            dQ.set(dQ_h.subarray(t * headDim, (t + 1) * headDim), t * embedDim + headOffset);
            dK.set(dK_h.subarray(t * headDim, (t + 1) * headDim), t * embedDim + headOffset);
            dV.set(dV_h.subarray(t * headDim, (t + 1) * headDim), t * embedDim + headOffset);
        }
    }

    const transpose_Qw = transpose2D(Q_weights, embedDim, embedDim);
    const transpose_Kw = transpose2D(K_weights, embedDim, embedDim);
    const transpose_Vw = transpose2D(V_weights, embedDim, embedDim);

    const dX = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const fromQ = dotProduct(dQ.subarray(t * embedDim, (t + 1) * embedDim), transpose_Qw, embedDim, embedDim);
        const fromK = dotProduct(dK.subarray(t * embedDim, (t + 1) * embedDim), transpose_Kw, embedDim, embedDim);
        const fromV = dotProduct(dV.subarray(t * embedDim, (t + 1) * embedDim), transpose_Vw, embedDim, embedDim);
        for (let d = 0; d < embedDim; d++) {
            dX[t * embedDim + d] = fromQ[d] + fromK[d] + fromV[d]
        };
    }

    const {weightGrads, biasGrads} = accumulate_MHA_WeightsAndBiasGrads(dQ, dK, dV, dMhaOutput, mhaOutput, layerInput, weight_grads, bias_grads, embedDim, seqLen);

    return {
        delta: dX,
        weightGrads: weightGrads,
        biasGrads: biasGrads
    }

}

const jaccard = (arr1, arr2) => {
    const set1 = new Set(arr1);
    const set2 = new Set(arr2);

    const intersection = [...set1].filter(x => set2.has(x));
    const union = new Set([...set1, ...set2]);

    // ensure returned values are not negative
    return Math.abs(union.size === 0 ? 0 : intersection.length / union.size);
}

const SinusoidalPositionalEncoding = (input, embeddingDim, sequenceLength) => {
   if (input.length !== embeddingDim * sequenceLength) {
        throw new Error(
            `Sinusoidal positional encoding shape mismatch: input length ${input.length}, ` +
            `expected ${embeddingDim * sequenceLength}`
        );
    }

    const output = new Float32Array(input);

    for (let pos = 0; pos < sequenceLength; pos++) {
        const offset = pos * embeddingDim;

        let i = 0;

        // Unroll the embedding-dimension loop four times per iteration.
        for (; i <= embeddingDim - 4; i += 4) {
            const pairIndex = Math.floor(i / 2);
            const exponent = (2 * pairIndex) / embeddingDim;
            const angle = pos / Math.pow(10000, exponent);

            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);

            const pairIndex1 = Math.floor((i + 1) / 2);
            const exponent1 = (2 * pairIndex1) / embeddingDim;
            const angle1 = pos / Math.pow(10000, exponent1);
            output[offset + i + 1] += (i % 2 === 1) ? Math.sin(angle1) : Math.cos(angle1);

            const pairIndex2 = Math.floor((i + 2) / 2);
            const exponent2 = (2 * pairIndex2) / embeddingDim;
            const angle2 = pos / Math.pow(10000, exponent2);
            output[offset + i + 2] += (i % 2 === 0) ? Math.sin(angle2) : Math.cos(angle2);

            const pairIndex3 = Math.floor((i + 3) / 2);
            const exponent3 = (2 * pairIndex3) / embeddingDim;
            const angle3 = pos / Math.pow(10000, exponent3);
            output[offset + i + 3] += (i % 2 === 1) ? Math.sin(angle3) : Math.cos(angle3);
        }

        for (; i < embeddingDim; i++) {
            const pairIndex = Math.floor(i / 2);
            const exponent = (2 * pairIndex) / embeddingDim;
            const angle = pos / Math.pow(10000, exponent);

            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);
        }
    }

    return output;
}


const positionalDenseForward = (input, weights, biases, weightShape, seqLen, activationFunc, _modelID, _layerID, returnSequence = true) => {
    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }
    
    const [featureSize, units] = weightShape; // [featureSize, units]
    const returnSequenceEnabled = returnSequence !== false;
    const outputLength = returnSequenceEnabled ? units * seqLen : units;
    const activatedOutput = new Float32Array(outputLength);
    const z_values = new Float32Array(outputLength);

    for (let t = 0; t < seqLen; t++) {
        const input_featureOffset = t * featureSize;
        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

        const z_t = MatMul(input_feature, featureSize, units, weights, biases);

        const output = activationFunction[activationFunc](z_t);

        // when returnSequence is false only the last timestep is written out
        const writeOffset = returnSequenceEnabled ? t * units : (t === seqLen - 1 ? 0 : -1);
        if (writeOffset >= 0) {
            z_values.set(z_t, writeOffset);
            activatedOutput.set(output, writeOffset);
        }
    }

    return {
        activatedOutput: activatedOutput,
        z_values: z_values
    }
}

const positionalDenseBackward = (
    layerInput,
    layerOutput,
    zs,
    delta,
    weights,
    weightGrads,
    biasGrads,
    weightShape,
    seqLen,
    activationString,
    deltaAlreadyIncludesActivationDerivative = false,
    _modelID,
    _layerID,
    returnSequence = true
) => {
    const activationDerivative = {
        "relu": DReLu,
        "sigmoid": DSigmoid,
        "tanh": DTanh,
        "linear": DLinear
    };
    
    const [featureSize, units] = weightShape;
    const returnSequenceEnabled = returnSequence !== false;
    const expectedInputSize = featureSize * seqLen;
    // When only the last timestep is returned, the upstream delta and cached outputs have length `units`.
    const expectedOutputSize = returnSequenceEnabled ? units * seqLen : units;

    if (
        !Number.isInteger(seqLen) ||
        seqLen <= 0 ||
        !Number.isInteger(featureSize) ||
        featureSize <= 0 ||
        !Number.isInteger(units) ||
        units <= 0
    ) {
        throw new RangeError("Invalid positional dense sequence or weight shape");
    }
    if (
        layerInput.length < expectedInputSize ||
        layerOutput.length < expectedOutputSize ||
        zs.length < expectedOutputSize ||
        delta.length < expectedOutputSize ||
        weights.length < featureSize * units ||
        weightGrads.length < featureSize * units ||
        biasGrads.length < units
    ) {
        throw new RangeError("Positional dense backward input dimensions do not match the layer shape");
    }

    if (!deltaAlreadyIncludesActivationDerivative && activationString !== "softmax" && !activationDerivative[activationString]) {
        throw new TypeError(`Unsupported positional dense activation derivative: ${activationString}`);
    }

    const inputDelta = new Float32Array(expectedInputSize);
    const steps = returnSequenceEnabled ? seqLen : 1;

    for (let step = 0; step < steps; step++) {
        const t = returnSequenceEnabled ? step : seqLen - 1;
        const inputOffset = t * featureSize;
        // Cached/output buffers are trimmed when only the last timestep is returned.
        const outputOffset = returnSequenceEnabled ? t * units : 0;
        const activationDelta = delta.subarray(outputOffset, outputOffset + units);
        let deltaZ = activationDelta;

        if (!deltaAlreadyIncludesActivationDerivative) {
            if (activationString === "softmax") {
                deltaZ = DSoftmax(
                    layerOutput.subarray(outputOffset, outputOffset + units),
                    activationDelta
                );
            } else {
                deltaZ = element_wise_mul(
                    activationDerivative[activationString](zs.subarray(outputOffset, outputOffset + units)),
                    activationDelta
                );
            }
        }

        for (let i = 0; i < featureSize; i++) {
            let inputGradient = 0;
            const weightOffset = i * units;

            for (let j = 0; j < units; j++) {
                inputGradient += weights[weightOffset + j] * deltaZ[j];
                weightGrads[weightOffset + j] += layerInput[inputOffset + i] * deltaZ[j];
            }

            inputDelta[inputOffset + i] = inputGradient;
        }

        for (let j = 0; j < units; j++) {
            biasGrads[j] += deltaZ[j];
        }
    }

    return {
        delta: inputDelta,
        weightGrads,
        biasGrads
    };
}

module.exports = {
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Linear,
    DReLu,
    DSigmoid,
    DTanh,
    DSoftmax,
    DLinear,
    getEmbeddings,
    returnEmbeddings,

    DenseForward,
    DeltaMatMul,
    accumulateWeightsAndBiasGradsForConnectedLayer,
    fusedFinalDeltaProjector_ForDense,

    scale,
    SGD,
    Adam,
    RMSProp,

    ConvolveForward,
    ConvolveBackward,
    AccumulateWeightAndBiasGradsForConv,
    fusedFinalDeltaProjector_ForConv,

    transConvForward,
    transConvBackward,
    fusedFinalDeltaProjector_ForTransConv,

    MaxPooling,
    MaxPoolDelta,

    element_wise_mul,
    accumulate_element_wise_mul,
    scaleDiff,
    element_wise_sub,
    mse,
    mae,
    categorical_cross_entropy,
    sparse_categorical_cross_entropy,
    binary_cross_entropy,
    
    recurrentForward,
    recurrentBackward,

    gradientClipping,
    jaccard,

    CoreSimpleAttention,
    CoreSimpleAttentionBackward,

    CoreMultiHeadAttention,
    CoreMultiHeadAttentionBackward,

    element_wise_add,
    SinusoidalPositionalEncoding,
    
    computelayerNorm,
    computeLayerNormBackward,
    AccumulateGammaAndBetaGrads,

    positionalDenseForward,
    positionalDenseBackward,

}