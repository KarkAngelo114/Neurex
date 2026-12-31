
const { red, reset } = require('../color-code');
const errFlags = require('../err_flags');
const { ApplySGD, ApplyAdam, ApplyRMSProp } = require('../core/bindings');
const { createTensorBuffer } = require('../utils/utils');


module.exports = {
    SGD: (momentum = 0.9) => {
        // Name the inner function sgd
        return function SGD(data) {
            const {
                learning_rate,
                batchSize = 1,
                modelID,
                layerData,
                layerID
            } = data;

            const weights = layerData.weights;
            const biases = layerData.biases;
            const weightGrads = layerData.weightGrads;
            const biasGrads = layerData.biasGrads;
            const useBias = layerData.useBias;

            const weight_velocity = layerData.weights_velocity || createTensorBuffer([weights.length], {prefilledWith:"zeroes"}).data;
            const bias_velocity = layerData.bias_velocity || createTensorBuffer([biases.length], {prefilledWith:"zeroes"}).data;
            
            if (weights.length !== weightGrads.length ||
                (useBias && (!biases || !biasGrads || biases.length !== biasGrads.length))) {
                console.error("SGD: Params and grads size mismatch");
                throw new Error(errFlags.UNEQUAL_SIZE);
            }

            const result = ApplySGD(
                weights,
                weightGrads,
                weight_velocity,
                biases,
                biasGrads,
                bias_velocity,
                learning_rate,
                momentum,
                batchSize,
                useBias,
                modelID,
                layerID
            );

            
            
            layerData.weights_velocity = result?.weightVelocity || weight_velocity;
            if (useBias) layerData.bias_velocity = result?.biasVelocity || bias_velocity;
            

            return {
                weights: result?.weights || weights,
                biases: result?.biases || biases,
            };
        };
    },

    Adam: (beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) => {
        // Name the inner function adam
        return function Adam(data) {

            const {
                learning_rate,
                batchSize = 1,
                modelID,
                layerData,
                layerID
            } = data;

            const weights = layerData.weights;
            const biases = layerData.biases;
            const weightGrads = layerData.weightGrads;
            const biasGrads = layerData.biasGrads;
            const useBias = layerData.useBias;

            if (weights.length !== weightGrads.length ||
                (useBias && (!biases || !biasGrads || biases.length !== biasGrads.length))) {
                console.error("SGD: Params and grads size mismatch");
                throw new Error(errFlags.UNEQUAL_SIZE);
            } 

            const state_M_weights = layerData.state_M_weights || createTensorBuffer([weights.length], {prefilledWith:"zeroes"}).data;
            const state_V_weights = layerData.state_V_weights || createTensorBuffer([weights.length], {prefilledWith:"zeroes"}).data;
            const state_M_bias = layerData.state_M_bias || createTensorBuffer([biases.length], {prefilledWith:"zeroes"}).data;
            const state_V_bias = layerData.state_V_bias || createTensorBuffer([biases.length], {prefilledWith:"zeroes"}).data;

            let state_t = layerData.state_t || 0;
            state_t += 1;

            const res = ApplyAdam(weights, weightGrads, biases, biasGrads, state_M_weights, state_M_bias, state_V_weights, state_V_bias, state_t, learning_rate, beta1, beta2, epsilon, batchSize, useBias, modelID, layerID);
            layerData.state_M_weights = res?.m_weights || state_M_weights;
            layerData.state_V_weights = res?.v_weights || state_V_weights;
            layerData.state_M_bias = res?.m_biases || state_M_bias;
            layerData.state_V_bias = res?.v_biases || state_V_bias;

            return {
                weights: res?.weights || weights,
                biases: res?.biases || biases,
            };
        };
    },

    RMSprop: (decayRate = 0.9, epsilon = 1e-8) => {
        
        return function RMSprop(data) {
            const {
                learning_rate,
                batchSize = 1,
                modelID,
                layerData,
                layerID
            } = data;

            const weights = layerData.weights;
            const biases = layerData.biases;
            const weightGrads = layerData.weightGrads;
            const biasGrads = layerData.biasGrads;
            const useBias = layerData.useBias;

            if (weights.length !== weightGrads.length ||
                (useBias && (!biases || !biasGrads || biases.length !== biasGrads.length))) {
                console.error("SGD: Params and grads size mismatch");
                throw new Error(errFlags.UNEQUAL_SIZE);
            }

            const sqAvg_weights = layerData.sqAvg_weights || createTensorBuffer([weights.length], {prefilledWith:"zeroes"}).data;
            const sqAvg_biases = layerData.sqAvg_biases || createTensorBuffer([biases.length], {prefilledWith:"zeroes"}).data;


            const res = ApplyRMSProp(weights, weightGrads, biases, biasGrads, sqAvg_weights, sqAvg_biases, learning_rate, epsilon, decayRate, batchSize, useBias, modelID, layerID);
            layerData.sqAvg_weights = res?.sqAvg_weights || sqAvg_weights;
            layerData.sqAvg_biases = res?.sqAvg_biases || sqAvg_biases;
            
            return {
                weights: res?.weights || weights,
                biases: res?.biases || biases,
            };
        }
    }
};