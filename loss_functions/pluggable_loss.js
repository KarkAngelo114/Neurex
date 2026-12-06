const {sparse_categorical_cross_entropy, element_wise_sub, mse, element_wise_mul, drelu, dsigmoid, dtanh, dlinear, dsoftmax} = require('../core/bindings/entry');
const { categorical_cross_entropy } = require('../core/bindings');
const errFlags = require("../err_flags");
const { createTensorBuffer } = require('../utils/utils');
const UUID = require('crypto');

const SparseCategoricalCrossEntropy = (ignore_index = null,  epsilon = 1e-15) => {
    return {
        name: "SparseCategoricalCrossEntropy",
        run: (data) => {
            const preds = data.predictions; // predictions
            const indexes = data.actuals; // index are the target labels

            // an index (target label) must not be greater than the logits vector length to avoid out-of-bounds modification
            if (Math.max(...indexes) > preds.length) {
                console.error("[Error] An index must not be greater than the vector length. Check how many classes you have and output size of your model.");
                console.log(`Vector size: ${preds.length} but an index value "${Math.max(...indexes)}" was found.`);
                throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
            }

            if (indexes.some(v => v < 0)) {
                console.error("The indexes array has a negative number")
                throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            }

            // compute loss
            const loss = sparse_categorical_cross_entropy(preds, indexes, epsilon, ignore_index);

            // get the output layer delta
            for (let i = 0; i < indexes.length; i++) {
                if (ignore_index && indexes[i] == ignore_index) continue;

                preds[indexes[i]] -= 1;
            }

            if (Number.isNaN(loss)) {
                console.error("\n[ERROR] Loss calculation resulted in NaN.");
                throw new Error(errFlags.NAN_ERR);
            }

            if (preds.some(v => Number.isNaN(v))) {
                console.error("NaN is detect in the delta vector");
                throw new Error(errFlags.NAN_ERR);
            }

            return {
                output: preds,
                loss: loss
            }
        }
    }
}

const CategoricalCrossEntropy = (epsilon = 1e-15) => {
    return {
        name:"CategoricalCrossEntropy",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const modelID = data?.modelID || UUID.randomUUID();

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using categorical cross entropy, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR)
            }

            const output = element_wise_sub(pred, acts, modelID, "categorical_cross_entropy_loss");

            const loss = categorical_cross_entropy(pred, acts, epsilon);

            return {
                output: output,
                loss: loss
            }

        }
    }
}

const BinaryCrossEntropy = (epsilon = 1e-15) => {
    return {
        name:"BinaryCrossEntropy",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const modelID = data?.modelID || UUID.randomUUID();

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using binary cross entropy, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR);
            }


            const output = element_wise_sub(pred, acts, modelID, "categorical_cross_entropy_loss");

            const loss = categorical_cross_entropy(pred, acts, epsilon);

            return {
                output: output,
                loss: loss
            }
        }
    }
}

const MeanSquaredError = () => {
    return {
        name: "MSE",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;
            const activationFunc = data.activationFunc;
            const modelID = data?.modelID || UUID.randomUUID();
            const zs = data.zs;
            let output = new Float32Array(pred.length);

            if (pred.length != acts.length) {
                console.error(`[ERROR] Array size of ${pred.length} is not compatible with array size of ${acts.length}. When using MSE, ensure buffer sizes of target values are match with what your model is expect to produce. `);
                throw new Error(errFlags.SHAPE_ERR)
            }


            const derivatives = {
                "relu": drelu,
                "sigmoid": dsigmoid,
                "tanh": dtanh,
                "linear":dlinear,
            }

            /**
             * 
             * For MSE, dL/dpred[i] is 2 / n * (pred[i] - act[i]).
             */

            const loss = mse(pred, acts);

            //first: (pred[i] - act[i])
            let partial = element_wise_sub(pred, acts, modelID, "mse-partial-vector");

            // then:  2 / N (partial[i])
            for (let i = 0; i < partial.length; i++) {
                partial[i] *= 2 / pred.length;
            }


            if (!activationFunc || activationFunc === "linear") {
                
                const d_z = createTensorBuffer([pred.length], {prefilledWith:"ones"}).data;

                output = element_wise_mul(partial, d_z, modelID, 'mse-final-delta');
            }
            else {

                if (activationFunc.toLowerCase() === 'softmax') {
                    output = dsoftmax(pred, partial);
                }
                else {
                    const d_z = derivatives[activationFunc.toLowerCase()](zs, modelID, "mse-derivative");
                    output = element_wise_mul(partial, d_z, modelID, 'mse-final-delta');
                }

            }

            return {
                output: output,
                loss: loss
            }

        }
    }
}

module.exports = {
    SparseCategoricalCrossEntropy,
    CategoricalCrossEntropy,
    BinaryCrossEntropy,
    MeanSquaredError,
}