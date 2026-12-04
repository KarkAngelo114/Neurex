const {sparse_categorical_cross_entropy, element_wise_sub} = require('../core/bindings/entry');
const { categorical_cross_entropy } = require('../core/bindings');
const errFlags = require("../err_flags");

const SparseCategoricalCrossEntropy = (ignore_index = null) => {
    return {
        name: "SparseCategoricalCrossEntropy",
        run: (data) => {
            const logits = data.predictions; // logits are the predctions
            const indexes = data.actuals; // index are the target labels

            // if (Math.max(...indexes) > logits.length || Math.max(...indexes) < logits.length) {
            //     console.log(Math.max(...indexes), logits.length)
            //     console.error("Output layer mismatch");
            //     throw new Error(errFlags.ERR_TENSOR_SHAPE_INCOMPATIBLE);
            // }

            if (indexes.some(v => v < 0)) {
                console.error("The indexes array has a negative number")
                throw new Error(errFlags.NEGATIVE_NUMBER_ARGUMENT);
            }

            for (let i = 0; i < indexes.length; i++) {
                if (ignore_index && indexes[i] == ignore_index) continue;

                logits[indexes[i]] -= 1;
            }

            const loss = sparse_categorical_cross_entropy(logits, indexes);

            return {
                output: logits,
                loss: loss
            }
        }
    }
}

const CategoricalCrossEntropy = () => {
    return {
        name:"CategoricalCrossEntropy",
        run: (data) => {
            const pred = data.predictions;
            const acts = data.actuals;

            const output = element_wise_sub(pred, acts, modelID, "categorical_cross_entropy_loss");

            const loss = categorical_cross_entropy(pred, acts);

            return {
                output: output,
                loss: loss
            }

        }
    }
}

module.exports = {
    SparseCategoricalCrossEntropy,
    CategoricalCrossEntropy
}