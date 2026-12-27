const { MSE } = require("../loss_functions/metrics");

function mse() {
    return {
        type: "regression",
        run: (pred, acts) => {

            const mse = MSE(pred, acts);

            return {
                asRawValue: mse,
                asString: ` [MSE]: ${mse.toFixed(6)}`
            };
        }
    }
}

module.exports = mse;

