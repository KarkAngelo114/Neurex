const { rMSE: rmse } = require("../loss_functions/metrics");

function rMSE() {
    return {
        type: "regression",
        run: (pred, acts) => {

            const _rmse = rmse(pred, acts);

            return {
                asRawValue: _rmse,
                asString: ` [RMSE]: ${_rmse.toFixed(6)}`
            };
        }
    }
}

module.exports = rMSE;

