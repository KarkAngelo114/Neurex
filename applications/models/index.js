const Neurex = require("../../core/core");
const path = require("path");


const LiteVGGNet  = async (freezeWeights) => {
    const model = new Neurex();

    await model.loadSavedModel(path.join(__dirname, "LiteVGGNet.nrx"), {
        showLog: false,
        freezeWeights: freezeWeights
    });

    return model.get_model_config();
};

module.exports = {
    LiteVGGNet
}