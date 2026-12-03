const Neurex = require("../../core/core");


const LiteVGGNet  = async (freezeWeights) => {
    const model = new Neurex();

    await model.loadSavedModel(`./neurex/applications/models/LiteVGGNet.nrx`, {
        showLog: false,
        freezeWeights: freezeWeights
    });

    return model.get_model_config();
};

module.exports = {
    LiteVGGNet
}