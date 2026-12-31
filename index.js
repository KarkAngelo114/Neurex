const Neurex = require('./core');
const CsvDataHandler = require('./preprocessor/CsvDataHandler');
const {MinMaxScaler} = require('./preprocessor/normalizer');
const Layers = require('./layers');
const {OneHotEncoded, IntegerLabeling, BinaryLabeling} = require('./preprocessor/label_encoder');
const split_dataset = require('./preprocessor/split');
const RegressionMetrics = require('./metrics/regression_metrics');
const ClassificationMetrics = require('./metrics/classification_metrics');
const { load_images_from_directory, load_single_image, load_multiple_images } = require('./preprocessor/imagery');
const { element_wise_mul, element_wise_sub, scaleDiff, jaccard, Relu, Sigmoid, Tanh, Softmax, Linear  } = require('./core/bindings/float32Ops');
const { OpenCL_detectGPU } = require('./gpu/gpu_init');
const { simpleNeuralNetwork, simpleCNN, vanillaRNN, GPT_Block, VGG16, LiteVGGNet: LiteVGGNetTemplate } = require('./applications/templates');
const { Encode, buildVocab, buildWord2Id, tokenize, BPE_text_tokenizer,  } = require('./preprocessor/tokenizer');
const { stepDecay, exponentialDecay, cosineAnnealing, reduceOnPlateau } = require('./schedulers');
const { SGD, Adam, RMSprop } = require('./optimizers');
const { lossVisualizer } = require('./applications/visualizer/lossVisualizer');
const { lossLandscapeVisualizer } = require('./applications/visualizer/lossLandscapeVisualizer');
const { modelVisualizer } = require('./applications/visualizer/modelVisualizer');
const { clipGradient } = require('./normalizers');
const { mnist_digits, HousingDataset } = require('./applications/datasets');
const { createTensorBuffer } = require('./utils/utils');
const { setComputeBackend, OpenCLFindDedicatedDevice } = require('./gpu/modeSelector');
const { LiteVGGNet } = require('./applications/models');
const { SparseCategoricalCrossEntropy, CategoricalCrossEntropy, MeanSquaredError, BinaryCrossEntropy, MeanAbsoluteError } = require('./loss_functions/pluggable_loss');
const { init, _UpdateWeightsAndBiases, _ReadWeightAndBiasGradients } = require('./core/bindings/entry');
const exportToOnnx = require('./core/exporters/onnx/onnx-exporter');
const { exportToJSON } = require('./core/exporters/toJson');
const BinaryAccuracy = require('./metrics/BinaryAccuracy');
const SparseCategoricalAccuracy = require('./metrics/SparseCategoricalAccuracy');
const CategoricalAccuracy = require('./metrics/CategoricalAccuracy');
const mse = require('./metrics/MSE');
const rMSE = require('./metrics/rMSE');



module.exports= {
    Neurex,
    CsvDataHandler,
    MinMaxScaler,
    Layers,
    losses: {
        SparseCategoricalCrossEntropy,
        CategoricalCrossEntropy,
        MeanSquaredError,
        BinaryCrossEntropy,
        MeanAbsoluteError,
    },
    applications: {
        models: {
            LiteVGGNet
        },
        visualizers: {
            lossLandscapeVisualizer,
            lossVisualizer,
            modelVisualizer
        }
    },
    templates: {
        simpleNeuralNetwork,
        simpleCNN,
        vanillaRNN,
        GPT_Block,
        VGG16,
        LiteVGGNet: LiteVGGNetTemplate
    },
    gradientNormalizers: {
        clipGradient
    },
    optimizers: {
        SGD,
        Adam,
        RMSprop,
    },
    schedulers: {
        stepDecay,
        exponentialDecay,
        cosineAnnealing,
        reduceOnPlateau,
    },
    metrics: {
        RegressionMetrics,
        ClassificationMetrics,
        BinaryAccuracy,
        SparseCategoricalAccuracy,
        CategoricalAccuracy,
        mse,
        rMSE
    },
    preprocessors: {
        OneHotEncoded,
        IntegerLabeling,
        BinaryLabeling,
        split_dataset,
        load_images_from_directory,
        load_single_image,
        load_multiple_images,
        tokenize,
        buildWord2Id,
        buildVocab,
        Encode,
        BPE_text_tokenizer
    },
    math: {
        element_wise_mul,
        element_wise_sub,
        scaleDiff,
        relu: Relu,
        sigmoid: Sigmoid,
        tanh: Tanh,
        softmax: Softmax,
        linear: Linear,
        jaccard
    },
    datasets: {
        mnist_digits,
        HousingDataset
    },
    tensors: {
        createTensorBuffer
    },
    utils: {
        OpenCL_detectGPU,
        init,
        _UpdateWeightsAndBiases,
        _ReadWeightAndBiasGradients
    },
    backend: {
        setComputeBackend
    },
    devices: {
        OpenCLFindDedicatedDevice
    },
    beta: {
        exportToOnnx
    },
    exporters: {
        exportToJSON,
    }
}