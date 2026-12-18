// Shared colors and layout values for the model visualizer.

export const COLORS = {
    conv: 0x4f8cff,
    convOutline: 0x00ffff,
    transConv: 0x00d52e,
    transConvOutline: 0x6af488,
    maxPool: 0xffae00,
    maxPoolOutline: 0xffae00,
    reshape: 0xffffff,
    connected: 0xff3300,
    positionalDense: 0xff3300,
    embedding: 0x9b51e0,
    embeddingOutline: 0xbb6bd9,
    recurrent: 0xff69b4,
    attention: 0x6b6d6e,
    attentionOutline: 0xf7fbfc,
    layerNorm: 0x8df78f,
    residual: 0x4a7c59,
    slidingWindow: 0xffffff,
    positionalInnerWindow: 0xffe066,
};

// Colors used by the layer list in the bottom nav.
export const LAYER_LIST_COLORS = {
    "Convolutional Layer": "#4f8cff",
    "Simple Attention": "#6b6d6e",
    "Multi Head Attention": "#6b6d6e",
    "Max Pooling": "#FFAE00",
    "Recurrent Cell": "#FF69B4",
    "Embedding Layer": "#BB6BD9",
    "Trans Convolution": "#00d52e",
    "Reshape": "#fbfffc",
    "Layer Normalization": "#8df78f",
    "Positional Dense": "#FF3300",
    "Residual Start": "#4A7C59",
    "Residual End": "#4A7C59",
    "Connected Layer": "#FF3300",
};

// Layout spacing is measured along the model's Z axis.
export const BASE_GAP = 18;
// Increases separation as layer input/output shapes (and their visuals) get larger.
export const LAYER_GAP_PER_SIZE_UNIT = 0.5;
export const MAX_LAYER_GAP_CLEARANCE = 36;
// Keeps each heatmap plane visibly detached from the layer face.
export const HEATMAP_LAYER_CLEARANCE = 10;
export const DEFAULT_LAYER_COLOR = "#FF3300";
