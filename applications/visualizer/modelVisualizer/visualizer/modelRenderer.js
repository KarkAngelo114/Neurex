import * as THREE from "three";
import { BASE_GAP } from "./constants.js";
import { createDataFlowParticles } from "./dataFlow.js";
import { addOutputHeatmap } from "./helpers.js";

import { renderSpatial } from "./layers/spatial.js";
import { renderReshape } from "./layers/reshape.js";
import { renderConnected } from "./layers/connected.js";
import { renderPositionalDense } from "./layers/positionalDense.js";
import { renderEmbedding } from "./layers/embedding.js";
import { renderRecurrent } from "./layers/recurrent.js";
import { renderAttention } from "./layers/attention.js";
import { renderLayerNorm } from "./layers/layerNorm.js";
import { renderResidualStart, renderResidualEnd } from "./layers/residual.js";

// Maps layer_name to its visual renderer.
const LAYER_RENDERERS = {
    "Convolutional Layer": renderSpatial,
    "Max Pooling": renderSpatial,
    "Trans Convolution": renderSpatial,
    "Reshape": renderReshape,
    "Connected Layer": renderConnected,
    "Positional Dense": renderPositionalDense,
    "Embedding Layer": renderEmbedding,
    "Recurrent Cell": renderRecurrent,
    "Simple Attention": renderAttention,
    "Multi Head Attention": renderAttention,
    "Layer Normalization": renderLayerNorm,
    "Residual Start": renderResidualStart,
    "Residual End": renderResidualEnd,
};

// Clears the scene and renders every layer in the model in order.
export function renderModel(layerData, { modelGroup, gridHelper, controls, enableOutputLayerAsHeatMap }) {
    modelGroup.traverse(object => {
        if (object.userData?.outputHeatmapTexture) {
            object.userData.outputHeatmapTexture.dispose();
            object.userData.outputHeatmapGeometry?.dispose();
            object.userData.outputHeatmapMaterial?.dispose();
        }
    });
    modelGroup.clear();

    const animatedLayers = [];
    const state = {
        index: 0,
        currentZ: 0,
        baseGap: BASE_GAP,
        modelGroup,
        animatedLayers,
        residualStack: [],
    };

    layerData.forEach((layer, index) => {
        const renderer = LAYER_RENDERERS[layer.layer_name];
        if (!renderer) return;

        state.index = index;
        const shapeDimensions = [...(layer.inputShape || []), ...(layer.outputShape || [])]
            .filter(value => Number.isFinite(value) && value > 0);
        state.currentFootprint = Math.min(224, Math.max(0, ...shapeDimensions));

        const layerMesh = renderer(layer, state);
        if (
            enableOutputLayerAsHeatMap &&
            layerMesh &&
            layer.layer_name !== "Reshape" &&
            layer.layer_name !== "Residual Start" &&
            layer.layer_name !== "Residual End" &&
            layer.layer_name !== "Sinusoidal Encoding"
        ) {
            const outputHeatmap = addOutputHeatmap(layerMesh, layer);
            if (outputHeatmap) modelGroup.add(outputHeatmap);
        }
    });

    // Position the grid floor below the tallest input shape.
    let maxHeight = 0;
    layerData.forEach(l => {
        if (l.inputShape) maxHeight = Math.max(maxHeight, l.inputShape[0] || 0);
    });
    gridHelper.position.y = -Math.max(20, maxHeight / 2 + 10);

    // Generate new connection particles
    const dataFlowGroup = createDataFlowParticles(animatedLayers);
    modelGroup.add(dataFlowGroup);

    const box = new THREE.Box3().setFromObject(modelGroup);
    const center = new THREE.Vector3();
    box.getCenter(center);

    controls.target.copy(center);
    controls.update();

    return { animatedLayers, dataFlowGroup };
}
