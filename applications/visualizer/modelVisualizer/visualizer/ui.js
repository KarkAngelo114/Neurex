import * as THREE from "three";
import { LAYER_LIST_COLORS, DEFAULT_LAYER_COLOR } from "./constants.js";

// Updates the input shape and layer count in the bottom nav.
export function updateHud(data) {
    document.getElementById("inputShape").innerText = `[${data.inputShape}]`;
    document.getElementById("numLayers").innerText = data.layers.length;
}

// Renders the layer legend list with a color swatch per layer.
export function listLayers(layers, listElement) {
    listElement.innerHTML = "";

    layers.forEach(layer => {
        const p = document.createElement("p");
        const color = LAYER_LIST_COLORS[layer.layer_name] || DEFAULT_LAYER_COLOR;

        p.innerHTML = `
             <span style = "display: flex; justify-content: flex-start; gap: 10px; align-items: center; width: 100%; flex-wrap: no-wrap">
                <p style = "height: 10px; width: 10px; background-color: ${color}"></p>
                <p>${layer.layer_name}</p>
            </span>
        `;

        listElement.appendChild(p);
    });
}

// Builds the hover tooltip HTML for a layer mesh.
export function formatTooltip(object) {
    return `
        <strong>${object.userData.name}</strong><br/>
        <p>Description: ${object.userData.desc}</p>
        <p>Input Shape: ${JSON.stringify(object.userData.inputShape)}</p>
        <p>Output Shape: ${JSON.stringify(object.userData.outputShape)}</p>
        <p>Weight L1: ${object.userData?.weight_L1 || "Non-parametric"}</p>
        <p>Bias L1: ${object.userData?.bias_L1 || "Non-parametric"}</p>
    `;
}

// Tracks pointer position for raycasting and places the tooltip near the cursor.
export function createPointerController(viewer, tooltip) {
    const mouse = new THREE.Vector2();

    viewer.addEventListener("pointermove", event => {
        const rect = viewer.getBoundingClientRect();

        mouse.x = ((event.clientX - rect.left) / viewer.clientWidth) * 2 - 1;
        mouse.y = -((event.clientY - rect.top) / viewer.clientHeight) * 2 + 1;

        tooltip.style.left = `${event.clientX + 12}px`;
        tooltip.style.top = `${event.clientY + 12}px`;
    });

    return { mouse };
}
