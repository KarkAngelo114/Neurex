import * as THREE from "three";
import { FontLoader } from "three/addons/loaders/FontLoader.js";
import { TextGeometry } from "three/addons/geometries/TextGeometry.js";

const fontLoader = new FontLoader();
const reshapeFont = fontLoader.loadAsync(
    "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/fonts/helvetiker_regular.typeface.json"
);

// Returns the Z position for the next layer and advances state.currentZ.
// Matches the original layout: layers sit at depth/2 from their gap boundary.
export function allocateZ(state, depth = 0) {
    if (state.index > 0) state.currentZ += depth / 2;
    else state.currentZ = depth / 2;

    const centerZ = state.currentZ;
    state.currentZ += depth / 2 + state.baseGap;
    return centerZ;
}

// Creates a box mesh with an optional outline wireframe.
export const createCube = ({ width = 1, height = 1, depth = 1, color = 0x4f8cff, opacity = 0.8, outlineColor = null } = {}) => {
    const maxHeight = height > 2000 ? 2000 : height;
    const maxWidth = width > 2000 ? 2000 : width;
    const maxDepth = depth > 2000 ? 2000 : depth;

    const geometry = new THREE.BoxGeometry(maxWidth, maxHeight, maxDepth);
    const material = new THREE.MeshStandardMaterial({
        color,
        transparent: opacity < 1,
        opacity,
    });

    const mesh = new THREE.Mesh(geometry, material);

    if (outlineColor !== null) {
        const edges = new THREE.EdgesGeometry(geometry);
        const lineMaterial = new THREE.LineBasicMaterial({ color: outlineColor });
        const wireframe = new THREE.LineSegments(edges, lineMaterial);
        mesh.add(wireframe);
    }

    return mesh;
};

// Creates the wireframe box used as a sliding window indicator.
export function createSlidingWindow(width, height, depth, color) {
    const geom = new THREE.BoxGeometry(width, height, depth);
    const edges = new THREE.EdgesGeometry(geom);
    const lineMat = new THREE.LineBasicMaterial({ color, linewidth: 2 });
    const wireframe = new THREE.LineSegments(edges, lineMat);

    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.25 });
    const fill = new THREE.Mesh(geom, mat);
    wireframe.add(fill);

    return wireframe;
}

// Adds a text label on top of a reshape block.
export async function addEngravedLabel(parent, label, surfaceWidth, surfaceDepth) {
    const font = await reshapeFont;
    const fontSize = Math.min(surfaceWidth / (label.length * 1.8), surfaceDepth * 0.45);
    const textGeometry = new TextGeometry(label, {
        font,
        size: fontSize,
        depth: 0.04,
        curveSegments: 4,
        bevelEnabled: true,
        bevelThickness: 0.15,
        bevelSize: 0.01,
        bevelSegments: 2,
    });

    textGeometry.computeBoundingBox();
    const textWidth = textGeometry.boundingBox.max.x - textGeometry.boundingBox.min.x;
    textGeometry.translate(-textWidth / 2, 0, -fontSize / 2);
    textGeometry.rotateX(-Math.PI / 2);

    const engravedText = new THREE.Mesh(
        textGeometry,
        new THREE.MeshStandardMaterial({
            color: 0xffff0,
            roughness: 0.9,
            metalness: 0.1,
        })
    );
    engravedText.position.y = 1;
    engravedText.position.z = 0;
    engravedText.userData = parent.userData;
    parent.add(engravedText);
}

// Adds L1 parameter stats to a layer's tooltip data when the layer has weights.
export function addParameterStats(layer, layerData) {
    if (!layer.weights?.length) return;

    layerData.weight_L1 = globalThis.L1_Mean(layer.weights);
    layerData.bias_L1 = globalThis.L1_Mean(layer.biases);
}

// Clamps a number between min and max.
export function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
}
