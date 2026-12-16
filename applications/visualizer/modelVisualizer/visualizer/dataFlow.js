import * as THREE from "three";

const PARTICLE_COUNT_PER_GAP = 30;
const FLOW_SPEED = 15; // Speed of tensor data flow

// Creates cyan particle streams between consecutive rendered layers.
export function createDataFlowParticles(animatedLayers) {
    const particleGroup = new THREE.Group();

    for (let i = 0; i < animatedLayers.length - 1; i++) {
        const sourceCube = animatedLayers[i].parentCube;
        const targetCube = animatedLayers[i + 1].parentCube;

        const sourceZ = sourceCube.position.z;
        const targetZ = targetCube.position.z;
        const gapDistance = targetZ - sourceZ;

        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(PARTICLE_COUNT_PER_GAP * 3);
        const offsets = new Float32Array(PARTICLE_COUNT_PER_GAP);

        const sourceBounds = animatedLayers[i];

        for (let p = 0; p < PARTICLE_COUNT_PER_GAP; p++) {
            // Randomize X and Y within the bounds of the source layer
            const x = (Math.random() - 0.5) * sourceBounds.boundsW;
            const y = (Math.random() - 0.5) * sourceBounds.boundsH;

            positions[p * 3] = x;
            positions[p * 3 + 1] = y;
            positions[p * 3 + 2] = sourceZ;

            offsets[p] = Math.random(); // Stagger start positions along the gap
        }

        geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));

        const material = new THREE.PointsMaterial({
            color: 0x00ffff,
            size: 0.9,
            transparent: true,
            opacity: 0.7,
            blending: THREE.AdditiveBlending,
        });

        const points = new THREE.Points(geometry, material);
        points.userData = {
            sourceZ,
            gapDistance,
            particleCount: PARTICLE_COUNT_PER_GAP,
            offsets,
        };

        particleGroup.add(points);
    }

    return particleGroup;
}

// Moves each particle along its gap using modulo wrap-around.
export function updateDataFlowParticles(dataFlowGroup, elapsedTime) {
    dataFlowGroup.children.forEach(points => {
        const positions = points.geometry.attributes.position.array;
        const { sourceZ, gapDistance, particleCount, offsets } = points.userData;

        for (let i = 0; i < particleCount; i++) {
            const progress = ((elapsedTime * FLOW_SPEED + offsets[i] * gapDistance) % gapDistance) / gapDistance;
            positions[i * 3 + 2] = sourceZ + progress * gapDistance;
        }

        points.geometry.attributes.position.needsUpdate = true;
    });
}
