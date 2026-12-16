import * as THREE from "three";

// Creates the stepped query/key markers and echo pool used by attention layers.
export function createAttentionGridMarkers(width, height, depth, seqLen) {
    const group = new THREE.Group();
    const cellW = width / seqLen;
    const cellH = height / seqLen;
    const cubeGeo = new THREE.BoxGeometry(cellW * 0.5, cellH * 0.5, depth + 0.2);

    // Stepped query column: one vertical strip of markers that jumps
    // one cell to the right every timestep (pixel-y, not eased).
    const queryMat = new THREE.MeshBasicMaterial({ color: 0xf7fbfc });
    const queryMarkers = [];
    for (let i = 0; i < seqLen; i++) {
        const mesh = new THREE.Mesh(cubeGeo, queryMat);
        group.add(mesh);
        queryMarkers.push(mesh);
    }

    // Stepped key row: one horizontal strip of markers that jumps
    // one cell downward every timestep.
    const keyMat = new THREE.MeshBasicMaterial({ color: 0xf7fbfc });
    const keyMarkers = [];
    for (let j = 0; j < seqLen; j++) {
        const mesh = new THREE.Mesh(cubeGeo, keyMat);
        group.add(mesh);
        keyMarkers.push(mesh);
    }

    // Pool of "echo" columns spawned when the query column steps.
    const echoPoolSize = Math.max(seqLen * 2, 6);
    const echoColumns = [];
    for (let e = 0; e < echoPoolSize; e++) {
        const echoGroup = new THREE.Group();
        const markers = [];
        for (let i = 0; i < seqLen; i++) {
            const echoMat = new THREE.MeshBasicMaterial({
                color: 0x00ffff,
                transparent: true,
                opacity: 0,
            });
            const mesh = new THREE.Mesh(cubeGeo, echoMat);
            echoGroup.add(mesh);
            markers.push(mesh);
        }
        echoGroup.visible = false;
        echoGroup.userData = { active: false, spawnTime: 0, startX: 0 };
        group.add(echoGroup);
        echoColumns.push(echoGroup);
    }

    group.userData = {
        queryMarkers,
        keyMarkers,
        echoColumns,
        nextEcho: 0,
        lastStep: -1,
    };
    return group;
}

// Creates one semi-circle arch per attention head.
export function createMultiHeadArches(width, height, numHeads) {
    const group = new THREE.Group();
    const spacing = width / (numHeads + 1);
    const archRadius = spacing * 0.4;

    for (let i = 0; i < numHeads; i++) {
        const curve = new THREE.EllipseCurve(0, 0, archRadius, archRadius * 1.5, 0, Math.PI, false, 0);
        const points = curve.getPoints(30);
        const geometry = new THREE.BufferGeometry().setFromPoints(points);
        const material = new THREE.LineBasicMaterial({ color: 0x00ffff });
        const arc = new THREE.Line(geometry, material);

        const posX = -width / 2 + spacing * (i + 1);
        arc.position.set(posX, height / 2, 0);
        group.add(arc);
    }
    return group;
}

// Creates circular recurrence loops with an arrow marker for recurrent cells.
export function createRecurrenceLoop(width, height, depth) {
    const group = new THREE.Group();
    const radius = Math.max(height, depth) * 0.75;
    const loops = Math.min(Math.max(Math.floor(width / 6), 2), 4);
    const spacing = width / (loops + 1);

    for (let i = 0; i < loops; i++) {
        const loop = new THREE.Group();

        // Continuous 2D circular path
        const curve = new THREE.EllipseCurve(0, 0, radius, radius, 0, Math.PI * 2, false, 0);
        const points = curve.getPoints(80);
        const geometry = new THREE.BufferGeometry().setFromPoints(points);
        const material = new THREE.LineBasicMaterial({ color: 0x00ffff });
        const circle = new THREE.LineLoop(geometry, material);

        // Cone arrow placed at top of the loop
        const arrowGeom = new THREE.ConeGeometry(0.35, 1.0, 8);
        const arrowMat = new THREE.MeshBasicMaterial({ color: 0x00ffff });
        const arrow = new THREE.Mesh(arrowGeom, arrowMat);
        arrow.position.set(0, radius, 0);
        arrow.rotation.z = -Math.PI / 2;

        loop.add(circle);
        loop.add(arrow);

        // Offset center so bottom portion clips into mesh top boundary
        loop.position.x = -width / 2 + spacing * (i + 1);
        loop.position.y = height / 2 - radius * 0.35;

        group.add(loop);
    }

    return group;
}
