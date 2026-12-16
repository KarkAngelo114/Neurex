// Updates all animated layer indicators for the current frame.

// Steps the outer positional dense window per timestep and slides the inner
// window across the current parent window.
function updatePositionalDense(item, elapsedTime) {
    const { outerWindow, innerWindow, boundsW, seqLen, outerW, innerW } = item;

    // Keep the wider parent window inside the layer as it advances per timestep.
    const outerStep = Math.floor(elapsedTime * 1.5) % seqLen;
    const outerTravel = Math.max(0, boundsW - outerW);
    const outerX = -boundsW / 2 + outerW / 2 + (outerTravel / Math.max(1, seqLen - 1)) * outerStep;
    outerWindow.position.set(outerX, 0, 0);

    // Give the child window enough time to traverse the wider parent window.
    const innerSteps = 4;
    const innerStep = Math.floor(elapsedTime * 6) % innerSteps;
    const travel = Math.max(0, outerW - innerW);
    const innerX = innerSteps > 1 ? -(travel / 2) + (travel / (innerSteps - 1)) * innerStep : 0;
    innerWindow.position.set(innerX, 0, 0);
}

function updateAttention(item, elapsedTime) {
    const { attentionGroup, boundsW, boundsH, boundsD, seqLen } = item;
    const { queryMarkers, keyMarkers, echoColumns } = attentionGroup.userData;

    const cellW = boundsW / seqLen;
    const cellH = boundsH / seqLen;

    const stepsPerSecond = 10;
    const totalSteps = seqLen;

    // Discrete step index - jumps instantly, no easing/tweening
    const step = Math.floor(elapsedTime * stepsPerSecond) % totalSteps;

    const startX = -boundsW / 2 + cellW / 2;
    const startY = boundsH / 2 - cellH / 2;

    const stepX = startX + step * cellW;

    // 1. Move the query column in discrete, pixel-y jumps (left -> right)
    queryMarkers.forEach((m, idx) => {
        const posY = startY - idx * cellH;
        m.position.set(stepX, posY, 0);
    });

    // 1b. Move the key row in discrete, pixel-y jumps (top -> bottom).
    const stepY = startY - step * cellH;
    keyMarkers.forEach((m, idx) => {
        const posX = startX + idx * cellW;
        m.position.set(posX, stepY, 0);
    });

    // 2. Spawn a new independent echo column whenever the step changes
    if (step !== attentionGroup.userData.lastStep) {
        attentionGroup.userData.lastStep = step;

        const poolIdx = attentionGroup.userData.nextEcho % echoColumns.length;
        attentionGroup.userData.nextEcho++;

        const echoGroup = echoColumns[poolIdx];
        echoGroup.visible = true;
        echoGroup.userData.active = true;
        echoGroup.userData.spawnTime = elapsedTime;
        echoGroup.userData.startX = stepX;

        echoGroup.children.forEach((m, idx) => {
            const posY = startY - idx * cellH;
            m.position.set(stepX, posY, 0);
            m.material.opacity = 0.9;
        });
    }

    // 3. Animate all active echo columns: fly along local +Z, fade out.
    const travelDuration = 1.2;
    const travelDistanceZ = boundsD * 6;

    echoColumns.forEach(echoGroup => {
        if (!echoGroup.userData.active) return;

        const age = elapsedTime - echoGroup.userData.spawnTime;
        const t = age / travelDuration;

        if (t >= 1) {
            echoGroup.visible = false;
            echoGroup.userData.active = false;
            return;
        }

        const z = t * travelDistanceZ;
        const fadeOpacity = 0.9 * (1 - t);

        echoGroup.children.forEach(m => {
            m.position.z = z;
            m.material.opacity = fadeOpacity;
        });
    });
}

function updateSlidingWindow(item, elapsedTime) {
    const { windowMesh, boundsW, boundsH, winW, winH, strideX, strideY } = item;

    const maxStepsX = Math.max(1, Math.floor((boundsW - winW) / strideX) + 1);
    const maxStepsY = Math.max(1, Math.floor((boundsH - winH) / strideY) + 1);
    const totalSteps = maxStepsX * maxStepsY;

    const step = Math.floor(elapsedTime * 10) % totalSteps;
    const stepX = step % maxStepsX;
    const stepY = Math.floor(step / maxStepsX);

    const startX = -boundsW / 2 + winW / 2;
    const startY = boundsH / 2 - winH / 2;

    const posX = startX + stepX * strideX;
    const posY = startY - stepY * strideY;

    windowMesh.position.set(posX, posY, 0);
}

export function updateAnimations(animatedLayers, elapsedTime) {
    animatedLayers.forEach(item => {
        if (item.type === "rnn") {
            const { recurrenceLoop } = item;
            if (recurrenceLoop) {
                // slow spin
                recurrenceLoop.children.forEach(loop => {
                    loop.rotation.z = elapsedTime * 1.5;
                });
            }
        } else if (item.type === "attention") {
            updateAttention(item, elapsedTime);
        } else if (item.type === "positionalDense") {
            updatePositionalDense(item, elapsedTime);
        } else {
            updateSlidingWindow(item, elapsedTime);
        }
    });
}
