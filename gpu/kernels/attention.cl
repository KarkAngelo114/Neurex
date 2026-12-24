typedef __global const float* floatBuffer_ptr;
typedef __global float* mutableBuffer_ptr;

void MatMul(floatBuffer_ptr x, floatBuffer_ptr w, floatBuffer_ptr b, mutableBuffer_ptr outputBufferSource, int inputSize, int outputSize, int col) {

    float sum = b[col];

    for (int i = 0; i < inputSize; i++) {
        sum += x[i] * w[i * outputSize + col];
    }

    outputBufferSource[col] = sum;
}

float dotProduct(floatBuffer_ptr x, floatBuffer_ptr mat, int inputSize, int outputSize, int col) {
    float sum = 0.0f;

    for (int i = 0; i < inputSize; i++) {
        sum += x[i] * mat[i * outputSize + col];
    }

    return sum;
}

// Projects input to QKV
__kernel void projectQKV(
    __global const float* input,
    __global const float* w,
    __global const float* b,
    __global float* Q,
    __global float* K,
    __global float* V,
    const int seqLen,
    const int embedDim
) {
    int t = get_global_id(0);
    int e = get_global_id(1);

    if (t >= seqLen || e >= embedDim) return;

    // Unpack QKV weights and biases
    int matrixSize = embedDim * embedDim;

    floatBuffer_ptr Q_w = w;
    floatBuffer_ptr K_w = w + matrixSize;
    floatBuffer_ptr V_w = w + matrixSize * 2;
    floatBuffer_ptr Q_b = b;
    floatBuffer_ptr K_b = b + embedDim;
    floatBuffer_ptr V_b = b + embedDim * 2;

    // QKV output buffer slices
    int offset = t * embedDim;
    mutableBuffer_ptr q = Q + offset;
    mutableBuffer_ptr k = K + offset;
    mutableBuffer_ptr v = V + offset;

    // Slice input into chunks
    floatBuffer_ptr inputFeature = input + offset;

    // Run matmul for column `e` to get QKV
    MatMul(inputFeature, Q_w, Q_b, q, embedDim, embedDim, e);
    MatMul(inputFeature, K_w, K_b, k, embedDim, embedDim, e);
    MatMul(inputFeature, V_w, V_b, v, embedDim, embedDim, e);
}

// transpose function
__kernel void transpose2D(
    __global const float* matrix,
    __global float* output,
    const int rows,
    const int cols
) {

    int r = get_global_id(0);
    int c = get_global_id(1);

    if (r >= rows || c >= cols) return;
    
    output[c * rows + r] = matrix[r * cols + c];

}

// scale-dot-product
__kernel void scaleDotProduct(
    __global const float* Q,
    __global const float* K_transposed,
    __global float* S,
    const float dkRoot,
    const int seqLen,
    const int embedDim
) {
    int i = get_global_id(0);
    int j = get_global_id(1);

    if (i >= seqLen || j >= seqLen) return;

    floatBuffer_ptr q = Q + i * embedDim;
    int score_index = i * seqLen + j;

    S[score_index] = dotProduct(q, K_transposed, embedDim, seqLen, j) / dkRoot;
}

__kernel void applyCausalMask(
    __global float* scores,
    const int seqLen,
    const float causalVal
) {

    int i = get_global_id(0);
    int j = get_global_id(1);

    if (i >= seqLen || j >= seqLen) return;
    if (j > i) {
        scores[i * seqLen + j] = causalVal;
    }
}

__kernel void applySoftmax(
    __global float* scores,
    const int seqLen,
    __local float* scratch
) {
    int row = get_group_id(0);
    int lane = get_local_id(0);
    int laneCount = get_local_size(0);
    int rowOffset = row * seqLen;

    float localMax = -INFINITY;
    for (int col = lane; col < seqLen; col += laneCount) {
        localMax = fmax(localMax, scores[rowOffset + col]);
    }

    scratch[lane] = localMax;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = laneCount / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] = fmax(scratch[lane], scratch[lane + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rowMax = scratch[0];
    float localSum = 0.0f;

    for (int col = lane; col < seqLen; col += laneCount) {
        int index = rowOffset + col;
        float value = exp(scores[index] - rowMax);
        scores[index] = value;
        localSum += value;
    }

    scratch[lane] = localSum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = laneCount / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float rowSum = scratch[0];
    for (int col = lane; col < seqLen; col += laneCount) {
        scores[rowOffset + col] /= rowSum;
    }
}

__kernel void simple_attention_DotProduct(
    __global const float* V,
    __global const float* S,
    __global float* output,
    const int seqLen,
    const int embedDim
) {

    int s = get_global_id(0);
    int e = get_global_id(1);

    if (s >= seqLen || e >= embedDim) return;

    int scoreOffset = s * seqLen;
    int outputOffset = s * embedDim;

    floatBuffer_ptr scoreRow = S + scoreOffset;

    output[outputOffset + e] = dotProduct(scoreRow, V, seqLen, embedDim, e);
}