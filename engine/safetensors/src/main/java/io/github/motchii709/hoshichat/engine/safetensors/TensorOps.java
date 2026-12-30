package io.github.motchii709.hoshichat.engine.safetensors;

/**
 * Low-level dense tensor arithmetic kernels used by Pure Java inference engines.
 */
public interface TensorOps {
    /**
     * Returns the human-readable backend identifier (for example {@code "scalar"}).
     */
    String backendName();

    /**
     * Returns {@code true} if this implementation uses SIMD / Vector API acceleration.
     */
    boolean isVectorAccelerated();

    /**
     * Computes the dot product of {@code a[aOff .. aOff + len)} and {@code b[bOff .. bOff + len)}.
     */
    float dot(float[] a, int aOff, float[] b, int bOff, int len);

    /**
     * Computes row-major matrix-vector multiplication {@code out = weights * x},
     * where {@code weights} has shape {@code [rows, cols]}.
     */
    void matvec(float[] weights, int rows, int cols, float[] x, float[] out);

    /**
     * Adds {@code src[0 .. len)} elementwise into {@code dst[0 .. len)} in place.
     */
    void addInPlace(float[] dst, float[] src, int len);

    /**
     * Applies RMS normalization:
     * {@code out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]}.
     */
    void rmsNorm(float[] x, float[] weight, float eps, float[] out);

    /**
     * Applies layer normalization:
     * {@code out[i] = (x[i] - mean(x)) / sqrt(var(x) + eps) * weight[i] + bias[i]}.
     * {@code weight} and/or {@code bias} may be {@code null} to omit scaling or shifting.
     */
    void layerNorm(float[] x, float[] weight, float[] bias, float eps, float[] out);

    /**
     * Computes numerically stable softmax over {@code x[off .. off + len)} in place.
     */
    void softmaxInPlace(float[] x, int off, int len);

    /**
     * Computes row-major matrix-vector multiplication {@code out = weightsBf16 * x} directly
     * from BF16-encoded weights without materializing a full FP32 copy.
     */
    default void matvecBf16(short[] weightsBf16, int rows, int cols, float[] x, float[] out) {
        if (weightsBf16 == null || x == null || out == null) {
            throw new NullPointerException("weightsBf16, x, and out must not be null");
        }
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("rows and cols must be non-negative: " + rows + "x" + cols);
        }
        long required = (long) rows * (long) cols;
        if (weightsBf16.length < required) {
            throw new IllegalArgumentException("weightsBf16 length " + weightsBf16.length + " < rows*cols " + required);
        }
        if (x.length < cols) {
            throw new IllegalArgumentException("x length " + x.length + " < cols " + cols);
        }
        if (out.length < rows) {
            throw new IllegalArgumentException("out length " + out.length + " < rows " + rows);
        }
        for (int r = 0; r < rows; r++) {
            int rowOff = r * cols;
            double sum = 0.0;
            for (int c = 0; c < cols; c++) {
                sum += (double) HalfFloat.bf16ToFloat(weightsBf16[rowOff + c]) * (double) x[c];
            }
            out[r] = (float) sum;
        }
    }

    /**
     * Computes row-major matrix-vector multiplication {@code out = weightsFp16 * x} directly
     * from FP16-encoded weights using {@link HalfFloat#fp16ToFloatLut(short)}.
     */
    default void matvecFp16(short[] weightsFp16, int rows, int cols, float[] x, float[] out) {
        if (weightsFp16 == null || x == null || out == null) {
            throw new NullPointerException("weightsFp16, x, and out must not be null");
        }
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("rows and cols must be non-negative: " + rows + "x" + cols);
        }
        long required = (long) rows * (long) cols;
        if (weightsFp16.length < required) {
            throw new IllegalArgumentException("weightsFp16 length " + weightsFp16.length + " < rows*cols " + required);
        }
        if (x.length < cols) {
            throw new IllegalArgumentException("x length " + x.length + " < cols " + cols);
        }
        if (out.length < rows) {
            throw new IllegalArgumentException("out length " + out.length + " < rows " + rows);
        }
        for (int r = 0; r < rows; r++) {
            int rowOff = r * cols;
            double sum = 0.0;
            for (int c = 0; c < cols; c++) {
                sum += (double) HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c]) * (double) x[c];
            }
            out[r] = (float) sum;
        }
    }

    /**
     * Computes row-major matrix-vector multiplication {@code out = weights * x}, optionally
     * striping rows across up to {@code threads} workers when the matrix is sufficiently large.
     */
    default void matvecParallel(float[] weights, int rows, int cols, float[] x, float[] out, int threads) {
        matvec(weights, rows, cols, x, out);
    }

    /**
     * Computes matrix-matrix multiplication {@code out = a * bTransposed^T}, where
     * {@code a} is row-major {@code [m, k]}, {@code bTransposed} is row-major {@code [n, k]},
     * and {@code out} is row-major {@code [m, n]}.
     */
    default void gemm(float[] a, int m, int k, float[] bTransposed, int n, float[] out) {
        if (a == null || bTransposed == null || out == null) {
            throw new NullPointerException("a, bTransposed, and out must not be null");
        }
        if (m < 0 || k < 0 || n < 0) {
            throw new IllegalArgumentException("m, k, and n must be non-negative: " + m + ", " + k + ", " + n);
        }
        long reqA = (long) m * (long) k;
        long reqB = (long) n * (long) k;
        long reqOut = (long) m * (long) n;
        if (a.length < reqA) {
            throw new IllegalArgumentException("a length " + a.length + " < m*k " + reqA);
        }
        if (bTransposed.length < reqB) {
            throw new IllegalArgumentException("bTransposed length " + bTransposed.length + " < n*k " + reqB);
        }
        if (out.length < reqOut) {
            throw new IllegalArgumentException("out length " + out.length + " < m*n " + reqOut);
        }
        for (int i = 0; i < m; i++) {
            int aOff = i * k;
            int outOff = i * n;
            for (int j = 0; j < n; j++) {
                out[outOff + j] = dot(a, aOff, bTransposed, j * k, k);
            }
        }
    }

    /**
     * Applies fused SwiGLU activation in place:
     * {@code gate[i] = silu(gate[i]) * up[i]} for {@code 0 <= i < len},
     * where {@code silu(v) = v / (1 + exp(-v))}.
     */
    default void siluMulInPlace(float[] gate, float[] up, int len) {
        if (gate == null || up == null) {
            throw new NullPointerException("gate and up must not be null");
        }
        if (len < 0 || len > gate.length || len > up.length) {
            throw new IndexOutOfBoundsException(
                    "len " + len + " out of bounds for gate(" + gate.length + ") / up(" + up.length + ")");
        }
        for (int i = 0; i < len; i++) {
            double g = gate[i];
            double silu = g / (1.0 + Math.exp(-g));
            gate[i] = (float) (silu * up[i]);
        }
    }

    /**
     * Applies exact error-function GELU in place matching PyTorch/ggml:
     * {@code x[i] = 0.5 * x[i] * (1 + erf(x[i] / sqrt(2)))} for {@code 0 <= i < len}.
     */
    default void geluErfInPlace(float[] x, int len) {
        if (x == null) {
            throw new NullPointerException("x must not be null");
        }
        if (len < 0 || len > x.length) {
            throw new IndexOutOfBoundsException("len " + len + " out of bounds for x(" + x.length + ")");
        }
        for (int i = 0; i < len; i++) {
            float v = x[i];
            if (v == Float.NEGATIVE_INFINITY) {
                x[i] = 0.0f;
            } else if (v == Float.POSITIVE_INFINITY || Float.isNaN(v)) {
                x[i] = v;
            } else {
                double d = v;
                x[i] = (float) (0.5 * d * (1.0 + ScalarTensorOps.erf(d * ScalarTensorOps.INV_SQRT2)));
            }
        }
    }

    /**
     * Computes matrix-vector multiplication {@code out = weights * x} using symmetric INT8
     * weight/activation quantization ({@link Q8Matrix}).
     */
    default void matvecQ8(Q8Matrix weights, float[] x, float[] out) {
        ScalarTensorOps.INSTANCE.matvecQ8(weights, x, out);
    }

    /**
     * Computes {@link #matvecQ8(Q8Matrix, float[], float[])}, optionally parallelizing across
     * up to {@code threads} workers (or auto-selecting when {@code threads <= 0}) for large matrices.
     */
    default void matvecQ8Parallel(Q8Matrix weights, float[] x, float[] out, int threads) {
        matvecQ8(weights, x, out);
    }

    /**
     * Computes matrix-matrix multiplication {@code out = a * bTransposed^T} where
     * {@code a} is row-major {@code [m, k]}, {@code bTransposed} is an {@code [n, k]}
     * {@link Q8Matrix}, and {@code out} is row-major {@code [m, n]}.
     */
    default void gemmQ8(float[] a, int m, int k, Q8Matrix bTransposed, float[] out) {
        ScalarTensorOps.INSTANCE.gemmQ8(a, m, k, bTransposed, out);
    }

    /**
     * Computes {@link #gemmQ8(float[], int, int, Q8Matrix, float[])}, optionally parallelizing across
     * up to {@code threads} workers (or auto-selecting when {@code threads <= 0}) for large workloads.
     */
    default void gemmQ8Parallel(float[] a, int m, int k, Q8Matrix bTransposed, float[] out, int threads) {
        gemmQ8(a, m, k, bTransposed, out);
    }
}
