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
}
