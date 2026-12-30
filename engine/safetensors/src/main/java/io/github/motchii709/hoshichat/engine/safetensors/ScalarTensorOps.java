package io.github.motchii709.hoshichat.engine.safetensors;

import java.util.Objects;

/**
 * Pure Java 17 scalar reference implementation of {@link TensorOps}.
 */
public final class ScalarTensorOps implements TensorOps {
    public static final ScalarTensorOps INSTANCE = new ScalarTensorOps();

    public ScalarTensorOps() {
    }

    @Override
    public String backendName() {
        return "scalar";
    }

    @Override
    public boolean isVectorAccelerated() {
        return false;
    }

    @Override
    public float dot(float[] a, int aOff, float[] b, int bOff, int len) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        checkRange(a.length, aOff, len, "a");
        checkRange(b.length, bOff, len, "b");
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[aOff + i] * (double) b[bOff + i];
        }
        return (float) sum;
    }

    @Override
    public void matvec(float[] weights, int rows, int cols, float[] x, float[] out) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("rows and cols must be non-negative: " + rows + "x" + cols);
        }
        long requiredWeights = (long) rows * (long) cols;
        if (weights.length < requiredWeights) {
            throw new IllegalArgumentException(
                    "weights length " + weights.length + " < rows*cols " + requiredWeights);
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
                sum += (double) weights[rowOff + c] * (double) x[c];
            }
            out[r] = (float) sum;
        }
    }

    @Override
    public void addInPlace(float[] dst, float[] src, int len) {
        Objects.requireNonNull(dst, "dst");
        Objects.requireNonNull(src, "src");
        checkRange(dst.length, 0, len, "dst");
        checkRange(src.length, 0, len, "src");
        for (int i = 0; i < len; i++) {
            dst[i] += src[i];
        }
    }

    @Override
    public void rmsNorm(float[] x, float[] weight, float eps, float[] out) {
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int n = x.length;
        if (out.length < n) {
            throw new IllegalArgumentException("out length " + out.length + " < x length " + n);
        }
        if (weight != null && weight.length < n) {
            throw new IllegalArgumentException("weight length " + weight.length + " < x length " + n);
        }
        if (n == 0) {
            return;
        }
        double sumSq = 0.0;
        for (int i = 0; i < n; i++) {
            double v = x[i];
            sumSq += v * v;
        }
        double invRms = 1.0 / Math.sqrt(sumSq / n + eps);
        if (weight != null) {
            for (int i = 0; i < n; i++) {
                out[i] = (float) (x[i] * invRms * weight[i]);
            }
        } else {
            for (int i = 0; i < n; i++) {
                out[i] = (float) (x[i] * invRms);
            }
        }
    }

    @Override
    public void layerNorm(float[] x, float[] weight, float[] bias, float eps, float[] out) {
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int n = x.length;
        if (out.length < n) {
            throw new IllegalArgumentException("out length " + out.length + " < x length " + n);
        }
        if (weight != null && weight.length < n) {
            throw new IllegalArgumentException("weight length " + weight.length + " < x length " + n);
        }
        if (bias != null && bias.length < n) {
            throw new IllegalArgumentException("bias length " + bias.length + " < x length " + n);
        }
        if (n == 0) {
            return;
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += x[i];
        }
        double mean = sum / n;
        double varSum = 0.0;
        for (int i = 0; i < n; i++) {
            double diff = x[i] - mean;
            varSum += diff * diff;
        }
        double invStd = 1.0 / Math.sqrt(varSum / n + eps);
        for (int i = 0; i < n; i++) {
            double normalized = (x[i] - mean) * invStd;
            if (weight != null) {
                normalized *= weight[i];
            }
            if (bias != null) {
                normalized += bias[i];
            }
            out[i] = (float) normalized;
        }
    }

    @Override
    public void softmaxInPlace(float[] x, int off, int len) {
        Objects.requireNonNull(x, "x");
        checkRange(x.length, off, len, "x");
        if (len == 0) {
            return;
        }
        float max = x[off];
        for (int i = 1; i < len; i++) {
            float v = x[off + i];
            if (v > max) {
                max = v;
            }
        }
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            double e = Math.exp((double) x[off + i] - (double) max);
            x[off + i] = (float) e;
            sum += e;
        }
        double invSum = 1.0 / sum;
        for (int i = 0; i < len; i++) {
            x[off + i] = (float) (x[off + i] * invSum);
        }
    }

    private static void checkRange(int arrayLen, int off, int len, String name) {
        if (off < 0 || len < 0 || len > arrayLen - off) {
            throw new IndexOutOfBoundsException(
                    "Range [" + off + ", " + (off + (long) len) + ") out of bounds for "
                            + name + " of length " + arrayLen);
        }
    }
}
