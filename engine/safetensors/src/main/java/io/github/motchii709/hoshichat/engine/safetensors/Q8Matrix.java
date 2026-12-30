package io.github.motchii709.hoshichat.engine.safetensors;

import java.util.Arrays;
import java.util.Objects;

/**
 * Per-row symmetric INT8 quantized 2D weight matrix ({@code rows × cols}).
 * Each row stores signed quantized values in {@code [-127, 127]} and a scale factor
 * {@code scale = maxAbs / 127.0f} (or {@code 0.0f} for an all-zero row).
 */
public final class Q8Matrix {
    private final int rows;
    private final int cols;
    private final byte[] data;
    private final float[] scales;

    private Q8Matrix(int rows, int cols, byte[] data, float[] scales) {
        this.rows = rows;
        this.cols = cols;
        this.data = data;
        this.scales = scales;
    }

    /**
     * Quantizes a row-major FP32 array of shape {@code [rows, cols]} into a {@link Q8Matrix}.
     */
    public static Q8Matrix quantizeFromFloat(float[] src, int rows, int cols) {
        Objects.requireNonNull(src, "src");
        int total = validateDimensions(rows, cols);
        if (src.length < total) {
            throw new IllegalArgumentException("src length " + src.length + " < rows*cols " + total);
        }
        byte[] data = new byte[total];
        float[] scales = new float[rows];
        for (int r = 0; r < rows; r++) {
            int off = r * cols;
            scales[r] = quantizeVector(src, off, cols, data, off);
        }
        return new Q8Matrix(rows, cols, data, scales);
    }

    /**
     * Streams one row at a time from {@code view} into a single reusable {@code float[cols]} buffer
     * and quantizes it into a {@link Q8Matrix}, avoiding full-tensor FP32 allocation.
     * Supports {@link DType#F32}, {@link DType#F16} (via {@link HalfFloat#fp16ToFloatLut(short)}),
     * {@link DType#BF16} (via {@link HalfFloat#bf16ToFloat(short)}), and {@link DType#I8}.
     */
    public static Q8Matrix quantizeFromTensor(TensorView view, int rows, int cols) {
        Objects.requireNonNull(view, "view");
        int total = validateDimensions(rows, cols);
        DType dtype = view.info().dtype();
        switch (dtype) {
            case F32, F16, BF16, I8 -> {
            }
            default -> throw new UnsupportedOperationException(
                    "Tensor '" + view.info().name() + "' dtype " + dtype + " is not supported for Q8 quantization");
        }
        long available = view.info().elementCount();
        if (available < total) {
            throw new IllegalArgumentException(
                    "Tensor '" + view.info().name() + "' has " + available
                            + " elements < rows*cols " + total);
        }

        byte[] data = new byte[total];
        float[] scales = new float[rows];
        if (rows == 0 || cols == 0) {
            return new Q8Matrix(rows, cols, data, scales);
        }

        // Peak temporary allocation is strictly one row (cols * 4 bytes).
        float[] rowBuf = new float[cols];
        for (int r = 0; r < rows; r++) {
            long rowStart = (long) r * (long) cols;
            if (!SafeTensorsFile.tryReadRowFloats(view, rowStart, cols, rowBuf)) {
                for (int c = 0; c < cols; c++) {
                    rowBuf[c] = view.readFloatAt(rowStart + c);
                }
            }
            scales[r] = quantizeVector(rowBuf, 0, cols, data, r * cols);
        }
        return new Q8Matrix(rows, cols, data, scales);
    }

    /**
     * Quantizes a contiguous float vector into signed INT8 values in {@code [-127, 127]}.
     *
     * @return the quantization scale ({@code maxAbs / 127.0f}, or {@code 0.0f} if all zeros)
     */
    public static float quantizeVector(float[] src, int srcOff, int len, byte[] dst, int dstOff) {
        Objects.requireNonNull(src, "src");
        Objects.requireNonNull(dst, "dst");
        if (srcOff < 0 || len < 0 || len > src.length - srcOff) {
            throw new IndexOutOfBoundsException(
                    "Source range [" + srcOff + ", " + (srcOff + (long) len)
                            + ") out of bounds for length " + src.length);
        }
        if (dstOff < 0 || len > dst.length - dstOff) {
            throw new IndexOutOfBoundsException(
                    "Destination range [" + dstOff + ", " + (dstOff + (long) len)
                            + ") out of bounds for length " + dst.length);
        }
        if (len == 0) {
            return 0.0f;
        }

        float maxAbs = 0.0f;
        for (int i = 0; i < len; i++) {
            float abs = Math.abs(src[srcOff + i]);
            if (abs > maxAbs) {
                maxAbs = abs;
            }
        }
        if (maxAbs == 0.0f) {
            Arrays.fill(dst, dstOff, dstOff + len, (byte) 0);
            return 0.0f;
        }

        float scale = maxAbs / 127.0f;
        float invScale = 127.0f / maxAbs;
        if (scale == 0.0f || !Float.isFinite(invScale)) {
            Arrays.fill(dst, dstOff, dstOff + len, (byte) 0);
            return 0.0f;
        }

        for (int i = 0; i < len; i++) {
            int q = Math.round(src[srcOff + i] * invScale);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            dst[dstOff + i] = (byte) q;
        }
        return scale;
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    public byte[] data() {
        return data;
    }

    public float[] scales() {
        return scales;
    }

    /**
     * Returns the backing storage footprint in bytes ({@code data.length + scales.length * Float.BYTES}).
     */
    public long memoryBytes() {
        return (long) data.length + (long) scales.length * Float.BYTES;
    }

    /**
     * Dequantizes a single row into {@code dst[dstOff .. dstOff + cols)}.
     */
    public void dequantizeRow(int row, float[] dst, int dstOff) {
        Objects.requireNonNull(dst, "dst");
        if (row < 0 || row >= rows) {
            throw new IndexOutOfBoundsException("row " + row + " out of bounds for rows=" + rows);
        }
        if (dstOff < 0 || cols > dst.length - dstOff) {
            throw new IndexOutOfBoundsException(
                    "Destination range [" + dstOff + ", " + (dstOff + (long) cols)
                            + ") out of bounds for length " + dst.length);
        }
        float scale = scales[row];
        int rowOff = row * cols;
        for (int c = 0; c < cols; c++) {
            dst[dstOff + c] = data[rowOff + c] * scale;
        }
    }

    /**
     * Convenience method that dequantizes the entire matrix into a new FP32 array.
     */
    public float[] dequantizeAll() {
        float[] out = new float[rows * cols];
        for (int r = 0; r < rows; r++) {
            dequantizeRow(r, out, r * cols);
        }
        return out;
    }

    private static int validateDimensions(int rows, int cols) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("rows and cols must be non-negative: " + rows + "x" + cols);
        }
        return Math.toIntExact((long) rows * (long) cols);
    }
}
