package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorKernelsTest {

    @Test
    void providerReportsBackendInfo() {
        String info = TensorOpsProvider.backendInfo();
        assertNotNull(info);
        if (TensorOpsProvider.get() == ScalarTensorOps.INSTANCE) {
            assertEquals("scalar-unrolled-lut", info);
        }
    }

    @Test
    void matvecBf16MatchesDoubleReference() {
        Random rng = new Random(101L);
        int[] rowCounts = {0, 1, 3, 4, 7, 16};
        int[] colCounts = {0, 1, 5, 19};
        TensorOps ops = new ScalarTensorOps();
        TensorOps defaultOps = new DefaultTensorOpsAdapter(ops);

        for (int rows : rowCounts) {
            for (int cols : colCounts) {
                short[] wBf16 = new short[rows * cols];
                double[] refW = new double[rows * cols];
                for (int i = 0; i < wBf16.length; i++) {
                    short bits = HalfFloat.floatToBf16((rng.nextFloat() - 0.5f) * 6.0f);
                    wBf16[i] = bits;
                    refW[i] = HalfFloat.bf16ToFloat(bits);
                }
                float[] x = new float[cols];
                for (int c = 0; c < cols; c++) {
                    x[c] = (rng.nextFloat() - 0.5f) * 4.0f;
                }
                float[] expected = refMatvec(refW, rows, cols, x);

                float[] out = new float[rows];
                ops.matvecBf16(wBf16, rows, cols, x, out);
                assertArrayEquals(expected, out, 1e-5f,
                        "Scalar matvecBf16 mismatch for " + rows + "x" + cols);

                float[] defaultOut = new float[rows];
                defaultOps.matvecBf16(wBf16, rows, cols, x, defaultOut);
                assertArrayEquals(expected, defaultOut, 1e-5f,
                        "Default matvecBf16 mismatch for " + rows + "x" + cols);
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> ops.matvecBf16(new short[4], 2, 3, new float[3], new float[2]));
    }

    @Test
    void matvecFp16MatchesDoubleReference() {
        Random rng = new Random(202L);
        int[] rowCounts = {0, 1, 3, 4, 9, 17};
        int[] colCounts = {0, 1, 6, 23};
        TensorOps ops = new ScalarTensorOps();
        TensorOps defaultOps = new DefaultTensorOpsAdapter(ops);

        for (int rows : rowCounts) {
            for (int cols : colCounts) {
                short[] wFp16 = new short[rows * cols];
                double[] refW = new double[rows * cols];
                for (int i = 0; i < wFp16.length; i++) {
                    short bits = HalfFloat.floatToFp16((rng.nextFloat() - 0.5f) * 6.0f);
                    wFp16[i] = bits;
                    refW[i] = HalfFloat.fp16ToFloat(bits);
                }
                float[] x = new float[cols];
                for (int c = 0; c < cols; c++) {
                    x[c] = (rng.nextFloat() - 0.5f) * 4.0f;
                }
                float[] expected = refMatvec(refW, rows, cols, x);

                float[] out = new float[rows];
                ops.matvecFp16(wFp16, rows, cols, x, out);
                assertArrayEquals(expected, out, 1e-5f,
                        "Scalar matvecFp16 mismatch for " + rows + "x" + cols);

                float[] defaultOut = new float[rows];
                defaultOps.matvecFp16(wFp16, rows, cols, x, defaultOut);
                assertArrayEquals(expected, defaultOut, 1e-5f,
                        "Default matvecFp16 mismatch for " + rows + "x" + cols);
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> ops.matvecFp16(new short[4], 2, 3, new float[3], new float[2]));
    }

    @Test
    void matvecParallelMatchesDoubleReferenceAboveAndBelowThreshold() {
        Random rng = new Random(303L);
        TensorOps ops = new ScalarTensorOps();

        // Below parallel threshold (rows < 256)
        checkMatvecParallel(ops, rng, 17, 33, 4);
        // Exactly at and above parallel threshold (rows >= 256) with multiple stripe divisions
        checkMatvecParallel(ops, rng, 256, 37, 4);
        checkMatvecParallel(ops, rng, 515, 65, 3);
        checkMatvecParallel(ops, rng, 515, 65, 8);
        checkMatvecParallel(ops, rng, 300, 19, 1);
    }

    private static void checkMatvecParallel(TensorOps ops, Random rng, int rows, int cols, int threads) {
        float[] weights = new float[rows * cols];
        double[] refW = new double[rows * cols];
        for (int i = 0; i < weights.length; i++) {
            float v = (rng.nextFloat() - 0.5f) * 4.0f;
            weights[i] = v;
            refW[i] = v;
        }
        float[] x = new float[cols];
        for (int c = 0; c < cols; c++) {
            x[c] = (rng.nextFloat() - 0.5f) * 3.0f;
        }
        float[] expected = refMatvec(refW, rows, cols, x);
        float[] out = new float[rows];
        ops.matvecParallel(weights, rows, cols, x, out, threads);
        assertArrayEquals(expected, out, 1e-4f,
                "matvecParallel mismatch for " + rows + "x" + cols + " threads=" + threads);
    }

    @Test
    void gemmMatchesDoubleReferenceAcrossTileBoundaries() {
        Random rng = new Random(404L);
        TensorOps ops = new ScalarTensorOps();
        TensorOps defaultOps = new DefaultTensorOpsAdapter(ops);

        int[][] shapes = {
                {0, 5, 4},
                {3, 0, 4},
                {3, 5, 0},
                {1, 1, 1},
                {7, 13, 11},
                {35, 69, 37} // Crosses BM=32, BN=32, BK=64 boundaries
        };

        for (int[] s : shapes) {
            int m = s[0];
            int k = s[1];
            int n = s[2];
            float[] a = new float[m * k];
            float[] bT = new float[n * k];
            for (int i = 0; i < a.length; i++) {
                a[i] = (rng.nextFloat() - 0.5f) * 4.0f;
            }
            for (int i = 0; i < bT.length; i++) {
                bT[i] = (rng.nextFloat() - 0.5f) * 4.0f;
            }

            float[] expected = new float[m * n];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    double sum = 0.0;
                    for (int c = 0; c < k; c++) {
                        sum += (double) a[i * k + c] * (double) bT[j * k + c];
                    }
                    expected[i * n + j] = (float) sum;
                }
            }

            float[] out = new float[m * n];
            ops.gemm(a, m, k, bT, n, out);
            assertArrayEquals(expected, out, 1e-4f,
                    "Scalar gemm mismatch for " + m + "x" + k + "x" + n);

            float[] defaultOut = new float[m * n];
            defaultOps.gemm(a, m, k, bT, n, defaultOut);
            assertArrayEquals(expected, defaultOut, 1e-4f,
                    "Default gemm mismatch for " + m + "x" + k + "x" + n);
        }

        assertThrows(IllegalArgumentException.class,
                () -> ops.gemm(new float[2], 2, 2, new float[4], 2, new float[4]));
    }

    @Test
    void siluMulInPlaceMatchesDoubleReference() {
        TensorOps ops = new ScalarTensorOps();
        float[] gate = {-20.0f, -5.0f, -1.0f, 0.0f, 0.5f, 1.0f, 5.0f, 20.0f, 999.0f};
        float[] up = {2.0f, -3.0f, 1.5f, 4.0f, -2.5f, 3.0f, 0.5f, -1.0f, 7.0f};
        float[] expected = gate.clone();
        int len = 8;
        for (int i = 0; i < len; i++) {
            double g = gate[i];
            expected[i] = (float) ((g / (1.0 + Math.exp(-g))) * up[i]);
        }

        ops.siluMulInPlace(gate, up, len);
        assertArrayEquals(expected, gate, 1e-6f);
        assertEquals(999.0f, gate[8], 0.0f);
        assertThrows(IndexOutOfBoundsException.class, () -> ops.siluMulInPlace(gate, up, gate.length + 1));
    }

    @Test
    void erfMatchesHighPrecisionReferenceValues() {
        // Known high-precision mathematical constants for erf(x)
        assertEquals(0.0, ScalarTensorOps.erf(0.0), 1e-15);
        assertEquals(0.5204998778130465, ScalarTensorOps.erf(0.5), 1e-14);
        assertEquals(0.8427007929497149, ScalarTensorOps.erf(1.0), 1e-14);
        assertEquals(0.9661051464753108, ScalarTensorOps.erf(1.5), 1e-14);
        assertEquals(0.9953222650189527, ScalarTensorOps.erf(2.0), 1e-14);
        assertEquals(0.9999779095030014, ScalarTensorOps.erf(3.0), 1e-14);
        assertEquals(-0.8427007929497149, ScalarTensorOps.erf(-1.0), 1e-14);
        assertEquals(-0.9953222650189527, ScalarTensorOps.erf(-2.0), 1e-14);
        assertEquals(1.0, ScalarTensorOps.erf(10.0), 0.0);
        assertEquals(-1.0, ScalarTensorOps.erf(-10.0), 0.0);
        assertTrue(Double.isNaN(ScalarTensorOps.erf(Double.NaN)));
    }

    @Test
    void geluErfInPlaceMatchesExactFormulaAndEdgeCases() {
        TensorOps ops = new ScalarTensorOps();
        float[] x = {
                -10.0f, -3.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 3.0f,
                Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, Float.NaN, 123.0f
        };
        int len = 11;
        ops.geluErfInPlace(x, len);

        assertEquals(0.0f, x[0], 1e-7f);
        assertEquals(-0.004049694f, x[1], 1e-6f);
        assertEquals(-0.15865525f, x[2], 1e-6f);
        assertEquals(-0.15426877f, x[3], 1e-6f);
        assertEquals(0.0f, x[4], 1e-7f);
        assertEquals(0.34573123f, x[5], 1e-6f);
        assertEquals(0.84134475f, x[6], 1e-6f);
        assertEquals(2.9959503f, x[7], 1e-6f);
        assertEquals(0.0f, x[8], 0.0f);
        assertEquals(Float.POSITIVE_INFINITY, x[9]);
        assertTrue(Float.isNaN(x[10]));
        assertEquals(123.0f, x[11], 0.0f);
    }

    private static float[] refMatvec(double[] weights, int rows, int cols, float[] x) {
        float[] out = new float[rows];
        for (int r = 0; r < rows; r++) {
            double sum = 0.0;
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++) {
                sum += weights[rowOff + c] * (double) x[c];
            }
            out[r] = (float) sum;
        }
        return out;
    }

    /**
     * Delegates only the original core methods so interface default implementations are exercised directly.
     */
    private static final class DefaultTensorOpsAdapter implements TensorOps {
        private final TensorOps delegate;

        DefaultTensorOpsAdapter(TensorOps delegate) {
            this.delegate = delegate;
        }

        @Override
        public String backendName() {
            return "default-test";
        }

        @Override
        public boolean isVectorAccelerated() {
            return false;
        }

        @Override
        public float dot(float[] a, int aOff, float[] b, int bOff, int len) {
            return delegate.dot(a, aOff, b, bOff, len);
        }

        @Override
        public void matvec(float[] weights, int rows, int cols, float[] x, float[] out) {
            delegate.matvec(weights, rows, cols, x, out);
        }

        @Override
        public void addInPlace(float[] dst, float[] src, int len) {
            delegate.addInPlace(dst, src, len);
        }

        @Override
        public void rmsNorm(float[] x, float[] weight, float eps, float[] out) {
            delegate.rmsNorm(x, weight, eps, out);
        }

        @Override
        public void layerNorm(float[] x, float[] weight, float[] bias, float eps, float[] out) {
            delegate.layerNorm(x, weight, bias, eps, out);
        }

        @Override
        public void softmaxInPlace(float[] x, int off, int len) {
            delegate.softmaxInPlace(x, off, len);
        }
    }
}
