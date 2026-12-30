package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class Q8MatrixTest {

    @TempDir
    Path tempDir;

    @Test
    void quantizeFromFloatAndStreamingTensorMatchBitForBitAcrossDTypes() throws IOException {
        int rows = 13;
        int cols = 29;
        Random rng = new Random(77L);

        float[] f32Vals = new float[rows * cols];
        float[] f16Decoded = new float[rows * cols];
        float[] bf16Decoded = new float[rows * cols];
        byte[] i8Vals = new byte[rows * cols];
        float[] i8Decoded = new float[rows * cols];

        for (int i = 0; i < rows * cols; i++) {
            float v = (rng.nextFloat() - 0.5f) * 8.0f;
            f32Vals[i] = v;
            short f16 = HalfFloat.floatToFp16(v);
            f16Decoded[i] = HalfFloat.fp16ToFloat(f16);
            short bf16 = HalfFloat.floatToBf16(v);
            bf16Decoded[i] = HalfFloat.bf16ToFloat(bf16);
            byte b = (byte) (rng.nextInt(255) - 127);
            i8Vals[i] = b;
            i8Decoded[i] = b;
        }
        // Make row 4 all zeros across all dtypes to test zero-row handling
        for (int c = 0; c < cols; c++) {
            int idx = 4 * cols + c;
            f32Vals[idx] = 0.0f;
            f16Decoded[idx] = 0.0f;
            bf16Decoded[idx] = 0.0f;
            i8Vals[idx] = 0;
            i8Decoded[idx] = 0.0f;
        }

        ByteArrayOutputStream payload = new ByteArrayOutputStream();

        long f32Start = payload.size();
        ByteBuffer f32Buf = ByteBuffer.allocate(f32Vals.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : f32Vals) {
            f32Buf.putFloat(v);
        }
        payload.write(f32Buf.array());
        long f32End = payload.size();

        long f16Start = payload.size();
        ByteBuffer f16Buf = ByteBuffer.allocate(f16Decoded.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : f16Decoded) {
            f16Buf.putShort(HalfFloat.floatToFp16(v));
        }
        payload.write(f16Buf.array());
        long f16End = payload.size();

        long bf16Start = payload.size();
        ByteBuffer bf16Buf = ByteBuffer.allocate(bf16Decoded.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : bf16Decoded) {
            bf16Buf.putShort(HalfFloat.floatToBf16(v));
        }
        payload.write(bf16Buf.array());
        long bf16End = payload.size();

        long i8Start = payload.size();
        payload.write(i8Vals);
        long i8End = payload.size();

        long i32Start = payload.size();
        payload.write(new byte[rows * cols * 4]);
        long i32End = payload.size();

        String header = "{"
                + "\"w_f32\":{\"dtype\":\"F32\",\"shape\":[" + rows + "," + cols + "],\"data_offsets\":[" + f32Start + "," + f32End + "]},"
                + "\"w_f16\":{\"dtype\":\"F16\",\"shape\":[" + rows + "," + cols + "],\"data_offsets\":[" + f16Start + "," + f16End + "]},"
                + "\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[" + rows + "," + cols + "],\"data_offsets\":[" + bf16Start + "," + bf16End + "]},"
                + "\"w_i8\":{\"dtype\":\"I8\",\"shape\":[" + rows + "," + cols + "],\"data_offsets\":[" + i8Start + "," + i8End + "]},"
                + "\"w_i32\":{\"dtype\":\"I32\",\"shape\":[" + rows + "," + cols + "],\"data_offsets\":[" + i32Start + "," + i32End + "]}"
                + "}";

        Path file = writeSafeTensors(tempDir.resolve("q8_test.safetensors"), header, payload.toByteArray());

        try (SafeTensorsFile st = SafeTensorsFile.open(file)) {
            assertQ8Equal(Q8Matrix.quantizeFromFloat(f32Vals, rows, cols),
                    Q8Matrix.quantizeFromTensor(st.tensor("w_f32"), rows, cols));
            assertQ8Equal(Q8Matrix.quantizeFromFloat(f16Decoded, rows, cols),
                    Q8Matrix.quantizeFromTensor(st.tensor("w_f16"), rows, cols));
            assertQ8Equal(Q8Matrix.quantizeFromFloat(bf16Decoded, rows, cols),
                    Q8Matrix.quantizeFromTensor(st.tensor("w_bf16"), rows, cols));
            assertQ8Equal(Q8Matrix.quantizeFromFloat(i8Decoded, rows, cols),
                    Q8Matrix.quantizeFromTensor(st.tensor("w_i8"), rows, cols));

            // Generic TensorView fallback path (not SafeTensorsFile.MappedTensorView)
            TensorView wrapped = wrapGeneric(st.tensor("w_f16"));
            assertQ8Equal(Q8Matrix.quantizeFromFloat(f16Decoded, rows, cols),
                    Q8Matrix.quantizeFromTensor(wrapped, rows, cols));

            // Unsupported dtype rejected
            assertThrows(UnsupportedOperationException.class,
                    () -> Q8Matrix.quantizeFromTensor(st.tensor("w_i32"), rows, cols));
        }

        // Verify memoryBytes is ~4x smaller than FP32 on a realistic hidden matrix
        int bigRows = 256;
        int bigCols = 512;
        Q8Matrix big = Q8Matrix.quantizeFromFloat(new float[bigRows * bigCols], bigRows, bigCols);
        long q8Bytes = big.memoryBytes();
        long fp32Bytes = (long) bigRows * bigCols * Float.BYTES;
        assertEquals((long) bigRows * bigCols + (long) bigRows * Float.BYTES, q8Bytes);
        assertTrue(fp32Bytes / (double) q8Bytes > 3.9,
                "Expected Q8 memory footprint ~4x smaller than FP32, got ratio " + (fp32Bytes / (double) q8Bytes));
    }

    @Test
    void dequantizeRowZeroRowsAndEdgeValues() {
        float[] src = {
                -127.0f, -63.5f, 0.0f, 63.5f, 127.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        Q8Matrix mat = Q8Matrix.quantizeFromFloat(src, 2, 5);
        assertEquals(2, mat.rows());
        assertEquals(5, mat.cols());
        assertEquals(1.0f, mat.scales()[0], 1e-6f);
        assertEquals(0.0f, mat.scales()[1], 0.0f);

        assertEquals((byte) -127, mat.data()[0]);
        assertEquals((byte) 0, mat.data()[2]);
        assertEquals((byte) 127, mat.data()[4]);
        for (int c = 0; c < 5; c++) {
            assertEquals((byte) 0, mat.data()[5 + c]);
        }

        float[] row0 = new float[7];
        mat.dequantizeRow(0, row0, 1);
        assertEquals(0.0f, row0[0], 0.0f);
        assertEquals(-127.0f, row0[1], 1e-5f);
        assertEquals(0.0f, row0[3], 1e-5f);
        assertEquals(127.0f, row0[5], 1e-5f);
        assertEquals(0.0f, row0[6], 0.0f);

        float[] all = mat.dequantizeAll();
        assertEquals(10, all.length);
        assertEquals(0.0f, all[5], 0.0f);
        assertEquals(0.0f, all[9], 0.0f);

        assertThrows(IndexOutOfBoundsException.class, () -> mat.dequantizeRow(-1, new float[5], 0));
        assertThrows(IndexOutOfBoundsException.class, () -> mat.dequantizeRow(2, new float[5], 0));
        assertThrows(IndexOutOfBoundsException.class, () -> mat.dequantizeRow(0, new float[4], 0));

        // quantizeVector empty and zero vectors
        byte[] dst = {9, 9, 9};
        assertEquals(0.0f, Q8Matrix.quantizeVector(new float[3], 0, 0, dst, 0));
        assertEquals(0.0f, Q8Matrix.quantizeVector(new float[]{0f, -0f, 0f}, 0, 3, dst, 0));
        assertArrayEquals(new byte[]{0, 0, 0}, dst);

        // Subnormal underflow guard (scale would underflow to 0.0f)
        byte[] subDst = {1, 2};
        assertEquals(0.0f, Q8Matrix.quantizeVector(new float[]{Float.MIN_VALUE, -Float.MIN_VALUE}, 0, 2, subDst, 0));
        assertArrayEquals(new byte[]{0, 0}, subDst);
    }

    @Test
    void matvecQ8AndParallelMatchFp32AndAreBitIdentical() {
        Random rng = new Random(1234L);
        TensorOps ops = new ScalarTensorOps();
        TensorOps defaultOps = new DefaultQ8Adapter(ops);

        int[][] shapes = {
                {0, 5},
                {3, 0},
                {1, 1},
                {7, 19},
                {17, 33},
                {260, 300} // 78,000 >= 65,536 triggers parallel striping
        };

        for (int[] s : shapes) {
            int rows = s[0];
            int cols = s[1];
            float[] w = randomArray(rng, rows * cols, 2.0f);
            float[] x = randomArray(rng, cols, 3.0f);
            Q8Matrix qW = Q8Matrix.quantizeFromFloat(w, rows, cols);

            float[] fp32Out = new float[rows];
            ops.matvec(w, rows, cols, x, fp32Out);

            float[] q8Single = new float[rows];
            ops.matvecQ8(qW, x, q8Single);

            float[] q8Default = new float[rows];
            defaultOps.matvecQ8(qW, x, q8Default);
            assertArrayEquals(q8Single, q8Default, 0.0f);

            for (int threads : new int[]{0, 1, 3, 4, 8}) {
                float[] q8Par = new float[rows];
                ops.matvecQ8Parallel(qW, x, q8Par, threads);
                assertArrayEquals(q8Single, q8Par, 0.0f,
                        "matvecQ8Parallel mismatch for " + rows + "x" + cols + " threads=" + threads);
            }

            if (rows > 0 && cols > 0) {
                double cos = cosineSimilarity(fp32Out, q8Single);
                assertTrue(cos > 0.999,
                        "Expected cosine > 0.999 for " + rows + "x" + cols + ", got " + cos);
            }
        }

        // All-zero input vector yields all zeros
        Q8Matrix qW = Q8Matrix.quantizeFromFloat(new float[]{1f, -2f, 3f, -4f}, 2, 2);
        float[] zeroOut = {9f, 9f};
        ops.matvecQ8(qW, new float[]{0f, 0f}, zeroOut);
        assertArrayEquals(new float[]{0f, 0f}, zeroOut, 0.0f);
    }

    @Test
    void gemmQ8AndParallelMatchFp32AndAreBitIdentical() {
        Random rng = new Random(5678L);
        TensorOps ops = new ScalarTensorOps();
        TensorOps defaultOps = new DefaultQ8Adapter(ops);

        int[][] shapes = {
                {0, 5, 4},
                {3, 0, 4},
                {3, 5, 0},
                {1, 1, 1},
                {5, 17, 13},
                {19, 65, 37},
                {4, 128, 512}, // Wide GEMM (>= 65,536) -> n-striping
                {32, 128, 32}  // Tall GEMM (>= 65,536) -> 2D (mTile, nTile) striping
        };

        for (int[] s : shapes) {
            int m = s[0];
            int k = s[1];
            int n = s[2];
            float[] a = randomArray(rng, m * k, 2.0f);
            float[] bT = randomArray(rng, n * k, 2.0f);
            Q8Matrix qB = Q8Matrix.quantizeFromFloat(bT, n, k);

            float[] fp32Out = new float[m * n];
            ops.gemm(a, m, k, bT, n, fp32Out);

            float[] q8Single = new float[m * n];
            ops.gemmQ8(a, m, k, qB, q8Single);

            float[] q8Default = new float[m * n];
            defaultOps.gemmQ8(a, m, k, qB, q8Default);
            assertArrayEquals(q8Single, q8Default, 0.0f);

            for (int threads : new int[]{0, 1, 3, 4, 8}) {
                float[] q8Par = new float[m * n];
                ops.gemmQ8Parallel(a, m, k, qB, q8Par, threads);
                assertArrayEquals(q8Single, q8Par, 0.0f,
                        "gemmQ8Parallel mismatch for " + m + "x" + k + "x" + n + " threads=" + threads);
            }

            if (m > 0 && k > 0 && n > 0) {
                double cos = cosineSimilarity(fp32Out, q8Single);
                assertTrue(cos > 0.999,
                        "Expected cosine > 0.999 for " + m + "x" + k + "x" + n + ", got " + cos);
            }
        }

        // Validation checks
        Q8Matrix badCols = Q8Matrix.quantizeFromFloat(new float[6], 2, 3);
        assertThrows(IllegalArgumentException.class,
                () -> ops.gemmQ8(new float[4], 2, 2, badCols, new float[4]));
        assertThrows(IllegalArgumentException.class,
                () -> ops.matvecQ8(badCols, new float[2], new float[2]));
        assertThrows(IllegalArgumentException.class,
                () -> ops.matvecQ8(badCols, new float[3], new float[1]));
    }

    private static void assertQ8Equal(Q8Matrix expected, Q8Matrix actual) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.cols(), actual.cols());
        assertArrayEquals(expected.scales(), actual.scales(), 0.0f);
        assertArrayEquals(expected.data(), actual.data());
    }

    private static float[] randomArray(Random rng, int len, float range) {
        float[] out = new float[len];
        for (int i = 0; i < len; i++) {
            out[i] = (rng.nextFloat() - 0.5f) * 2.0f * range;
        }
        return out;
    }

    private static double cosineSimilarity(float[] a, float[] b) {
        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            normA += (double) a[i] * a[i];
            normB += (double) b[i] * b[i];
        }
        if (normA == 0.0 && normB == 0.0) {
            return 1.0;
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB));
    }

    private static TensorView wrapGeneric(TensorView delegate) {
        return new TensorView() {
            @Override
            public TensorInfo info() {
                return delegate.info();
            }

            @Override
            public float[] copyToFloatArray() {
                throw new AssertionError("quantizeFromTensor must never call copyToFloatArray()");
            }

            @Override
            public byte[] copyToByteArray() {
                return delegate.copyToByteArray();
            }

            @Override
            public float readFloatAt(long index) {
                return delegate.readFloatAt(index);
            }

            @Override
            public byte readByteAt(long index) {
                return delegate.readByteAt(index);
            }
        };
    }

    private static Path writeSafeTensors(Path path, String headerJson, byte[] payload) throws IOException {
        byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(8 + headerBytes.length + payload.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(headerBytes.length);
        buf.put(headerBytes);
        buf.put(payload);
        Files.write(path, buf.array());
        return path;
    }

    private static final class DefaultQ8Adapter implements TensorOps {
        private final TensorOps delegate;

        DefaultQ8Adapter(TensorOps delegate) {
            this.delegate = delegate;
        }

        @Override
        public String backendName() {
            return "default-q8-test";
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
