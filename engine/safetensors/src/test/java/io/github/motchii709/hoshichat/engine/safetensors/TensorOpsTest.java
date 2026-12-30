package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorOpsTest {

    @Test
    void providerReturnsNonNullWorkingOps() {
        TensorOps ops = TensorOpsProvider.get();
        assertNotNull(ops);
        assertNotNull(ops.backendName());

        ScalarTensorOps scalar = new ScalarTensorOps();
        assertEquals("scalar", scalar.backendName());
        assertFalse(scalar.isVectorAccelerated());

        verifyNumericalSuite(scalar);
        verifyNumericalSuite(ops);
    }

    private static void verifyNumericalSuite(TensorOps ops) {
        // dot with offsets
        float[] a = {100f, 1.0f, -2.0f, 3.5f, 999f};
        float[] b = {-50f, 4.0f, 5.0f, -2.0f, 888f};
        assertEquals(-13.0f, ops.dot(a, 1, b, 1, 3), 1e-6f);
        assertEquals(0.0f, ops.dot(a, 0, b, 0, 0), 0.0f);
        assertThrows(IndexOutOfBoundsException.class, () -> ops.dot(a, 3, b, 0, 4));

        // matvec [2, 3] * [3]
        float[] weights = {
                1.0f, 2.0f, 3.0f,
                -4.0f, 0.5f, 2.0f
        };
        float[] x = {2.0f, -1.0f, 4.0f};
        float[] out = new float[2];
        ops.matvec(weights, 2, 3, x, out);
        assertArrayEquals(new float[]{12.0f, -0.5f}, out, 1e-6f);
        assertThrows(IllegalArgumentException.class, () -> ops.matvec(weights, 3, 3, x, new float[3]));

        // addInPlace
        float[] dst = {1.0f, -2.0f, 3.0f, 42.0f};
        float[] src = {0.5f, 5.0f, -3.0f, 99.0f};
        ops.addInPlace(dst, src, 3);
        assertArrayEquals(new float[]{1.5f, 3.0f, 0.0f, 42.0f}, dst, 1e-6f);
        assertThrows(IndexOutOfBoundsException.class, () -> ops.addInPlace(dst, src, 5));

        // rmsNorm
        float[] rx = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] rw = {0.5f, 1.0f, -1.0f, 2.0f};
        float eps = 1e-5f;
        float[] rOut = new float[4];
        ops.rmsNorm(rx, rw, eps, rOut);
        double rms = Math.sqrt((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + eps);
        for (int i = 0; i < rx.length; i++) {
            float expected = (float) (rx[i] / rms * rw[i]);
            assertEquals(expected, rOut[i], 1e-6f);
        }

        // rmsNorm with null weight
        float[] rOutNoWeight = new float[4];
        ops.rmsNorm(rx, null, eps, rOutNoWeight);
        for (int i = 0; i < rx.length; i++) {
            assertEquals((float) (rx[i] / rms), rOutNoWeight[i], 1e-6f);
        }

        // layerNorm
        float[] lx = {1.0f, 2.0f, 3.0f, 4.0f};
        float[] lw = {2.0f, 0.5f, 1.0f, -1.0f};
        float[] lb = {0.1f, -0.2f, 0.3f, 0.4f};
        float[] lOut = new float[4];
        ops.layerNorm(lx, lw, lb, eps, lOut);
        double mean = 2.5;
        double var = ((1.5 * 1.5) + (0.5 * 0.5) + (0.5 * 0.5) + (1.5 * 1.5)) / 4.0;
        double std = Math.sqrt(var + eps);
        for (int i = 0; i < lx.length; i++) {
            float expected = (float) (((lx[i] - mean) / std) * lw[i] + lb[i]);
            assertEquals(expected, lOut[i], 1e-6f);
        }

        // layerNorm with null weight/bias on constant vector -> all zeros
        float[] constX = {5.0f, 5.0f, 5.0f};
        float[] constOut = new float[3];
        ops.layerNorm(constX, null, null, eps, constOut);
        assertArrayEquals(new float[]{0.0f, 0.0f, 0.0f}, constOut, 1e-6f);

        // softmaxInPlace on sub-slice with large shifted values for numerical stability
        float[] logits = {-99.0f, 1000.0f, 1001.0f, 1002.0f, 77.0f};
        ops.softmaxInPlace(logits, 1, 3);
        assertEquals(-99.0f, logits[0], 0.0f);
        assertEquals(77.0f, logits[4], 0.0f);
        double e0 = Math.exp(-2.0);
        double e1 = Math.exp(-1.0);
        double e2 = 1.0;
        double sum = e0 + e1 + e2;
        assertEquals((float) (e0 / sum), logits[1], 1e-6f);
        assertEquals((float) (e1 / sum), logits[2], 1e-6f);
        assertEquals((float) (e2 / sum), logits[3], 1e-6f);
        assertEquals(1.0f, logits[1] + logits[2] + logits[3], 1e-6f);
        assertTrue(Float.isFinite(logits[1]) && Float.isFinite(logits[2]) && Float.isFinite(logits[3]));
    }
}
