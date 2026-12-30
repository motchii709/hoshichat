package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class HalfFloatLutTest {

    @Test
    void fp16LutMatchesReferenceBitForBitAcrossAll65536Patterns() {
        for (int i = 0; i <= 0xFFFF; i++) {
            short bits = (short) i;
            int expected = Float.floatToRawIntBits(HalfFloat.fp16ToFloat(bits));
            int actualFast = Float.floatToRawIntBits(HalfFloat.fp16ToFloatFast(bits));
            int actualLut = Float.floatToRawIntBits(HalfFloat.fp16ToFloatLut(bits));
            assertEquals(expected, actualFast,
                    "fp16ToFloatFast mismatch for bits 0x" + Integer.toHexString(i));
            assertEquals(expected, actualLut,
                    "fp16ToFloatLut mismatch for bits 0x" + Integer.toHexString(i));
        }
    }
}
