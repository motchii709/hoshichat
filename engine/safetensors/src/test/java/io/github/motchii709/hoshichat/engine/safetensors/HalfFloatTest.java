package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HalfFloatTest {

    @Test
    void bf16SpecialAndKnownValues() {
        // +0.0 and -0.0 preserving sign bits
        assertEquals(0x00000000, Float.floatToRawIntBits(HalfFloat.bf16ToFloat((short) 0x0000)));
        assertEquals(0x80000000, Float.floatToRawIntBits(HalfFloat.bf16ToFloat((short) 0x8000)));
        assertEquals((short) 0x0000, HalfFloat.floatToBf16(0.0f));
        assertEquals((short) 0x8000, HalfFloat.floatToBf16(-0.0f));

        // Exact representable values
        assertEquals(1.0f, HalfFloat.bf16ToFloat((short) 0x3F80));
        assertEquals((short) 0x3F80, HalfFloat.floatToBf16(1.0f));
        assertEquals(-2.5f, HalfFloat.bf16ToFloat((short) 0xC020));
        assertEquals((short) 0xC020, HalfFloat.floatToBf16(-2.5f));

        // Smallest positive subnormal (0x0001 -> 0x00010000)
        float minSub = Float.intBitsToFloat(0x00010000);
        assertEquals(minSub, HalfFloat.bf16ToFloat((short) 0x0001));
        assertEquals((short) 0x0001, HalfFloat.floatToBf16(minSub));

        // Max finite BF16 (0x7F7F -> 0x7F7F0000)
        float maxFinite = Float.intBitsToFloat(0x7F7F0000);
        assertEquals(maxFinite, HalfFloat.bf16ToFloat((short) 0x7F7F));
        assertEquals((short) 0x7F7F, HalfFloat.floatToBf16(maxFinite));

        // Overflow to +Inf / -Inf
        assertEquals((short) 0x7F80, HalfFloat.floatToBf16(Float.MAX_VALUE));
        assertEquals((short) 0xFF80, HalfFloat.floatToBf16(-Float.MAX_VALUE));

        // Infinities
        assertEquals(Float.POSITIVE_INFINITY, HalfFloat.bf16ToFloat((short) 0x7F80));
        assertEquals(Float.NEGATIVE_INFINITY, HalfFloat.bf16ToFloat((short) 0xFF80));
        assertEquals((short) 0x7F80, HalfFloat.floatToBf16(Float.POSITIVE_INFINITY));
        assertEquals((short) 0xFF80, HalfFloat.floatToBf16(Float.NEGATIVE_INFINITY));

        // NaNs (including signaling NaN input)
        assertTrue(Float.isNaN(HalfFloat.bf16ToFloat((short) 0x7FC0)));
        assertTrue(Float.isNaN(HalfFloat.bf16ToFloat((short) 0x7F81)));
        assertTrue(Float.isNaN(HalfFloat.bf16ToFloat(HalfFloat.floatToBf16(Float.NaN))));
        assertTrue(Float.isNaN(HalfFloat.bf16ToFloat(
                HalfFloat.floatToBf16(Float.intBitsToFloat(0x7F800001)))));
        assertTrue(Float.isNaN(HalfFloat.bf16ToFloat(
                HalfFloat.floatToBf16(Float.intBitsToFloat(0xFF800001)))));
    }

    @Test
    void bf16RoundToNearestEven() {
        // Tie with even LSB (0x3F80 | 0x8000 lower) -> stays 0x3F80
        assertEquals((short) 0x3F80, HalfFloat.floatToBf16(Float.intBitsToFloat(0x3F808000)));
        // Tie with odd LSB (0x3F81 | 0x8000 lower) -> rounds up to 0x3F82
        assertEquals((short) 0x3F82, HalfFloat.floatToBf16(Float.intBitsToFloat(0x3F818000)));
        // Just above tie with even LSB -> rounds up to 0x3F81
        assertEquals((short) 0x3F81, HalfFloat.floatToBf16(Float.intBitsToFloat(0x3F808001)));
        // Just below tie to Inf from max finite BF16 -> stays max finite 0x7F7F
        assertEquals((short) 0x7F7F, HalfFloat.floatToBf16(Float.intBitsToFloat(0x7F7F7FFF)));
        // Exact tie from max finite BF16 (odd) to Inf -> rounds to even +Inf 0x7F80
        assertEquals((short) 0x7F80, HalfFloat.floatToBf16(Float.intBitsToFloat(0x7F7F8000)));
    }

    @Test
    void bf16ExhaustiveRoundtrip() {
        for (int i = 0; i <= 0xFFFF; i++) {
            short bits = (short) i;
            float f = HalfFloat.bf16ToFloat(bits);
            short back = HalfFloat.floatToBf16(f);
            if (Float.isNaN(f)) {
                assertTrue(Float.isNaN(HalfFloat.bf16ToFloat(back)),
                        "Expected NaN roundtrip for BF16 bits 0x" + Integer.toHexString(i));
            } else {
                assertEquals(bits, back,
                        "Roundtrip mismatch for BF16 bits 0x" + Integer.toHexString(i));
            }
        }
    }

    @Test
    void fp16SpecialAndKnownValues() {
        // +0.0 and -0.0 preserving sign bits
        assertEquals(0x00000000, Float.floatToRawIntBits(HalfFloat.fp16ToFloat((short) 0x0000)));
        assertEquals(0x80000000, Float.floatToRawIntBits(HalfFloat.fp16ToFloat((short) 0x8000)));
        assertEquals((short) 0x0000, HalfFloat.floatToFp16(0.0f));
        assertEquals((short) 0x8000, HalfFloat.floatToFp16(-0.0f));

        // Exact representable values
        assertEquals(1.0f, HalfFloat.fp16ToFloat((short) 0x3C00));
        assertEquals((short) 0x3C00, HalfFloat.floatToFp16(1.0f));
        assertEquals(-2.5f, HalfFloat.fp16ToFloat((short) 0xC100));
        assertEquals((short) 0xC100, HalfFloat.floatToFp16(-2.5f));

        // Smallest positive/negative subnormal: 2^-24
        float minSub = Math.scalb(1.0f, -24);
        assertEquals(minSub, HalfFloat.fp16ToFloat((short) 0x0001));
        assertEquals((short) 0x0001, HalfFloat.floatToFp16(minSub));
        assertEquals(-minSub, HalfFloat.fp16ToFloat((short) 0x8001));
        assertEquals((short) 0x8001, HalfFloat.floatToFp16(-minSub));

        // Largest subnormal: 1023 * 2^-24
        float maxSub = 1023.0f * minSub;
        assertEquals(maxSub, HalfFloat.fp16ToFloat((short) 0x03FF));
        assertEquals((short) 0x03FF, HalfFloat.floatToFp16(maxSub));

        // Smallest normal: 2^-14
        float minNormal = Math.scalb(1.0f, -14);
        assertEquals(minNormal, HalfFloat.fp16ToFloat((short) 0x0400));
        assertEquals((short) 0x0400, HalfFloat.floatToFp16(minNormal));

        // Max finite FP16: 65504.0
        assertEquals(65504.0f, HalfFloat.fp16ToFloat((short) 0x7BFF));
        assertEquals((short) 0x7BFF, HalfFloat.floatToFp16(65504.0f));
        assertEquals(-65504.0f, HalfFloat.fp16ToFloat((short) 0xFBFF));
        assertEquals((short) 0xFBFF, HalfFloat.floatToFp16(-65504.0f));

        // Overflow boundaries around 65504 -> Inf (halfway is 65520.0)
        assertEquals((short) 0x7BFF, HalfFloat.floatToFp16(65519.0f));
        assertEquals((short) 0x7C00, HalfFloat.floatToFp16(65520.0f));
        assertEquals((short) 0xFC00, HalfFloat.floatToFp16(-65520.0f));
        assertEquals((short) 0x7C00, HalfFloat.floatToFp16(1e9f));
        assertEquals((short) 0xFC00, HalfFloat.floatToFp16(-1e9f));

        // Infinities
        assertEquals(Float.POSITIVE_INFINITY, HalfFloat.fp16ToFloat((short) 0x7C00));
        assertEquals(Float.NEGATIVE_INFINITY, HalfFloat.fp16ToFloat((short) 0xFC00));
        assertEquals((short) 0x7C00, HalfFloat.floatToFp16(Float.POSITIVE_INFINITY));
        assertEquals((short) 0xFC00, HalfFloat.floatToFp16(Float.NEGATIVE_INFINITY));

        // NaNs (including signaling NaN)
        assertTrue(Float.isNaN(HalfFloat.fp16ToFloat((short) 0x7E00)));
        assertTrue(Float.isNaN(HalfFloat.fp16ToFloat((short) 0x7C01)));
        assertTrue(Float.isNaN(HalfFloat.fp16ToFloat(HalfFloat.floatToFp16(Float.NaN))));
        assertTrue(Float.isNaN(HalfFloat.fp16ToFloat(
                HalfFloat.floatToFp16(Float.intBitsToFloat(0x7F800001)))));
        assertTrue(Float.isNaN(HalfFloat.fp16ToFloat(
                HalfFloat.floatToFp16(Float.intBitsToFloat(0xFF800001)))));
    }

    @Test
    void fp16RoundToNearestEvenAndSubnormalCarry() {
        // Tie between 1.0 (0x3C00, even) and next FP16 (0x3C01) -> stays 0x3C00
        assertEquals((short) 0x3C00, HalfFloat.floatToFp16(Float.intBitsToFloat(0x3F801000)));
        // Tie between 0x3C01 (odd) and 0x3C02 (even) -> rounds to 0x3C02
        assertEquals((short) 0x3C02, HalfFloat.floatToFp16(Float.intBitsToFloat(0x3F803000)));

        // Exact 2^-25 (halfway to smallest subnormal 0x0001) -> ties to even 0
        float halfMinSub = Math.scalb(1.0f, -25);
        assertEquals((short) 0x0000, HalfFloat.floatToFp16(halfMinSub));
        assertEquals((short) 0x8000, HalfFloat.floatToFp16(-halfMinSub));

        // Strictly above 2^-25 -> rounds up to smallest subnormal 0x0001
        float justAboveHalfMinSub = Math.nextUp(halfMinSub);
        assertEquals((short) 0x0001, HalfFloat.floatToFp16(justAboveHalfMinSub));

        // Below 2^-25 -> underflows to signed zero
        assertEquals((short) 0x0000, HalfFloat.floatToFp16(Math.nextDown(halfMinSub)));
        assertEquals((short) 0x8000, HalfFloat.floatToFp16(-Math.nextDown(halfMinSub)));

        // Rounding up from largest subnormal (0x03FF) carries into smallest normal (0x0400)
        float maxSub = 1023.0f * Math.scalb(1.0f, -24);
        float minNormal = Math.scalb(1.0f, -14);
        float midpoint = 0.5f * (maxSub + minNormal);
        assertEquals((short) 0x0400, HalfFloat.floatToFp16(midpoint));
    }

    @Test
    void fp16ExhaustiveRoundtrip() {
        for (int i = 0; i <= 0xFFFF; i++) {
            short bits = (short) i;
            float f = HalfFloat.fp16ToFloat(bits);
            short back = HalfFloat.floatToFp16(f);
            if (Float.isNaN(f)) {
                assertTrue(Float.isNaN(HalfFloat.fp16ToFloat(back)),
                        "Expected NaN roundtrip for FP16 bits 0x" + Integer.toHexString(i));
            } else {
                assertEquals(bits, back,
                        "Roundtrip mismatch for FP16 bits 0x" + Integer.toHexString(i));
            }
        }
    }
}
