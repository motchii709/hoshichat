package io.github.motchii709.hoshichat.engine.safetensors;

/**
 * Pure Java 17 IEEE 754 binary16 (FP16) and bfloat16 (BF16) conversion utilities.
 */
public final class HalfFloat {
    private static final float[] FP16_LUT = buildFp16Lut();

    private HalfFloat() {
    }

    private static float[] buildFp16Lut() {
        float[] lut = new float[65536];
        for (int i = 0; i < 65536; i++) {
            lut[i] = fp16ToFloat((short) i);
        }
        return lut;
    }

    /**
     * Converts an IEEE 754 binary16 (FP16) bit pattern to binary32 ({@code float}) using
     * a precomputed 65,536-entry (256 KiB) lookup table.
     * Matches {@link #fp16ToFloat(short)} bit-for-bit for every possible {@code short} value.
     */
    public static float fp16ToFloatFast(short bits) {
        return FP16_LUT[bits & 0xFFFF];
    }

    /**
     * Alias for {@link #fp16ToFloatFast(short)}.
     * Matches {@link #fp16ToFloat(short)} bit-for-bit for every possible {@code short} value.
     */
    public static float fp16ToFloatLut(short bits) {
        return FP16_LUT[bits & 0xFFFF];
    }

    /**
     * Converts a 16-bit bfloat16 bit pattern to IEEE 754 binary32 ({@code float}).
     * Exact for all BF16 values including +/-0, subnormals, +/-Infinity, and NaN.
     */
    public static float bf16ToFloat(short bits) {
        return Float.intBitsToFloat((bits & 0xFFFF) << 16);
    }

    /**
     * Converts an IEEE 754 binary32 ({@code float}) to bfloat16 using round-to-nearest-even.
     * Preserves +/-0, +/-Infinity, and maps any NaN to a quiet BF16 NaN with the original sign.
     */
    public static short floatToBf16(float value) {
        int bits = Float.floatToRawIntBits(value);
        if ((bits & 0x7F800000) == 0x7F800000 && (bits & 0x007FFFFF) != 0) {
            // Canonical quiet NaN preserving sign bit
            return (short) (((bits >>> 16) & 0x8000) | 0x7FC0);
        }
        // Round to nearest, ties to even (BF16 LSB sits at bit 16 of FP32)
        int roundingBias = 0x00007FFF + ((bits >>> 16) & 1);
        return (short) ((bits + roundingBias) >>> 16);
    }

    /**
     * Converts an IEEE 754 binary16 (FP16) bit pattern to binary32 ({@code float}).
     * Exact for all FP16 values including +/-0, subnormals, +/-Infinity, and NaN.
     */
    public static float fp16ToFloat(short bits) {
        int h = bits & 0xFFFF;
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x03FF;

        int result;
        if (exp == 0) {
            if (mant == 0) {
                result = sign;
            } else {
                // Normalize FP16 subnormal into FP32 normal
                int e = -14;
                while ((mant & 0x0400) == 0) {
                    mant <<= 1;
                    e--;
                }
                mant &= 0x03FF;
                int fp32Exp = (e + 127) << 23;
                result = sign | fp32Exp | (mant << 13);
            }
        } else if (exp == 0x1F) {
            if (mant == 0) {
                result = sign | 0x7F800000;
            } else {
                // Quiet NaN preserving sign and shifted payload bits
                result = sign | 0x7FC00000 | (mant << 13);
            }
        } else {
            int fp32Exp = (exp - 15 + 127) << 23;
            result = sign | fp32Exp | (mant << 13);
        }
        return Float.intBitsToFloat(result);
    }

    /**
     * Converts an IEEE 754 binary32 ({@code float}) to binary16 (FP16) using round-to-nearest-even.
     * Handles +/-0, subnormal underflow, overflow to +/-Infinity, and quiet NaN preservation.
     */
    public static short floatToFp16(float value) {
        int bits = Float.floatToRawIntBits(value);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xFF;
        int mant = bits & 0x007FFFFF;

        if (exp == 0xFF) {
            if (mant == 0) {
                return (short) (sign | 0x7C00);
            }
            // Ensure quiet NaN with non-zero mantissa
            int payload = mant >>> 13;
            return (short) (sign | 0x7E00 | payload);
        }

        int newExp = exp - 127 + 15;

        if (newExp >= 0x1F) {
            // Overflow to +/-Infinity
            return (short) (sign | 0x7C00);
        }

        if (newExp <= 0) {
            // Underflow to FP16 subnormal or +/-0
            if (newExp < -10) {
                return (short) sign;
            }
            int sig = mant | 0x00800000;
            int shift = 14 - newExp;
            int subMant = sig >>> shift;
            int remainder = sig & ((1 << shift) - 1);
            int halfway = 1 << (shift - 1);
            if (remainder > halfway || (remainder == halfway && (subMant & 1) != 0)) {
                subMant++;
            }
            // Note: carry from 0x03FF yields 0x0400, which encodes the smallest normal (2^-14)
            return (short) (sign | subMant);
        }

        // Normal FP16 range (1 <= newExp <= 30)
        int fp16Mant = mant >>> 13;
        int remainder = mant & 0x1FFF;
        int halfway = 0x1000;
        if (remainder > halfway || (remainder == halfway && (fp16Mant & 1) != 0)) {
            fp16Mant++;
            if (fp16Mant == 0x0400) {
                fp16Mant = 0;
                newExp++;
                if (newExp >= 0x1F) {
                    return (short) (sign | 0x7C00);
                }
            }
        }
        return (short) (sign | (newExp << 10) | fp16Mant);
    }
}
