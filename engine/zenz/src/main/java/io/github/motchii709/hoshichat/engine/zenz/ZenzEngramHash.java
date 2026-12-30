package io.github.motchii709.hoshichat.engine.zenz;

import java.util.Arrays;
import java.util.Objects;

/**
 * Bit-exact Java {@code int32} implementation of {@code ZenzEngram.slots(ids)}
 * from {@code modeling_zenz_hc.py}.
 *
 * <p>The {@code U+EE01} output-start delimiter token triple {@code [172, 120, 203]}
 * (reversed lag pattern {@code at(i)==203 && at(i+1)==120 && at(i+2)==172}) is transparently
 * skipped so n-gram history after {@code U+EE01} connects directly to the reading tokens before it.
 */
public final class ZenzEngramHash {
    public static final int DEFAULT_TABLE2_ROWS = 131072;
    public static final int DEFAULT_TABLE3_ROWS = 524288;
    public static final int DEFAULT_TABLE4_ROWS = 262144;

    static final int MARKER_BYTE_0 = 172; // 0xEE ("î")
    static final int MARKER_BYTE_1 = 120; // 0xB8 ("¸")
    static final int MARKER_BYTE_2 = 203; // 0x81 ("ģ") -> U+EE01

    static final int SEED_MULT = 0x9E3779B1;
    static final int SALT_ORDER_2 = 0x85EBCA77;
    static final int SALT_ORDER_3 = 0xC2B2AE3D;
    static final int SALT_ORDER_4 = 0x27D4EB2F;
    static final int FINALIZER_MULT = 0x7FEB352D;

    private static final int PAD_LENGTH = 6;
    private static final int[] SALTS = {SALT_ORDER_2, SALT_ORDER_3, SALT_ORDER_4};

    private final int sentinelId;
    private final int mask2;
    private final int mask3;
    private final int mask4;

    /**
     * Computed Engram table row indices for 2-gram, 3-gram, and 4-gram orders.
     */
    public record EngramSlots(int[] slot2, int[] slot3, int[] slot4) {
        public EngramSlots {
            Objects.requireNonNull(slot2, "slot2");
            Objects.requireNonNull(slot3, "slot3");
            Objects.requireNonNull(slot4, "slot4");
        }
    }

    public ZenzEngramHash(ZenzConfig config) {
        this(
                Objects.requireNonNull(config, "config").vocabSize(),
                config.engramTableRows(0),
                config.engramTableRows(1),
                config.engramTableRows(2)
        );
    }

    public ZenzEngramHash(int vocabSize, int table2Rows, int table3Rows, int table4Rows) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException("vocabSize must be positive, got " + vocabSize);
        }
        requirePowerOfTwo(table2Rows, "table2Rows");
        requirePowerOfTwo(table3Rows, "table3Rows");
        requirePowerOfTwo(table4Rows, "table4Rows");

        this.sentinelId = vocabSize;
        this.mask2 = table2Rows - 1;
        this.mask3 = table3Rows - 1;
        this.mask4 = table4Rows - 1;
    }

    public static ZenzEngramHash defaultXSmall() {
        return new ZenzEngramHash(
                ZenzConfig.DEFAULT_VOCAB_SIZE,
                DEFAULT_TABLE2_ROWS,
                DEFAULT_TABLE3_ROWS,
                DEFAULT_TABLE4_ROWS
        );
    }

    /**
     * Computes 2-gram, 3-gram, and 4-gram Engram lookup slots for every position in {@code tokenIds}.
     */
    public EngramSlots computeSlots(int[] tokenIds) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        int len = tokenIds.length;
        if (len == 0) {
            return new EngramSlots(new int[0], new int[0], new int[0]);
        }

        int[] padded = new int[PAD_LENGTH + len];
        Arrays.fill(padded, 0, PAD_LENGTH, sentinelId);
        System.arraycopy(tokenIds, 0, padded, PAD_LENGTH, len);

        int[] slot2 = new int[len];
        int[] slot3 = new int[len];
        int[] slot4 = new int[len];
        int[] masks = {mask2, mask3, mask4};

        for (int t = 0; t < len; t++) {
            int base = PAD_LENGTH + t;

            boolean recent = isOutputStartMarker(padded, base, 0);
            int token0 = recent ? padded[base - 3] : padded[base];
            int code = (token0 + 1) * SEED_MULT;

            for (int order = 0; order < 3; order++) {
                int lag = order + 1;
                recent |= isOutputStartMarker(padded, base, lag);
                int token = recent ? padded[base - (lag + 3)] : padded[base - lag];
                code ^= (token + 1) * SALTS[order];

                int mixed = (code ^ ((code >> 16) & 0xFFFF)) * FINALIZER_MULT;
                int slot = (mixed ^ ((mixed >> 15) & 0x1FFFF)) & masks[order];
                if (order == 0) {
                    slot2[t] = slot;
                } else if (order == 1) {
                    slot3[t] = slot;
                } else {
                    slot4[t] = slot;
                }
            }
        }

        return new EngramSlots(slot2, slot3, slot4);
    }

    /**
     * Computes 2-gram, 3-gram, and 4-gram Engram lookup slots for a single position {@code pos}
     * within {@code tokenIds} without allocating temporary arrays.
     *
     * <p>Writes {@code [slot2, slot3, slot4]} into {@code outSlots[0..2]}.
     */
    public void computeSlotAt(int[] tokenIds, int pos, int[] outSlots) {
        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(outSlots, "outSlots");
        if (pos < 0 || pos >= tokenIds.length) {
            throw new IndexOutOfBoundsException("pos " + pos + " out of bounds for length " + tokenIds.length);
        }
        if (outSlots.length < 3) {
            throw new IllegalArgumentException("outSlots length must be >= 3, got " + outSlots.length);
        }

        boolean recent = isOutputStartMarkerAt(tokenIds, pos, 0);
        int token0 = recent ? tokenAt(tokenIds, pos, 3) : tokenAt(tokenIds, pos, 0);
        int code = (token0 + 1) * SEED_MULT;

        recent |= isOutputStartMarkerAt(tokenIds, pos, 1);
        int token1 = recent ? tokenAt(tokenIds, pos, 4) : tokenAt(tokenIds, pos, 1);
        code ^= (token1 + 1) * SALT_ORDER_2;
        outSlots[0] = finalizeSlot(code, mask2);

        recent |= isOutputStartMarkerAt(tokenIds, pos, 2);
        int token2 = recent ? tokenAt(tokenIds, pos, 5) : tokenAt(tokenIds, pos, 2);
        code ^= (token2 + 1) * SALT_ORDER_3;
        outSlots[1] = finalizeSlot(code, mask3);

        recent |= isOutputStartMarkerAt(tokenIds, pos, 3);
        int token3 = recent ? tokenAt(tokenIds, pos, 6) : tokenAt(tokenIds, pos, 3);
        code ^= (token3 + 1) * SALT_ORDER_4;
        outSlots[2] = finalizeSlot(code, mask4);
    }

    private static int finalizeSlot(int code, int mask) {
        int mixed = (code ^ ((code >> 16) & 0xFFFF)) * FINALIZER_MULT;
        return (mixed ^ ((mixed >> 15) & 0x1FFFF)) & mask;
    }

    private int tokenAt(int[] tokenIds, int pos, int lag) {
        int idx = pos - lag;
        return idx < 0 ? sentinelId : tokenIds[idx];
    }

    private boolean isOutputStartMarkerAt(int[] tokenIds, int pos, int lag) {
        return tokenAt(tokenIds, pos, lag) == MARKER_BYTE_2
                && tokenAt(tokenIds, pos, lag + 1) == MARKER_BYTE_1
                && tokenAt(tokenIds, pos, lag + 2) == MARKER_BYTE_0;
    }

    public int sentinelId() {
        return sentinelId;
    }

    public int table2Rows() {
        return mask2 + 1;
    }

    public int table3Rows() {
        return mask3 + 1;
    }

    public int table4Rows() {
        return mask4 + 1;
    }

    private static boolean isOutputStartMarker(int[] padded, int base, int lag) {
        return padded[base - lag] == MARKER_BYTE_2
                && padded[base - (lag + 1)] == MARKER_BYTE_1
                && padded[base - (lag + 2)] == MARKER_BYTE_0;
    }

    private static void requirePowerOfTwo(int value, String name) {
        if (value <= 0 || (value & (value - 1)) != 0) {
            throw new IllegalArgumentException(name + " must be a positive power of two, got " + value);
        }
    }
}
