package io.github.motchii709.hoshichat.engine.zenz;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ZenzEngramHashTest {
    private static final int VOCAB_SIZE = 6000;
    private static final int ROWS_2 = 131072;
    private static final int ROWS_3 = 524288;
    private static final int ROWS_4 = 262144;

    private static final int MARKER_0 = 172;
    private static final int MARKER_1 = 120;
    private static final int MARKER_2 = 203;

    /**
     * Independent literal port of ZenzEngram.slots(ids) from modeling_zenz_hc.py for cross-checking.
     */
    private static ZenzEngramHash.EngramSlots referenceSlots(int[] ids) {
        int pad = 6;
        int[] padded = new int[pad + ids.length];
        Arrays.fill(padded, 0, pad, VOCAB_SIZE);
        System.arraycopy(ids, 0, padded, pad, ids.length);

        int[] salts = {0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F};
        int[] sizes = {ROWS_2, ROWS_3, ROWS_4};

        int[] s2 = new int[ids.length];
        int[] s3 = new int[ids.length];
        int[] s4 = new int[ids.length];

        for (int t = 0; t < ids.length; t++) {
            int[] lags = new int[4];
            boolean[] markers = new boolean[4];
            for (int i = 0; i < 4; i++) {
                markers[i] = padded[pad + t - i] == 203
                        && padded[pad + t - (i + 1)] == 120
                        && padded[pad + t - (i + 2)] == 172;
            }
            boolean recent = markers[0];
            lags[0] = recent ? padded[pad + t - 3] : padded[pad + t];
            int code = (lags[0] + 1) * 0x9E3779B1;

            for (int order = 0; order < 3; order++) {
                int lag = order + 1;
                recent = recent || markers[lag];
                int tok = recent ? padded[pad + t - (lag + 3)] : padded[pad + t - lag];
                code = code ^ ((tok + 1) * salts[order]);
                int mixed = (code ^ ((code >> 16) & 0xFFFF)) * 0x7FEB352D;
                int slot = (mixed ^ ((mixed >> 15) & 0x1FFFF)) & (sizes[order] - 1);
                if (order == 0) {
                    s2[t] = slot;
                } else if (order == 1) {
                    s3[t] = slot;
                } else {
                    s4[t] = slot;
                }
            }
        }
        return new ZenzEngramHash.EngramSlots(s2, s3, s4);
    }

    private static int directSlot(int t0, int t1, int t2, int t3, int orderIndex, int rows) {
        int[] salts = {0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F};
        int[] toks = {t0, t1, t2, t3};
        int code = (toks[0] + 1) * 0x9E3779B1;
        for (int o = 0; o <= orderIndex; o++) {
            code ^= (toks[o + 1] + 1) * salts[o];
        }
        int mixed = (code ^ ((code >> 16) & 0xFFFF)) * 0x7FEB352D;
        return (mixed ^ ((mixed >> 15) & 0x1FFFF)) & (rows - 1);
    }

    @Test
    void emptySequenceReturnsEmptyArrays() {
        ZenzEngramHash hasher = ZenzEngramHash.defaultXSmall();
        ZenzEngramHash.EngramSlots slots = hasher.computeSlots(new int[0]);
        assertEquals(0, slots.slot2().length);
        assertEquals(0, slots.slot3().length);
        assertEquals(0, slots.slot4().length);
    }

    @Test
    void sentinelPaddingAppliesAtSequenceStart() {
        ZenzEngramHash hasher = ZenzEngramHash.defaultXSmall();
        int[] ids = {42, 738, 797, 1234};

        ZenzEngramHash.EngramSlots actual = hasher.computeSlots(ids);
        ZenzEngramHash.EngramSlots expected = referenceSlots(ids);

        assertArrayEquals(expected.slot2(), actual.slot2());
        assertArrayEquals(expected.slot3(), actual.slot3());
        assertArrayEquals(expected.slot4(), actual.slot4());

        // Position 0 sees sentinel (6000) for all negative lags.
        assertEquals(directSlot(42, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, 0, ROWS_2), actual.slot2()[0]);
        assertEquals(directSlot(42, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, 1, ROWS_3), actual.slot3()[0]);
        assertEquals(directSlot(42, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, 2, ROWS_4), actual.slot4()[0]);

        // Position 1 sees token 42 at lag 1 and sentinel at lags 2 and 3.
        assertEquals(directSlot(738, 42, VOCAB_SIZE, VOCAB_SIZE, 0, ROWS_2), actual.slot2()[1]);
        assertEquals(directSlot(738, 42, VOCAB_SIZE, VOCAB_SIZE, 1, ROWS_3), actual.slot3()[1]);
        assertEquals(directSlot(738, 42, VOCAB_SIZE, VOCAB_SIZE, 2, ROWS_4), actual.slot4()[1]);
    }

    @Test
    void outputStartMarkerTransparentlyConnectsReadingToOutput() {
        ZenzEngramHash hasher = ZenzEngramHash.defaultXSmall();
        int r0 = 310;
        int r1 = 311;
        int r2 = 312;
        int o0 = 738; // 京
        int o1 = 797; // 都
        int o2 = 555;
        int o3 = 556;

        int[] ids = {r0, r1, r2, MARKER_0, MARKER_1, MARKER_2, o0, o1, o2, o3};
        ZenzEngramHash.EngramSlots actual = hasher.computeSlots(ids);
        ZenzEngramHash.EngramSlots expected = referenceSlots(ids);

        assertArrayEquals(expected.slot2(), actual.slot2());
        assertArrayEquals(expected.slot3(), actual.slot3());
        assertArrayEquals(expected.slot4(), actual.slot4());

        // t=5 (marker end byte 203): replaces marker triple with [r2, r1, r0] and sentinel beyond start.
        assertEquals(directSlot(r2, r1, r0, VOCAB_SIZE, 0, ROWS_2), actual.slot2()[5]);
        assertEquals(directSlot(r2, r1, r0, VOCAB_SIZE, 1, ROWS_3), actual.slot3()[5]);
        assertEquals(directSlot(r2, r1, r0, VOCAB_SIZE, 2, ROWS_4), actual.slot4()[5]);

        // t=6 (o0): all lags skip U+EE01 and directly see r2, r1, r0.
        assertEquals(directSlot(o0, r2, r1, r0, 0, ROWS_2), actual.slot2()[6]);
        assertEquals(directSlot(o0, r2, r1, r0, 1, ROWS_3), actual.slot3()[6]);
        assertEquals(directSlot(o0, r2, r1, r0, 2, ROWS_4), actual.slot4()[6]);

        // t=7 (o1): lag 1 sees o0; lags 2 and 3 skip U+EE01 to see r2, r1.
        assertEquals(directSlot(o1, o0, r2, r1, 0, ROWS_2), actual.slot2()[7]);
        assertEquals(directSlot(o1, o0, r2, r1, 1, ROWS_3), actual.slot3()[7]);
        assertEquals(directSlot(o1, o0, r2, r1, 2, ROWS_4), actual.slot4()[7]);

        // t=8 (o2): lags 1..2 see o1, o0; lag 3 skips U+EE01 to see r2.
        assertEquals(directSlot(o2, o1, o0, r2, 0, ROWS_2), actual.slot2()[8]);
        assertEquals(directSlot(o2, o1, o0, r2, 1, ROWS_3), actual.slot3()[8]);
        assertEquals(directSlot(o2, o1, o0, r2, 2, ROWS_4), actual.slot4()[8]);

        // t=9 (o3): U+EE01 has exited the 4-gram window.
        assertEquals(directSlot(o3, o2, o1, o0, 0, ROWS_2), actual.slot2()[9]);
        assertEquals(directSlot(o3, o2, o1, o0, 1, ROWS_3), actual.slot3()[9]);
        assertEquals(directSlot(o3, o2, o1, o0, 2, ROWS_4), actual.slot4()[9]);
    }

    @Test
    void otherPuaMarkersAreNotSkipped() {
        ZenzEngramHash hasher = ZenzEngramHash.defaultXSmall();
        // U+EE00 = [172, 120, 202] and U+EE02 = [172, 120, 204] must be hashed literally.
        int[] withEe00 = {300, 301, 302, 172, 120, 202, 700};
        ZenzEngramHash.EngramSlots s0 = hasher.computeSlots(withEe00);
        assertEquals(directSlot(700, 202, 120, 172, 2, ROWS_4), s0.slot4()[6]);
        assertNotEquals(directSlot(700, 302, 301, 300, 2, ROWS_4), s0.slot4()[6]);

        int[] withEe02 = {300, 301, 302, 172, 120, 204, 700};
        ZenzEngramHash.EngramSlots s2 = hasher.computeSlots(withEe02);
        assertEquals(directSlot(700, 204, 120, 172, 2, ROWS_4), s2.slot4()[6]);
        assertNotEquals(directSlot(700, 302, 301, 300, 2, ROWS_4), s2.slot4()[6]);
    }

    @Test
    void slotsAreBoundedDeterministicAndCausal() {
        ZenzEngramHash hasher = ZenzEngramHash.defaultXSmall();
        int[] prefix = {172, 120, 202, 410, 411, 412, 172, 120, 203, 738};
        int[] extended = {172, 120, 202, 410, 411, 412, 172, 120, 203, 738, 797, 888};

        ZenzEngramHash.EngramSlots a = hasher.computeSlots(prefix);
        ZenzEngramHash.EngramSlots b = hasher.computeSlots(prefix);
        ZenzEngramHash.EngramSlots c = hasher.computeSlots(extended);

        assertArrayEquals(a.slot2(), b.slot2());
        assertArrayEquals(a.slot3(), b.slot3());
        assertArrayEquals(a.slot4(), b.slot4());

        for (int i = 0; i < prefix.length; i++) {
            assertTrue(a.slot2()[i] >= 0 && a.slot2()[i] < ROWS_2);
            assertTrue(a.slot3()[i] >= 0 && a.slot3()[i] < ROWS_3);
            assertTrue(a.slot4()[i] >= 0 && a.slot4()[i] < ROWS_4);
            assertEquals(a.slot2()[i], c.slot2()[i]);
            assertEquals(a.slot3()[i], c.slot3()[i]);
            assertEquals(a.slot4()[i], c.slot4()[i]);
        }
    }

    @Test
    void rejectsInvalidConstructorArguments() {
        assertThrows(IllegalArgumentException.class, () -> new ZenzEngramHash(0, ROWS_2, ROWS_3, ROWS_4));
        assertThrows(IllegalArgumentException.class, () -> new ZenzEngramHash(VOCAB_SIZE, 1000, ROWS_3, ROWS_4));
        assertThrows(IllegalArgumentException.class, () -> new ZenzEngramHash(VOCAB_SIZE, ROWS_2, 0, ROWS_4));
        assertThrows(IllegalArgumentException.class, () -> new ZenzEngramHash(VOCAB_SIZE, ROWS_2, ROWS_3, -16));
    }
}
