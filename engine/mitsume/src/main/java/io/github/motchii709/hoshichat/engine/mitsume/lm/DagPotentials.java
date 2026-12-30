package io.github.motchii709.hoshichat.engine.mitsume.lm;

import java.util.Arrays;
import java.util.Objects;

/**
 * Additive Semi-Markov CRF potentials produced by a single-pass Forward or Reverse DAG-CharLM
 * evaluation, matching {@code mitsume-core/src/lm_plan.rs::DagPotentials}.
 */
public final class DagPotentials {
    private final float[] bos;
    private final float[] unary;
    private final float[] eos;
    private final int[] transFrom;
    private final int[] transTo;
    private final float[] transScore;

    public DagPotentials(
            float[] bos,
            float[] unary,
            float[] eos,
            int[] transFrom,
            int[] transTo,
            float[] transScore) {
        this.bos = Objects.requireNonNull(bos, "bos");
        this.unary = Objects.requireNonNull(unary, "unary");
        this.eos = Objects.requireNonNull(eos, "eos");
        this.transFrom = Objects.requireNonNull(transFrom, "transFrom");
        this.transTo = Objects.requireNonNull(transTo, "transTo");
        this.transScore = Objects.requireNonNull(transScore, "transScore");
        if (bos.length != unary.length || bos.length != eos.length) {
            throw new IllegalArgumentException(
                    "bos, unary, and eos must have equal length: "
                            + bos.length + ", " + unary.length + ", " + eos.length);
        }
        if (transFrom.length != transTo.length || transFrom.length != transScore.length) {
            throw new IllegalArgumentException(
                    "transition arrays must have equal length: "
                            + transFrom.length + ", " + transTo.length + ", " + transScore.length);
        }
    }

    /** Creates empty potentials with {@code -Infinity} boundaries and zero unary/transitions. */
    public static DagPotentials empty(int edgeCount) {
        float[] bos = new float[edgeCount];
        float[] unary = new float[edgeCount];
        float[] eos = new float[edgeCount];
        Arrays.fill(bos, Float.NEGATIVE_INFINITY);
        Arrays.fill(eos, Float.NEGATIVE_INFINITY);
        return new DagPotentials(bos, unary, eos, new int[0], new int[0], new float[0]);
    }

    /** Accumulates {@code rw * rpot} into this potential set in place (matching upstream). */
    public void addReverse(DagPotentials rpot, float rw) {
        Objects.requireNonNull(rpot, "rpot");
        int n = Math.min(bos.length, rpot.bos.length);
        for (int i = 0; i < n; i++) {
            if (Float.isFinite(bos[i]) && Float.isFinite(rpot.bos[i])) {
                bos[i] += rw * rpot.bos[i];
            }
            unary[i] += rw * rpot.unary[i];
            if (Float.isFinite(eos[i]) && Float.isFinite(rpot.eos[i])) {
                eos[i] += rw * rpot.eos[i];
            }
        }
        if (transScore.length == rpot.transScore.length) {
            for (int i = 0; i < transScore.length; i++) {
                transScore[i] += rw * rpot.transScore[i];
            }
        }
    }

    public int edgeCount() {
        return bos.length;
    }

    public float[] bos() {
        return bos;
    }

    public float[] unary() {
        return unary;
    }

    public float[] eos() {
        return eos;
    }

    public int[] transFrom() {
        return transFrom;
    }

    public int[] transTo() {
        return transTo;
    }

    public float[] transScore() {
        return transScore;
    }
}
