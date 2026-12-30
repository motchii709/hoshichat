package io.github.motchii709.hoshichat.engine.mitsume.decode;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;

/**
 * 3-Tier bidirectional CharLM fusion parameters matching
 * {@code mitsume-core/src/lm_plan.rs::ThreeTierConfig} and {@code mitsume-ggml/src/lib.rs}.
 */
public record ThreeTierConfig(
        float rw,
        float rc,
        float prunerWeight,
        float revGate,
        float verifyGate,
        float priorWeight,
        Float exactPrunerWeight,
        float finalistGap,
        int maxFinalists) {

    public static final float DEFAULT_RW = 0.40f;
    public static final float DEFAULT_RC = 0.75f;
    public static final float DEFAULT_PRUNER_WEIGHT = 0.25f;
    public static final float DEFAULT_REV_GATE = 2.5f;
    public static final float DEFAULT_VERIFY_GATE = 4.0f;
    public static final float DEFAULT_PRIOR_WEIGHT = 0.15f;
    public static final float DEFAULT_FINALIST_GAP = 6.0f;
    public static final int DEFAULT_MAX_FINALISTS = 5;

    /** Upstream default configuration. */
    public static ThreeTierConfig defaults() {
        return new ThreeTierConfig(
                DEFAULT_RW,
                DEFAULT_RC,
                DEFAULT_PRUNER_WEIGHT,
                DEFAULT_REV_GATE,
                DEFAULT_VERIFY_GATE,
                DEFAULT_PRIOR_WEIGHT,
                null,
                DEFAULT_FINALIST_GAP,
                DEFAULT_MAX_FINALISTS);
    }

    /**
     * Resolves fusion hyperparameters from {@link MitsumeConfig} matching
     * {@code mitsume-ggml/src/lib.rs::GgmlRuntime::open}.
     */
    public static ThreeTierConfig fromConfig(MitsumeConfig config) {
        if (config == null || config.lm() == null) {
            return defaults();
        }
        float rw = DEFAULT_RW;
        float rc = DEFAULT_RC;
        float pw = DEFAULT_PRUNER_WEIGHT;
        float revGate = DEFAULT_REV_GATE;
        Float exactPw = null;

        MitsumeConfig.LmSection lm = config.lm();
        if (lm.shared() != null) {
            MitsumeConfig.CharLmConfig sc = lm.shared();
            if (sc.weight() != null) {
                rw = sc.weight();
            }
            if (sc.revCtxWeight() != null) {
                rc = sc.revCtxWeight();
            }
            if (sc.crfWeight() != null) {
                pw = sc.crfWeight();
            }
            if (sc.exactPrunerWeight() != null) {
                exactPw = sc.exactPrunerWeight();
            }
            if (sc.gate() != null) {
                revGate = sc.gate();
            }
        } else if (lm.fwd() != null) {
            MitsumeConfig.CharLmConfig fc = lm.fwd();
            if (fc.crfWeight() != null) {
                pw = fc.crfWeight();
            }
            if (fc.exactPrunerWeight() != null) {
                exactPw = fc.exactPrunerWeight();
            }
        }
        return new ThreeTierConfig(
                rw,
                rc,
                pw,
                revGate,
                DEFAULT_VERIFY_GATE,
                DEFAULT_PRIOR_WEIGHT,
                exactPw,
                DEFAULT_FINALIST_GAP,
                DEFAULT_MAX_FINALISTS);
    }
}
