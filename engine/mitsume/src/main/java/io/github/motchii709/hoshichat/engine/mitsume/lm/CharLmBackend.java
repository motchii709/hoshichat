package io.github.motchii709.hoshichat.engine.mitsume.lm;

/**
 * Minimal neural-network executor interface for 3-Tier CharLM fusion, mirroring upstream
 * {@code mitsume-core/src/lm_plan.rs::LmBackend}.
 *
 * <p>{@link CharLmRunner} is the production Pure Java implementation; tests can supply compact
 * deterministic implementations to verify every Tier 1/2/3 branch directly.
 */
public interface CharLmBackend {
    boolean hasReverse();

    int maxContext();

    int revMaxContext();

    int revBos();

    /** Evaluates a Forward DAG plan and returns gathered log-probs {@code [plan.qRows().length]}. */
    float[] evalDagForward(DagLmPlan.ForwardPlan plan);

    /** Evaluates a Reverse DAG plan and returns gathered log-probs {@code [plan.qRows().length]}. */
    float[] evalDagReverse(DagLmPlan.ReversePlan plan);

    /** Evaluates an Exact Forward plan and returns per-candidate total log-probs {@code [plan.nCands()]}. */
    float[] evalExactForward(DagLmPlan.ExactForwardPlan plan);

    /**
     * Evaluates an Exact Reverse plan and returns {@code {revOut[nCands], revCtx[nCands]}}.
     */
    float[][] evalExactReverse(DagLmPlan.ExactReversePlan plan);
}
