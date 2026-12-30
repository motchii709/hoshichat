package io.github.motchii709.hoshichat.engine.mitsume.lm;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOps;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOpsProvider;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Pure Java forward/reverse DAG-CharLM and exact Prefix-Trie verifier for all four
 * {@code mitsume-v1} variants ({@code nano}, {@code xsmall}, {@code small}, {@code medium}).
 *
 * <p>Uses {@link TensorOpsProvider#get()} for dot products, dense matvecs, residual adds, norms,
 * and softmax, and matches the upstream NeoX RoPE, GQA, RMSNorm/LayerNorm, and SwiGLU/GELU-erf
 * kernels in {@code mitsume-ggml/cpp/ggml_charlm.cpp}.
 */
public final class CharLmRunner implements CharLmBackend {
    private static final double ROPE_BASE = 10000.0;
    private static final float INV_SQRT2 = 0.7071067811865475f;

    private final CharLmWeights fwd;
    private final CharLmWeights rev; // null if forward-only; == fwd for shared bidirectional
    private final MitsumeConfig config;
    private final DagLmPlan.VocabAdapter vocab;
    private final int maxContext;
    private final int revMaxContext;
    private final int revBos;
    private final TensorOps ops;

    public CharLmRunner(
            CharLmWeights fwd,
            CharLmWeights rev,
            MitsumeConfig config,
            MitsumeVocab vocab,
            int maxContext,
            int revMaxContext,
            int revBos) {
        this(fwd, rev, config, new DagLmPlan.VocabAdapter(vocab), maxContext, revMaxContext, revBos,
                TensorOpsProvider.get());
    }

    public CharLmRunner(
            CharLmWeights fwd,
            CharLmWeights rev,
            MitsumeConfig config,
            DagLmPlan.VocabAdapter vocab,
            int maxContext,
            int revMaxContext,
            int revBos,
            TensorOps ops) {
        this.fwd = Objects.requireNonNull(fwd, "fwd");
        this.rev = rev;
        this.config = config;
        this.vocab = Objects.requireNonNull(vocab, "vocab");
        this.maxContext = maxContext;
        this.revMaxContext = revMaxContext;
        this.revBos = revBos;
        this.ops = Objects.requireNonNull(ops, "ops");
    }

    /**
     * Loads a {@link CharLmRunner} from {@code sf} according to {@code config.lm()}.
     * Returns {@code null} when {@code config.lm()} is absent (Pruner/CRF-only mode).
     */
    public static CharLmRunner load(SafeTensorsFile sf, MitsumeConfig config, MitsumeVocab vocab) {
        Objects.requireNonNull(sf, "sf");
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(vocab, "vocab");
        MitsumeConfig.LmSection lmSec = config.lm();
        if (lmSec == null) {
            return null;
        }
        DagLmPlan.VocabAdapter adapter = new DagLmPlan.VocabAdapter(vocab);
        int outVocabSize = adapter.outputVocabSize();

        if (lmSec.shared() != null) {
            MitsumeConfig.CharLmConfig sc = lmSec.shared();
            CharLmWeights shared = CharLmWeights.load(sf, "lm.shared.", sc, outVocabSize);
            boolean bidir = sc.effectiveSharedBidir();
            int maxCtx = sc.maxContext();
            int revMaxCtx = sc.revMaxContext() != null ? sc.revMaxContext() : maxCtx;
            int revBos = adapter.resolveRevBos(sc.revBos());
            return new CharLmRunner(shared, bidir ? shared : null, config, adapter, maxCtx, revMaxCtx, revBos,
                    TensorOpsProvider.get());
        }
        if (lmSec.fwd() != null) {
            MitsumeConfig.CharLmConfig fc = lmSec.fwd();
            CharLmWeights fwdW = CharLmWeights.load(sf, "lm.fwd.", fc, outVocabSize);
            CharLmWeights revW = null;
            int maxCtx = fc.maxContext();
            int revMaxCtx = 0;
            int revBos = adapter.bosId();
            if (lmSec.rev() != null) {
                MitsumeConfig.CharLmConfig rc = lmSec.rev();
                revW = CharLmWeights.load(sf, "lm.rev.", rc, outVocabSize);
                revMaxCtx = rc.revMaxContext() != null ? rc.revMaxContext() : rc.maxContext();
                revBos = adapter.resolveRevBos(rc.revBos());
            }
            return new CharLmRunner(fwdW, revW, config, adapter, maxCtx, revMaxCtx, revBos,
                    TensorOpsProvider.get());
        }
        return null;
    }

    public CharLmWeights fwdWeights() {
        return fwd;
    }

    public CharLmWeights revWeights() {
        return rev;
    }

    public MitsumeConfig config() {
        return config;
    }

    public DagLmPlan.VocabAdapter vocabAdapter() {
        return vocab;
    }

    @Override
    public boolean hasReverse() {
        return rev != null;
    }

    @Override
    public int maxContext() {
        return maxContext;
    }

    @Override
    public int revMaxContext() {
        return revMaxContext;
    }

    @Override
    public int revBos() {
        return revBos;
    }

    /** Evaluates a 1-pass Forward DAG plan and returns gathered log-probabilities {@code [qRows.length]}. */
    @Override
    public float[] evalDagForward(DagLmPlan.ForwardPlan plan) {
        Objects.requireNonNull(plan, "plan");
        int[] qRows = plan.qRows();
        int[] qToks = plan.qToks();
        if (qRows.length == 0 || plan.isEmpty()) {
            return new float[qRows.length];
        }
        int[] prefixIds = plan.prefixIds();
        int[] dagToks = plan.dagToks();
        int[] dagPos = plan.dagPos();
        int pLen = prefixIds.length;
        int mLen = dagToks.length;
        int total = pLen + mLen;

        int[] toks = new int[total];
        int[] pos = new int[total];
        System.arraycopy(prefixIds, 0, toks, 0, pLen);
        System.arraycopy(dagToks, 0, toks, pLen, mLen);
        for (int p = 0; p < pLen; p++) {
            pos[p] = Math.min(p, DagLmPlan.MAX_POSITION);
        }
        System.arraycopy(dagPos, 0, pos, pLen, mLen);

        return forwardAndGather(fwd, toks, pos, plan.mask(), plan.maskCols(), qRows, qToks);
    }

    /** Evaluates a 1-pass Reverse DAG plan and returns gathered log-probabilities {@code [qRows.length]}. */
    @Override
    public float[] evalDagReverse(DagLmPlan.ReversePlan plan) {
        Objects.requireNonNull(plan, "plan");
        if (rev == null) {
            throw new IllegalStateException("Reverse CharLM is not available for this model");
        }
        int[] qRows = plan.qRows();
        int[] qToks = plan.qToks();
        if (qRows.length == 0 || plan.isEmpty()) {
            return new float[qRows.length];
        }
        int seqLen = plan.toks().length;
        return forwardAndGather(rev, plan.toks(), plan.pos(), plan.mask(), seqLen, qRows, qToks);
    }

    /**
     * Evaluates a batched exact forward verification plan using a lossless Prefix-Trie in a single
     * transformer pass, matching {@code mg_charlm_exact_forward}.
     */
    @Override
    public float[] evalExactForward(DagLmPlan.ExactForwardPlan plan) {
        Objects.requireNonNull(plan, "plan");
        int nCands = plan.nCands();
        int maxC = plan.maxC();
        float[] outSums = new float[nCands];
        if (nCands == 0 || maxC == 0) {
            return outSums;
        }
        int[] prefixIds = plan.prefixIds();
        int pLen = prefixIds.length;
        int[] targets = plan.targets();
        float[] keep = plan.keep();

        List<Integer> trieToks = new ArrayList<>();
        List<Integer> triePos = new ArrayList<>();
        List<Integer> trieParent = new ArrayList<>();
        Map<Long, Integer> trieMap = new HashMap<>();

        List<Integer> qRows = new ArrayList<>();
        List<Integer> qToks = new ArrayList<>();
        List<Integer> qCand = new ArrayList<>();

        for (int r = 0; r < nCands; r++) {
            int rowOff = r * maxC;
            int lenR = 0;
            for (int t = 0; t < maxC; t++) {
                if (keep[rowOff + t] > 0.5f) {
                    lenR = t + 1;
                }
            }
            if (lenR == 0) {
                continue;
            }
            // First target token is predicted from the last prefix row (<sep>).
            qRows.add(pLen - 1);
            qToks.add(targets[rowOff]);
            qCand.add(r);

            int parent = -1;
            for (int t = 0; t + 1 < lenR; t++) {
                int tok = targets[rowOff + t];
                long key = (((long) (parent + 1)) << 32) | (tok & 0xFFFFFFFFL);
                Integer existing = trieMap.get(key);
                int nid;
                if (existing != null) {
                    nid = existing;
                } else {
                    nid = trieToks.size();
                    trieMap.put(key, nid);
                    trieToks.add(tok);
                    triePos.add(Math.min(pLen + t, DagLmPlan.MAX_POSITION));
                    trieParent.add(parent);
                }
                if (keep[rowOff + t + 1] > 0.5f) {
                    qRows.add(pLen + nid);
                    qToks.add(targets[rowOff + t + 1]);
                    qCand.add(r);
                }
                parent = nid;
            }
        }
        if (qRows.isEmpty()) {
            return outSums;
        }

        int mLen = trieToks.size();
        int total = pLen + mLen;
        int[] toks = new int[total];
        int[] pos = new int[total];
        System.arraycopy(prefixIds, 0, toks, 0, pLen);
        for (int p = 0; p < pLen; p++) {
            pos[p] = Math.min(p, DagLmPlan.MAX_POSITION);
        }
        for (int m = 0; m < mLen; m++) {
            toks[pLen + m] = trieToks.get(m);
            pos[pLen + m] = triePos.get(m);
        }

        float[] mask = new float[total * total];
        Arrays.fill(mask, Float.NEGATIVE_INFINITY);
        for (int p = 0; p < pLen; p++) {
            int off = p * total;
            for (int k = 0; k <= p; k++) {
                mask[off + k] = 0.0f;
            }
        }
        for (int m = 0; m < mLen; m++) {
            int off = (pLen + m) * total;
            for (int p = 0; p < pLen; p++) {
                mask[off + p] = 0.0f;
            }
            int cur = m;
            while (cur >= 0) {
                mask[off + pLen + cur] = 0.0f;
                cur = trieParent.get(cur);
            }
        }

        float[] lp = forwardAndGather(fwd, toks, pos, mask, total, toIntArray(qRows), toIntArray(qToks));
        for (int i = 0; i < qCand.size(); i++) {
            outSums[qCand.get(i)] += lp[i];
        }
        return outSums;
    }

    /**
     * Evaluates a batched exact reverse verification plan using a lossless Prefix-Trie in a single
     * transformer pass, matching {@code mg_charlm_exact_reverse}.
     *
     * @return a 2-element array {@code {revOut[nCands], revCtx[nCands]}}.
     */
    @Override
    public float[][] evalExactReverse(DagLmPlan.ExactReversePlan plan) {
        Objects.requireNonNull(plan, "plan");
        int nCands = plan.nCands();
        int seqLen = plan.seqLen();
        float[] outRev = new float[nCands];
        float[] outCtx = new float[nCands];
        if (rev == null || nCands == 0 || seqLen == 0) {
            return new float[][]{outRev, outCtx};
        }
        int[] inputs = plan.inputs();
        int[] targets = plan.targets();
        float[] outMask = plan.outMask();
        float[] ctxMask = plan.ctxMask();

        List<Integer> trieToks = new ArrayList<>();
        List<Integer> triePos = new ArrayList<>();
        List<Integer> trieParent = new ArrayList<>();
        Map<Long, Integer> trieMap = new HashMap<>();

        List<Integer> qRows = new ArrayList<>();
        List<Integer> qToks = new ArrayList<>();
        List<Integer> qCand = new ArrayList<>();
        List<Boolean> qIsCtx = new ArrayList<>();

        for (int r = 0; r < nCands; r++) {
            int rowOff = r * seqLen;
            int lenR = 0;
            for (int t = 0; t < seqLen; t++) {
                if (outMask[rowOff + t] > 0.5f || ctxMask[rowOff + t] > 0.5f) {
                    lenR = t + 1;
                }
            }
            int parent = -1;
            for (int t = 0; t < lenR; t++) {
                int tok = inputs[rowOff + t];
                long key = (((long) (parent + 1)) << 32) | (tok & 0xFFFFFFFFL);
                Integer existing = trieMap.get(key);
                int nid;
                if (existing != null) {
                    nid = existing;
                } else {
                    nid = trieToks.size();
                    trieMap.put(key, nid);
                    trieToks.add(tok);
                    triePos.add(Math.min(t, DagLmPlan.MAX_POSITION));
                    trieParent.add(parent);
                }
                boolean isO = outMask[rowOff + t] > 0.5f;
                boolean isC = ctxMask[rowOff + t] > 0.5f;
                if (isO || isC) {
                    qRows.add(nid);
                    qToks.add(targets[rowOff + t]);
                    qCand.add(r);
                    qIsCtx.add(isC);
                }
                parent = nid;
            }
        }
        if (qRows.isEmpty()) {
            return new float[][]{outRev, outCtx};
        }

        int mLen = trieToks.size();
        int[] toks = toIntArray(trieToks);
        int[] pos = toIntArray(triePos);
        float[] mask = new float[mLen * mLen];
        Arrays.fill(mask, Float.NEGATIVE_INFINITY);
        for (int m = 0; m < mLen; m++) {
            int off = m * mLen;
            int cur = m;
            while (cur >= 0) {
                mask[off + cur] = 0.0f;
                cur = trieParent.get(cur);
            }
        }

        float[] lp = forwardAndGather(rev, toks, pos, mask, mLen, toIntArray(qRows), toIntArray(qToks));
        for (int i = 0; i < qCand.size(); i++) {
            int c = qCand.get(i);
            if (qIsCtx.get(i)) {
                outCtx[c] += lp[i];
            } else {
                outRev[c] += lp[i];
            }
        }
        return new float[][]{outRev, outCtx};
    }

    /**
     * Exact forward sequence log-probability {@code log p(candidate <eos> | <bos> context <sep>)}.
     */
    public float scoreExactSequence(String context, String candidate) {
        Objects.requireNonNull(candidate, "candidate");
        DagLmPlan.ExactForwardPlan plan = DagLmPlan.buildExactForward(
                vocab, context == null ? "" : context, maxContext, List.of(candidate));
        return evalExactForward(plan)[0];
    }

    /**
     * Exact reverse sequence log-probability {@code revOut + revCtx} for a single candidate.
     */
    public float scoreExactReverseSequence(String context, String candidate) {
        Objects.requireNonNull(candidate, "candidate");
        if (rev == null) {
            return 0.0f;
        }
        DagLmPlan.ExactReversePlan plan = DagLmPlan.buildExactReverse(
                vocab, context == null ? "" : context, revMaxContext, revBos, List.of(candidate));
        float[][] res = evalExactReverse(plan);
        return res[0][0] + res[1][0];
    }

    private float[] forwardAndGather(
            CharLmWeights w,
            int[] toks,
            int[] pos,
            float[] mask,
            int maskCols,
            int[] qRows,
            int[] qToks) {
        int seqLen = toks.length;
        int dModel = w.dModel();
        int embDim = w.embDim();
        int embRows = w.embRows();
        int heads = w.heads();
        int kvHeads = w.kvHeads();
        int headDim = w.headDim();
        int kvDim = kvHeads * headDim;
        int qkvOut = dModel + 2 * kvDim;
        int groupSize = heads / kvHeads;
        float attnScale = (float) (1.0 / Math.sqrt(headDim));

        // 1. Token embeddings [seqLen, dModel]
        float[][] x = new float[seqLen][dModel];
        float[] embTable = w.embWeight();
        float[] embProjIn = w.embProjIn();
        float[] embScratch = embDim != dModel ? new float[embDim] : null;
        for (int t = 0; t < seqLen; t++) {
            int tok = toks[t];
            if (tok < 0 || tok >= embRows) {
                tok = Math.min(Math.max(0, vocab.unkId()), embRows - 1);
            }
            int srcOff = tok * embDim;
            if (embProjIn == null) {
                System.arraycopy(embTable, srcOff, x[t], 0, dModel);
            } else {
                System.arraycopy(embTable, srcOff, embScratch, 0, embDim);
                ops.matvec(embProjIn, dModel, embDim, embScratch, x[t]);
            }
        }

        // Reusable activation buffers
        float[] normBuf = new float[dModel];
        float[] qkvBuf = new float[qkvOut];
        float[][] q = new float[seqLen][dModel];
        float[][] k = new float[seqLen][kvDim];
        float[][] v = new float[seqLen][kvDim];
        float[] scores = new float[seqLen];
        float[] attnOut = new float[dModel];
        float[] projOut = new float[dModel];

        // 2. Transformer layers
        CharLmWeights.LayerWeights[] blocks = w.blocks();
        float normEps = w.normEps();
        boolean useRmsNorm = w.useRmsNorm();
        boolean isSwiGlu = w.isSwiGlu();

        for (CharLmWeights.LayerWeights blk : blocks) {
            // Compute normalized Q, K, V for all positions and apply NeoX RoPE to Q and K.
            for (int t = 0; t < seqLen; t++) {
                applyNorm(x[t], blk.ln1Weight(), blk.ln1Bias(), normEps, useRmsNorm, normBuf);
                ops.matvec(blk.qkvWeight(), qkvOut, dModel, normBuf, qkvBuf);
                System.arraycopy(qkvBuf, 0, q[t], 0, dModel);
                System.arraycopy(qkvBuf, dModel, k[t], 0, kvDim);
                System.arraycopy(qkvBuf, dModel + kvDim, v[t], 0, kvDim);
                applyRopeNeox(q[t], heads, headDim, pos[t]);
                applyRopeNeox(k[t], kvHeads, headDim, pos[t]);
            }

            // Multi-head / GQA attention with soft-bias mask + residual
            for (int t = 0; t < seqLen; t++) {
                Arrays.fill(attnOut, 0.0f);
                int maskOff = t * maskCols;
                for (int h = 0; h < heads; h++) {
                    int kvh = h / groupSize;
                    int qOff = h * headDim;
                    int kvOff = kvh * headDim;
                    boolean anyFinite = false;
                    for (int c = 0; c < seqLen; c++) {
                        float bias = mask[maskOff + c];
                        if (bias == Float.NEGATIVE_INFINITY) {
                            scores[c] = Float.NEGATIVE_INFINITY;
                        } else {
                            scores[c] = ops.dot(q[t], qOff, k[c], kvOff, headDim) * attnScale + bias;
                            anyFinite = true;
                        }
                    }
                    if (!anyFinite) {
                        continue;
                    }
                    ops.softmaxInPlace(scores, 0, seqLen);
                    for (int c = 0; c < seqLen; c++) {
                        float prob = scores[c];
                        if (prob == 0.0f) {
                            continue;
                        }
                        float[] vc = v[c];
                        for (int d = 0; d < headDim; d++) {
                            attnOut[qOff + d] += prob * vc[kvOff + d];
                        }
                    }
                }
                ops.matvec(blk.projWeight(), dModel, dModel, attnOut, projOut);
                ops.addInPlace(x[t], projOut, dModel);
            }

            // Pre-norm FFN (SwiGLU or GELU-erf) + residual
            int ffnDim = blk.ffnDim();
            float[] fc1Out = new float[ffnDim];
            float[] gateOut = isSwiGlu ? new float[ffnDim] : null;
            for (int t = 0; t < seqLen; t++) {
                applyNorm(x[t], blk.ln2Weight(), blk.ln2Bias(), normEps, useRmsNorm, normBuf);
                ops.matvec(blk.fc1Weight(), ffnDim, dModel, normBuf, fc1Out);
                if (isSwiGlu) {
                    ops.matvec(blk.fcGateWeight(), ffnDim, dModel, normBuf, gateOut);
                    for (int i = 0; i < ffnDim; i++) {
                        float g = gateOut[i];
                        float silu = g / (1.0f + (float) Math.exp(-g));
                        fc1Out[i] = silu * fc1Out[i];
                    }
                } else {
                    for (int i = 0; i < ffnDim; i++) {
                        fc1Out[i] = geluErf(fc1Out[i]);
                    }
                }
                ops.matvec(blk.fc2Weight(), dModel, ffnDim, fc1Out, projOut);
                ops.addInPlace(x[t], projOut, dModel);
            }
        }

        // 3. Deduplicate queried rows so each unique state is normalized & projected once.
        int nQueries = qRows.length;
        int[] rowMap = new int[seqLen];
        Arrays.fill(rowMap, -1);
        int[] uniqueRows = new int[nQueries];
        int[] localRows = new int[nQueries];
        int uniqueCount = 0;
        for (int i = 0; i < nQueries; i++) {
            int r = qRows[i];
            if (rowMap[r] < 0) {
                rowMap[r] = uniqueCount;
                uniqueRows[uniqueCount++] = r;
            }
            localRows[i] = rowMap[r];
        }

        int outV = w.outputVocabSize();
        float[] embProjOut = w.embProjOut();
        float[] headInput = embProjOut != null ? new float[embDim] : normBuf;
        float[] logits = new float[outV];

        // Track per-unique-row target tokens so we don't store a giant [U, V] logits matrix.
        List<List<Integer>> queriesByUnique = new ArrayList<>(uniqueCount);
        for (int u = 0; u < uniqueCount; u++) {
            queriesByUnique.add(new ArrayList<>(2));
        }
        for (int i = 0; i < nQueries; i++) {
            queriesByUnique.get(localRows[i]).add(i);
        }

        float[] outLogprobs = new float[nQueries];
        for (int u = 0; u < uniqueCount; u++) {
            applyNorm(x[uniqueRows[u]], w.normWeight(), w.normBias(), normEps, useRmsNorm, normBuf);
            if (embProjOut != null) {
                ops.matvec(embProjOut, embDim, dModel, normBuf, headInput);
            }
            ops.matvec(embTable, outV, embDim, headInput, logits);
            double lse = logSumExp(logits, outV);
            for (int qi : queriesByUnique.get(u)) {
                int tok = qToks[qi];
                if (tok >= 0 && tok < outV) {
                    outLogprobs[qi] = (float) (logits[tok] - lse);
                } else {
                    outLogprobs[qi] = (float) (-lse);
                }
            }
        }
        return outLogprobs;
    }

    private void applyNorm(
            float[] x, float[] weight, float[] bias, float eps, boolean useRmsNorm, float[] out) {
        if (useRmsNorm) {
            ops.rmsNorm(x, weight, eps, out);
        } else {
            ops.layerNorm(x, weight, bias, eps, out);
        }
    }

    /** Applies NeoX-style rotary position embedding ({@code GGML_ROPE_TYPE_NEOX}) in place. */
    private static void applyRopeNeox(float[] vec, int heads, int headDim, int position) {
        int half = headDim / 2;
        for (int h = 0; h < heads; h++) {
            int off = h * headDim;
            for (int d = 0; d < half; d++) {
                double invFreq = Math.pow(ROPE_BASE, (-2.0 * d) / headDim);
                double angle = position * invFreq;
                float cos = (float) Math.cos(angle);
                float sin = (float) Math.sin(angle);
                float x0 = vec[off + d];
                float x1 = vec[off + d + half];
                vec[off + d] = x0 * cos - x1 * sin;
                vec[off + d + half] = x0 * sin + x1 * cos;
            }
        }
    }

    /** Exact GELU(erf) using Abramowitz & Stegun 7.1.26 (matches {@code ggml_common.hpp::fast_gelu_erf_f32}). */
    static float geluErf(float x) {
        double z = x * INV_SQRT2;
        double az = Math.abs(z);
        double t = 1.0 / (1.0 + 0.3275911 * az);
        double poly = t * (0.254829592
                + t * (-0.284496736
                + t * (1.421413741
                + t * (-1.453152027
                + t * 1.061405429))));
        double erfcAz = poly * Math.exp(-az * az);
        double erfZ = z >= 0.0 ? (1.0 - erfcAz) : (erfcAz - 1.0);
        return (float) (0.5 * x * (1.0 + erfZ));
    }

    private static double logSumExp(float[] values, int len) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < len; i++) {
            if (values[i] > max) {
                max = values[i];
            }
        }
        if (!Float.isFinite(max)) {
            return max;
        }
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += Math.exp((double) values[i] - (double) max);
        }
        return max + Math.log(sum);
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] out = new int[list.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = list.get(i);
        }
        return out;
    }
}
