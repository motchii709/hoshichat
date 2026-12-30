package io.github.motchii709.hoshichat.engine.mitsume.lm;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix;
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
 * Optimized Pure Java forward/reverse DAG-CharLM and exact Prefix-Trie verifier for all four
 * {@code mitsume-v1} variants ({@code nano}, {@code xsmall}, {@code small}, {@code medium}).
 *
 * <p>Executes batched Q8×Q8 GEMMs ({@link TensorOps#gemmQ8Parallel}) over flat contiguous buffers,
 * precomputed NeoX RoPE {@code cos}/{@code sin} tables, vectorized {@code siluMulInPlace} /
 * {@code geluErfInPlace}, and a deduplicated batched vocab head across unique {@code qRows}.
 * On {@code nano} 2-band adaptive embeddings, evaluates head and factored tail logits directly
 * without expanding the full {@code [vocab, dModel]} matrix.
 */
public final class CharLmRunner implements CharLmBackend {
    private static final double ROPE_BASE = 10000.0;
    private static final int DEFAULT_MAX_THREADS = 4;

    private final CharLmWeights fwd;
    private final CharLmWeights rev; // null if forward-only; == fwd for shared bidirectional
    private final MitsumeConfig config;
    private final DagLmPlan.VocabAdapter vocab;
    private final int maxContext;
    private final int revMaxContext;
    private final int revBos;
    private final TensorOps ops;
    private final int threads;
    private final float[] fwdRopeCos;
    private final float[] fwdRopeSin;
    private final float[] revRopeCos;
    private final float[] revRopeSin;

    public CharLmRunner(
            CharLmWeights fwd,
            CharLmWeights rev,
            MitsumeConfig config,
            MitsumeVocab vocab,
            int maxContext,
            int revMaxContext,
            int revBos) {
        this(fwd, rev, config, new DagLmPlan.VocabAdapter(vocab), maxContext, revMaxContext, revBos,
                TensorOpsProvider.get(), 0);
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
        this(fwd, rev, config, vocab, maxContext, revMaxContext, revBos, ops, 0);
    }

    public CharLmRunner(
            CharLmWeights fwd,
            CharLmWeights rev,
            MitsumeConfig config,
            DagLmPlan.VocabAdapter vocab,
            int maxContext,
            int revMaxContext,
            int revBos,
            TensorOps ops,
            int threads) {
        this.fwd = Objects.requireNonNull(fwd, "fwd");
        this.rev = rev;
        this.config = config;
        this.vocab = Objects.requireNonNull(vocab, "vocab");
        this.maxContext = maxContext;
        this.revMaxContext = revMaxContext;
        this.revBos = revBos;
        this.ops = Objects.requireNonNull(ops, "ops");
        this.threads = resolveThreads(threads);

        int fwdHalf = fwd.headDim() / 2;
        float[][] fwdRope = buildRopeTables(DagLmPlan.MAX_POSITION, fwd.headDim());
        this.fwdRopeCos = fwdRope[0];
        this.fwdRopeSin = fwdRope[1];
        if (rev == null) {
            this.revRopeCos = null;
            this.revRopeSin = null;
        } else if (rev.headDim() / 2 == fwdHalf && rev.headDim() == fwd.headDim()) {
            this.revRopeCos = fwdRopeCos;
            this.revRopeSin = fwdRopeSin;
        } else {
            float[][] revRope = buildRopeTables(DagLmPlan.MAX_POSITION, rev.headDim());
            this.revRopeCos = revRope[0];
            this.revRopeSin = revRope[1];
        }
    }

    /**
     * Loads a {@link CharLmRunner} from {@code sf} according to {@code config.lm()} using auto
     * thread selection (up to 4 threads). Returns {@code null} when {@code config.lm()} is absent.
     */
    public static CharLmRunner load(SafeTensorsFile sf, MitsumeConfig config, MitsumeVocab vocab) {
        return load(sf, config, vocab, 0);
    }

    /**
     * Loads a {@link CharLmRunner} from {@code sf} according to {@code config.lm()} with an
     * explicit thread count ({@code <= 0} selects auto up to 4 threads).
     */
    public static CharLmRunner load(SafeTensorsFile sf, MitsumeConfig config, MitsumeVocab vocab, int threads) {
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
                    TensorOpsProvider.get(), threads);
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
                    TensorOpsProvider.get(), threads);
        }
        return null;
    }

    public CharLmWeights fwdWeights() {
        return fwd;
    }

    public CharLmWeights revWeights() {
        return rev;
    }

    /** Estimated resident weight memory in bytes (avoiding double-counting shared bidir weights). */
    public long estimatedWeightMemoryBytes() {
        long bytes = fwd.estimatedWeightMemoryBytes();
        if (rev != null && rev != fwd) {
            bytes += rev.estimatedWeightMemoryBytes();
        }
        return bytes;
    }

    public MitsumeConfig config() {
        return config;
    }

    public DagLmPlan.VocabAdapter vocabAdapter() {
        return vocab;
    }

    public int threads() {
        return threads;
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

        return forwardAndGather(fwd, fwdRopeCos, fwdRopeSin, toks, pos, plan.mask(), plan.maskCols(), qRows, qToks);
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
        return forwardAndGather(rev, revRopeCos, revRopeSin, plan.toks(), plan.pos(), plan.mask(), seqLen, qRows, qToks);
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

        float[] lp = forwardAndGather(
                fwd, fwdRopeCos, fwdRopeSin, toks, pos, mask, total, toIntArray(qRows), toIntArray(qToks));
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

        float[] lp = forwardAndGather(
                rev, revRopeCos, revRopeSin, toks, pos, mask, mLen, toIntArray(qRows), toIntArray(qToks));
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
            float[] ropeCos,
            float[] ropeSin,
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
        int halfHead = headDim / 2;
        int kvDim = kvHeads * headDim;
        int qkvOut = dModel + 2 * kvDim;
        int groupSize = heads / kvHeads;
        float attnScale = (float) (1.0 / Math.sqrt(headDim));

        // 1. Flat contiguous token embeddings [seqLen * dModel]
        float[] x = new float[seqLen * dModel];
        Q8Matrix embProjIn = w.embProjIn();
        float[] embBuf = embProjIn != null ? new float[seqLen * embDim] : x;
        float[] tailScratch = w.isTwoBandEmbedding() ? new float[w.tailDim()] : null;
        int fallbackTok = Math.min(Math.max(0, vocab.unkId()), embRows - 1);
        for (int t = 0; t < seqLen; t++) {
            int tok = toks[t];
            if (tok < 0 || tok >= embRows) {
                tok = fallbackTok;
            }
            w.lookupEmbeddingRow(tok, embBuf, t * embDim, tailScratch, ops);
        }
        if (embProjIn != null) {
            ops.gemmQ8Parallel(embBuf, seqLen, embDim, embProjIn, x, threads);
        }

        // Flat contiguous activation buffers across all tokens
        CharLmWeights.LayerWeights[] blocks = w.blocks();
        int maxFfn = 0;
        for (CharLmWeights.LayerWeights blk : blocks) {
            if (blk.ffnDim() > maxFfn) {
                maxFfn = blk.ffnDim();
            }
        }
        boolean useRmsNorm = w.useRmsNorm();
        boolean isSwiGlu = w.isSwiGlu();
        float normEps = w.normEps();

        float[] normed = new float[seqLen * dModel];
        float[] qkv = new float[seqLen * qkvOut];
        float[] attnOut = new float[seqLen * dModel];
        float[] projOut = new float[seqLen * dModel];
        float[] ffn1 = new float[seqLen * maxFfn];
        float[] ffnGate = isSwiGlu ? new float[seqLen * maxFfn] : null;
        float[] scores = new float[seqLen];

        // 2. Transformer layers (batched Q8 GEMMs + precomputed NeoX RoPE)
        for (CharLmWeights.LayerWeights blk : blocks) {
            // Pre-attention norm across all tokens
            applyNormBatch(x, seqLen, dModel, blk.ln1Weight(), blk.ln1Bias(), normEps, useRmsNorm, normed);

            // Batched QKV projection: [seqLen, dModel] x [qkvOut, dModel]^T -> [seqLen, qkvOut]
            ops.gemmQ8Parallel(normed, seqLen, dModel, blk.qkvWeight(), qkv, threads);

            // Apply precomputed NeoX RoPE in place directly on Q and K slices of qkv
            for (int t = 0; t < seqLen; t++) {
                int p = pos[t];
                if (p < 0) {
                    p = 0;
                } else if (p > DagLmPlan.MAX_POSITION) {
                    p = DagLmPlan.MAX_POSITION;
                }
                int ropeOff = p * halfHead;
                int rowOff = t * qkvOut;
                applyRopeNeox(qkv, rowOff, heads, headDim, ropeCos, ropeSin, ropeOff);
                applyRopeNeox(qkv, rowOff + dModel, kvHeads, headDim, ropeCos, ropeSin, ropeOff);
            }

            // Multi-head / GQA attention with soft-bias mask directly over flat qkv
            Arrays.fill(attnOut, 0.0f);
            for (int t = 0; t < seqLen; t++) {
                int maskOff = t * maskCols;
                int tQkvOff = t * qkvOut;
                int tOutOff = t * dModel;
                for (int h = 0; h < heads; h++) {
                    int kvh = h / groupSize;
                    int qOff = tQkvOff + h * headDim;
                    int kvRel = dModel + kvh * headDim;
                    int vRel = dModel + kvDim + kvh * headDim;
                    int outHeadOff = tOutOff + h * headDim;
                    boolean anyFinite = false;
                    for (int c = 0; c < seqLen; c++) {
                        float bias = mask[maskOff + c];
                        if (bias == Float.NEGATIVE_INFINITY) {
                            scores[c] = Float.NEGATIVE_INFINITY;
                        } else {
                            scores[c] = ops.dot(qkv, qOff, qkv, c * qkvOut + kvRel, headDim) * attnScale + bias;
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
                        int vOff = c * qkvOut + vRel;
                        for (int d = 0; d < headDim; d++) {
                            attnOut[outHeadOff + d] += prob * qkv[vOff + d];
                        }
                    }
                }
            }

            // Batched attention output projection + residual add
            ops.gemmQ8Parallel(attnOut, seqLen, dModel, blk.projWeight(), projOut, threads);
            ops.addInPlace(x, projOut, seqLen * dModel);

            // Pre-FFN norm + batched FFN (SwiGLU or GELU-erf) + residual add
            int ffnDim = blk.ffnDim();
            int ffnTotal = seqLen * ffnDim;
            applyNormBatch(x, seqLen, dModel, blk.ln2Weight(), blk.ln2Bias(), normEps, useRmsNorm, normed);
            ops.gemmQ8Parallel(normed, seqLen, dModel, blk.fc1Weight(), ffn1, threads);
            if (isSwiGlu) {
                ops.gemmQ8Parallel(normed, seqLen, dModel, blk.fcGateWeight(), ffnGate, threads);
                ops.siluMulInPlace(ffnGate, ffn1, ffnTotal);
                ops.gemmQ8Parallel(ffnGate, seqLen, ffnDim, blk.fc2Weight(), projOut, threads);
            } else {
                ops.geluErfInPlace(ffn1, ffnTotal);
                ops.gemmQ8Parallel(ffn1, seqLen, ffnDim, blk.fc2Weight(), projOut, threads);
            }
            ops.addInPlace(x, projOut, seqLen * dModel);
        }

        // 3. Deduplicate queried rows and run ONE batched vocab-head GEMM over unique rows.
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

        float[] uniqueNormed = new float[uniqueCount * dModel];
        float[] normW = w.normWeight();
        float[] normB = w.normBias();
        for (int u = 0; u < uniqueCount; u++) {
            applyNormRow(x, uniqueRows[u] * dModel, dModel, normW, normB, normEps, useRmsNorm,
                    uniqueNormed, u * dModel);
        }

        Q8Matrix embProjOut = w.embProjOut();
        float[] headInput;
        if (embProjOut != null) {
            headInput = new float[uniqueCount * embDim];
            ops.gemmQ8Parallel(uniqueNormed, uniqueCount, dModel, embProjOut, headInput, threads);
        } else {
            headInput = uniqueNormed;
        }

        int outV = w.outputVocabSize();
        float[] outLogprobs = new float[nQueries];
        if (w.isTwoBandEmbedding()) {
            // Native 2-band adaptive LM head: avoids full [vocab, dModel] expansion and cuts head MACs ~48%.
            int cutoff = w.embCutoff();
            int tailDim = w.tailDim();
            int headOutV = Math.min(outV, cutoff);
            int tailOutV = Math.max(0, outV - cutoff);
            float[] headLogits = new float[uniqueCount * cutoff];
            ops.gemmQ8Parallel(headInput, uniqueCount, dModel, w.embHead(), headLogits, threads);

            int tailRows = w.embTail().rows();
            float[] tailLogits = null;
            if (tailOutV > 0) {
                float[] tailQueries = new float[uniqueCount * tailDim];
                ops.gemmQ8Parallel(headInput, uniqueCount, dModel, w.embTailProjT(), tailQueries, threads);
                tailLogits = new float[uniqueCount * tailRows];
                ops.gemmQ8Parallel(tailQueries, uniqueCount, tailDim, w.embTail(), tailLogits, threads);
            }

            double[] rowLse = new double[uniqueCount];
            for (int u = 0; u < uniqueCount; u++) {
                rowLse[u] = logSumExpTwoBand(
                        headLogits, u * cutoff, headOutV,
                        tailLogits, u * tailRows, tailOutV);
            }
            for (int i = 0; i < nQueries; i++) {
                int u = localRows[i];
                int tok = qToks[i];
                double lse = rowLse[u];
                if (tok >= 0 && tok < headOutV) {
                    outLogprobs[i] = (float) (headLogits[u * cutoff + tok] - lse);
                } else if (tok >= headOutV && tok < outV && tailLogits != null) {
                    outLogprobs[i] = (float) (tailLogits[u * tailRows + (tok - cutoff)] - lse);
                } else {
                    outLogprobs[i] = (float) (-lse);
                }
            }
        } else {
            float[] logitsFlat = new float[uniqueCount * embRows];
            ops.gemmQ8Parallel(headInput, uniqueCount, embDim, w.embWeight(), logitsFlat, threads);
            double[] rowLse = new double[uniqueCount];
            for (int u = 0; u < uniqueCount; u++) {
                rowLse[u] = logSumExp(logitsFlat, u * embRows, outV);
            }
            for (int i = 0; i < nQueries; i++) {
                int u = localRows[i];
                int tok = qToks[i];
                double lse = rowLse[u];
                if (tok >= 0 && tok < outV) {
                    outLogprobs[i] = (float) (logitsFlat[u * embRows + tok] - lse);
                } else {
                    outLogprobs[i] = (float) (-lse);
                }
            }
        }
        return outLogprobs;
    }

    private static void applyNormBatch(
            float[] x,
            int seqLen,
            int dim,
            float[] weight,
            float[] bias,
            float eps,
            boolean useRmsNorm,
            float[] out) {
        for (int t = 0; t < seqLen; t++) {
            int off = t * dim;
            applyNormRow(x, off, dim, weight, bias, eps, useRmsNorm, out, off);
        }
    }

    private static void applyNormRow(
            float[] x,
            int xOff,
            int dim,
            float[] weight,
            float[] bias,
            float eps,
            boolean useRmsNorm,
            float[] out,
            int outOff) {
        if (dim == 0) {
            return;
        }
        if (useRmsNorm) {
            float sumSq = 0.0f;
            for (int i = 0; i < dim; i++) {
                float v = x[xOff + i];
                sumSq += v * v;
            }
            float invRms = (float) (1.0 / Math.sqrt(sumSq / dim + eps));
            if (weight != null) {
                for (int i = 0; i < dim; i++) {
                    out[outOff + i] = x[xOff + i] * invRms * weight[i];
                }
            } else {
                for (int i = 0; i < dim; i++) {
                    out[outOff + i] = x[xOff + i] * invRms;
                }
            }
        } else {
            float sum = 0.0f;
            for (int i = 0; i < dim; i++) {
                sum += x[xOff + i];
            }
            float mean = sum / dim;
            float varSum = 0.0f;
            for (int i = 0; i < dim; i++) {
                float diff = x[xOff + i] - mean;
                varSum += diff * diff;
            }
            float invStd = (float) (1.0 / Math.sqrt(varSum / dim + eps));
            for (int i = 0; i < dim; i++) {
                float norm = (x[xOff + i] - mean) * invStd;
                if (weight != null) {
                    norm *= weight[i];
                }
                if (bias != null) {
                    norm += bias[i];
                }
                out[outOff + i] = norm;
            }
        }
    }

    /** Builds precomputed NeoX RoPE {@code cos}/{@code sin} tables for positions {@code 0..maxPosition}. */
    private static float[][] buildRopeTables(int maxPosition, int headDim) {
        int half = headDim / 2;
        int rows = maxPosition + 1;
        float[] cos = new float[rows * half];
        float[] sin = new float[rows * half];
        double[] invFreqs = new double[half];
        for (int d = 0; d < half; d++) {
            invFreqs[d] = Math.pow(ROPE_BASE, (-2.0 * d) / headDim);
        }
        for (int p = 0; p < rows; p++) {
            int off = p * half;
            for (int d = 0; d < half; d++) {
                double angle = p * invFreqs[d];
                cos[off + d] = (float) Math.cos(angle);
                sin[off + d] = (float) Math.sin(angle);
            }
        }
        return new float[][]{cos, sin};
    }

    /** Applies NeoX-style rotary position embedding ({@code GGML_ROPE_TYPE_NEOX}) using precomputed tables. */
    private static void applyRopeNeox(
            float[] vec, int baseOff, int heads, int headDim, float[] ropeCos, float[] ropeSin, int ropeOff) {
        int half = headDim / 2;
        for (int h = 0; h < heads; h++) {
            int off = baseOff + h * headDim;
            for (int d = 0; d < half; d++) {
                float cos = ropeCos[ropeOff + d];
                float sin = ropeSin[ropeOff + d];
                float x0 = vec[off + d];
                float x1 = vec[off + d + half];
                vec[off + d] = x0 * cos - x1 * sin;
                vec[off + d + half] = x0 * sin + x1 * cos;
            }
        }
    }

    private static double logSumExp(float[] values, int off, int len) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < len; i++) {
            float v = values[off + i];
            if (v > max) {
                max = v;
            }
        }
        if (!Float.isFinite(max)) {
            return max;
        }
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += Math.exp((double) values[off + i] - (double) max);
        }
        return max + Math.log(sum);
    }

    private static double logSumExpTwoBand(
            float[] head, int headOff, int headLen,
            float[] tail, int tailOff, int tailLen) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < headLen; i++) {
            float v = head[headOff + i];
            if (v > max) {
                max = v;
            }
        }
        if (tail != null) {
            for (int i = 0; i < tailLen; i++) {
                float v = tail[tailOff + i];
                if (v > max) {
                    max = v;
                }
            }
        }
        if (!Float.isFinite(max)) {
            return max;
        }
        double sum = 0.0;
        for (int i = 0; i < headLen; i++) {
            sum += Math.exp((double) head[headOff + i] - (double) max);
        }
        if (tail != null) {
            for (int i = 0; i < tailLen; i++) {
                sum += Math.exp((double) tail[tailOff + i] - (double) max);
            }
        }
        return max + Math.log(sum);
    }

    private static int resolveThreads(int requested) {
        if (requested > 0) {
            return requested;
        }
        return Math.min(DEFAULT_MAX_THREADS, Math.max(1, Runtime.getRuntime().availableProcessors()));
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] out = new int[list.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = list.get(i);
        }
        return out;
    }
}
