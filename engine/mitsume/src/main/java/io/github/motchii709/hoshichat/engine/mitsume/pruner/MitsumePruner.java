package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.crf.SemiMarkovCrf;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
import io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOps;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOpsProvider;
import io.github.motchii709.hoshichat.engine.safetensors.TensorView;

import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;

/**
 * Pure Java 17 implementation of the Self-Conditioned Semi-Markov CRF Pruner matching upstream
 * {@code mitsume-ggml/cpp/ggml_pruner.cpp} and {@code mitsume-core/src/pruner_plan.rs}.
 *
 * <p>Optimized for low heap footprint and high CPU throughput via:
 * <ul>
 *   <li>Streaming per-row symmetric INT8 quantization ({@link Q8Matrix}) for {@code char_emb}
 *       (dense or 2-band {@code nano} head/tail), encoder layers, {@code EdgeStack} layers,
 *       and large 2D linear projections ({@code rows * cols >= 4096}).</li>
 *   <li>Flat contiguous {@code float[]} activation buffers with batched
 *       {@link TensorOps#gemmQ8Parallel} calls instead of per-token {@code matvec} loops.</li>
 * </ul>
 */
public final class MitsumePruner {
    private static final float LAYER_NORM_EPS = 1e-5f;
    private static final float INV_SQRT_2 = 0.7071067811865475f;
    private static final int Q8_THRESHOLD = 4096;
    private static final int DEFAULT_MAX_THREADS = 4;

    // EdgeStack relation codes matching pruner_plan.rs
    public static final byte REL_SELF = 0;
    public static final byte REL_PREV_ADJ = 1;
    public static final byte REL_NEXT_ADJ = 2;
    public static final byte REL_BEFORE = 3;
    public static final byte REL_AFTER = 4;
    public static final byte REL_OVERLAP = 5;

    private static final String[] FEAT_NAMES = {
            "kind_emb.weight",
            "rank_emb.weight",
            "mcost_emb.weight",
            "scost_emb.weight",
            "len_emb.weight"
    };

    private final MitsumeConfig.PrunerConfig cfg;
    private final TensorOps ops;
    private final int defaultThreads;
    private final int dModel;
    private final int rank;
    private final int encHeads;
    private final int encLayersCount;
    private final int interLayer;
    private final boolean selfCond;
    private final float[] bos;
    private final float[] eos;
    private final float[] interBos;
    private final float[] interEos;

    private final CharEmbTable charEmb;
    private final float[] segEmb;
    private final float[] posEmb;
    private final float[] surfLenEmb;
    private final float[][] featTables;
    private final int[] featRows;
    private final float[][] styleTables;
    private final float[][] historyTables;
    private final int[] historyRows;

    private final boolean hasWordEmb;
    private final boolean wordInt8;
    private final int wordDim;
    private final int wordBuckets;
    private final byte[] wordEmbI8;
    private final float[] wordEmbScale;
    private final float[] wordEmbF32;
    private final LinearW wordProj;

    private final LinearW surfProj;
    private final SpanProjW spanProj;
    private final LayerNormW encNorm;
    private final LayerNormW edgeNorm;
    private final ScoreHeadW finalScores;

    // Self-conditioning
    private final LayerNormW interNorm;
    private final LayerNormW interEdgeNorm;
    private final SpanProjW interSpanProj;
    private final LinearW condProj;
    private final ScoreHeadW interScores;

    private final EncoderLayerW[] encLayers;

    // EdgeStack
    private final boolean hasEdgeStack;
    private final int stackHeads;
    private final double stackPerChar;
    private final int stackMinKeep;
    private final LayerNormW stackMemNorm;
    private final StackLayerW[] stackLayers;

    private final long estimatedWeightMemoryBytes;

    private MitsumePruner(
            MitsumeConfig.PrunerConfig cfg,
            TensorOps ops,
            int defaultThreads,
            CharEmbTable charEmb,
            float[] segEmb,
            float[] posEmb,
            float[] surfLenEmb,
            float[][] featTables,
            int[] featRows,
            float[][] styleTables,
            float[][] historyTables,
            int[] historyRows,
            boolean hasWordEmb,
            boolean wordInt8,
            int wordDim,
            int wordBuckets,
            byte[] wordEmbI8,
            float[] wordEmbScale,
            float[] wordEmbF32,
            LinearW wordProj,
            LinearW surfProj,
            SpanProjW spanProj,
            LayerNormW encNorm,
            LayerNormW edgeNorm,
            ScoreHeadW finalScores,
            LayerNormW interNorm,
            LayerNormW interEdgeNorm,
            SpanProjW interSpanProj,
            LinearW condProj,
            ScoreHeadW interScores,
            EncoderLayerW[] encLayers,
            boolean hasEdgeStack,
            int stackHeads,
            double stackPerChar,
            int stackMinKeep,
            LayerNormW stackMemNorm,
            StackLayerW[] stackLayers) {
        this.cfg = cfg;
        this.ops = ops;
        this.defaultThreads = resolveThreads(defaultThreads);
        this.dModel = cfg.dModel();
        this.rank = cfg.rank();
        this.encHeads = cfg.heads();
        this.encLayersCount = cfg.layers();
        this.selfCond = cfg.selfCond() && cfg.interLayer() != null && cfg.interLayer() > 0;
        this.interLayer = this.selfCond ? Math.min(cfg.interLayer(), encLayersCount) : 0;
        this.bos = cfg.bos() != null ? cfg.bos().clone() : new float[rank];
        this.eos = cfg.eos() != null ? cfg.eos().clone() : new float[rank];
        this.interBos = cfg.interBos() != null ? cfg.interBos().clone() : this.bos;
        this.interEos = cfg.interEos() != null ? cfg.interEos().clone() : this.eos;
        this.charEmb = charEmb;
        this.segEmb = segEmb;
        this.posEmb = posEmb;
        this.surfLenEmb = surfLenEmb;
        this.featTables = featTables;
        this.featRows = featRows;
        this.styleTables = styleTables;
        this.historyTables = historyTables;
        this.historyRows = historyRows;
        this.hasWordEmb = hasWordEmb;
        this.wordInt8 = wordInt8;
        this.wordDim = wordDim;
        this.wordBuckets = wordBuckets;
        this.wordEmbI8 = wordEmbI8;
        this.wordEmbScale = wordEmbScale;
        this.wordEmbF32 = wordEmbF32;
        this.wordProj = wordProj;
        this.surfProj = surfProj;
        this.spanProj = spanProj;
        this.encNorm = encNorm;
        this.edgeNorm = edgeNorm;
        this.finalScores = finalScores;
        this.interNorm = interNorm;
        this.interEdgeNorm = interEdgeNorm;
        this.interSpanProj = interSpanProj;
        this.condProj = condProj;
        this.interScores = interScores;
        this.encLayers = encLayers;
        this.hasEdgeStack = hasEdgeStack;
        this.stackHeads = stackHeads;
        this.stackPerChar = stackPerChar;
        this.stackMinKeep = stackMinKeep;
        this.stackMemNorm = stackMemNorm;
        this.stackLayers = stackLayers;
        this.estimatedWeightMemoryBytes = computeWeightMemoryBytes();
    }

    /** Loads all Pruner weights from {@code st} using {@code config} and {@link TensorOpsProvider#get()}. */
    public static MitsumePruner load(SafeTensorsFile st, MitsumeConfig config) throws IOException {
        return load(st, config, TensorOpsProvider.get(), 0);
    }

    /** Loads all Pruner weights from {@code st} using {@code config} and an explicit {@link TensorOps}. */
    public static MitsumePruner load(SafeTensorsFile st, MitsumeConfig config, TensorOps ops) throws IOException {
        return load(st, config, ops, 0);
    }

    /**
     * Loads all Pruner weights from {@code st}, streaming large 2D tensors directly into
     * {@link Q8Matrix} instances, with default thread count {@code threads} ({@code 0} = auto, max 4).
     */
    public static MitsumePruner load(
            SafeTensorsFile st, MitsumeConfig config, TensorOps ops, int threads) throws IOException {
        Objects.requireNonNull(st, "st");
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(ops, "ops");
        MitsumeConfig.PrunerConfig cfg = config.pruner();
        if (cfg == null) {
            throw new IOException("MitsumeConfig missing pruner section");
        }
        int d = cfg.dModel();
        String p = "pruner.";

        // 1. Char embedding (streamed directly to Q8Matrix; supports dense or 2-band adaptive nano)
        CharEmbTable charEmb;
        if (st.hasTensor(p + "char_emb.weight")) {
            TensorView tv = st.tensor(p + "char_emb.weight");
            int vocabSize = (int) tv.info().shape()[0];
            Q8Matrix denseQ8 = Q8Matrix.quantizeFromTensor(tv, vocabSize, d);
            charEmb = new CharEmbTable(denseQ8, null, null, vocabSize, vocabSize, d, 0);
        } else {
            TensorView headTv = requireTensor(st, p + "char_emb_head.weight");
            TensorView tailTv = requireTensor(st, p + "char_emb_tail.weight");
            TensorView projTv = requireTensor(st, p + "char_emb_tail_proj.weight");
            int nHead = (int) headTv.info().shape()[0];
            int nTail = (int) tailTv.info().shape()[0];
            int rTail = (int) tailTv.info().shape()[1];
            Q8Matrix headQ8 = Q8Matrix.quantizeFromTensor(headTv, nHead, d);
            Q8Matrix tailQ8 = Q8Matrix.quantizeFromTensor(tailTv, nTail, rTail);
            float[] tailProj = projTv.copyToFloatArray(); // [D, rTail], tiny
            charEmb = new CharEmbTable(headQ8, tailQ8, tailProj, nHead + nTail, nHead, d, rTail);
        }

        float[] segEmb = requireFloatArray(st, p + "seg_emb.weight");
        float[] posEmb = requireFloatArray(st, p + "pos_emb.weight");
        float[] surfLenEmb = requireFloatArray(st, p + "surf_len_emb.weight");

        float[][] featTables = new float[5][];
        int[] featRows = new int[5];
        for (int i = 0; i < 5; i++) {
            TensorView tv = requireTensor(st, p + FEAT_NAMES[i]);
            featRows[i] = (int) tv.info().shape()[0];
            featTables[i] = tv.copyToFloatArray();
        }

        // Optional writer style tables (pre-scaled by style.scale)
        int styleAxes = (cfg.style() != null && cfg.style().axes() != null) ? cfg.style().axes() : 0;
        float styleScale = cfg.style() != null ? cfg.style().scale() : 1.0f;
        float[][] styleTables = new float[0][];
        if (styleAxes > 0 && st.hasTensor(p + "style_emb_0.weight")) {
            styleTables = new float[styleAxes][];
            for (int a = 0; a < styleAxes; a++) {
                float[] table = requireFloatArray(st, p + "style_emb_" + a + ".weight");
                scaleInPlace(table, styleScale);
                styleTables[a] = table;
            }
        }

        // Optional input history tables (pre-scaled by history.scale)
        float[][] historyTables = new float[0][];
        int[] historyRows = new int[0];
        if (cfg.history() != null && st.hasTensor(p + "hist_emb_0.weight")) {
            float histScale = cfg.history().scale();
            historyTables = new float[7][];
            historyRows = new int[7];
            for (int h = 0; h < 7; h++) {
                TensorView tv = requireTensor(st, p + "hist_emb_" + h + ".weight");
                historyRows[h] = (int) tv.info().shape()[0];
                float[] table = tv.copyToFloatArray();
                scaleInPlace(table, histScale);
                historyTables[h] = table;
            }
        }

        // Optional hashed word embedding (keep already-INT8 word_emb.int8 untouched)
        int wordBucketsCfg = cfg.surfaceBuckets() != null ? cfg.surfaceBuckets() : 0;
        boolean hasWordEmb = false;
        boolean wordInt8 = false;
        int wordDim = 0;
        int wordBuckets = 0;
        byte[] wordEmbI8 = null;
        float[] wordEmbScale = null;
        float[] wordEmbF32 = null;
        LinearW wordProj = null;
        if (wordBucketsCfg > 0) {
            if (st.hasTensor(p + "word_emb.int8") && st.hasTensor(p + "word_emb.scale")) {
                TensorView i8Tv = st.tensor(p + "word_emb.int8");
                TensorView scTv = st.tensor(p + "word_emb.scale");
                wordBuckets = (int) i8Tv.info().shape()[0];
                wordDim = (int) i8Tv.info().shape()[1];
                wordEmbI8 = i8Tv.copyToByteArray();
                wordEmbScale = scTv.copyToFloatArray();
                wordProj = loadLinear(st, p + "word_proj", false);
                hasWordEmb = true;
                wordInt8 = true;
            } else if (st.hasTensor(p + "word_emb.weight")) {
                TensorView wTv = st.tensor(p + "word_emb.weight");
                wordBuckets = (int) wTv.info().shape()[0];
                wordDim = (int) wTv.info().shape()[1];
                wordEmbF32 = wTv.copyToFloatArray();
                wordProj = loadLinear(st, p + "word_proj", false);
                hasWordEmb = true;
                wordInt8 = false;
            }
        }

        LinearW surfProj = loadLinear(st, p + "surf_proj", false);
        SpanProjW spanProj = loadSpanProj(st, p + "span_proj", d);
        LayerNormW encNorm = loadLayerNorm(st, p + "enc_norm");
        LayerNormW edgeNorm = loadLayerNorm(st, p + "edge_norm");
        ScoreHeadW finalScores = loadScoreHead(st, p);

        boolean selfCond = cfg.selfCond() && cfg.interLayer() != null && cfg.interLayer() > 0;
        LayerNormW interNorm = null;
        LayerNormW interEdgeNorm = null;
        SpanProjW interSpanProj = null;
        LinearW condProj = null;
        ScoreHeadW interScores = null;
        if (selfCond) {
            interNorm = loadLayerNorm(st, p + "inter_norm");
            interEdgeNorm = loadLayerNorm(st, p + "inter_edge_norm");
            interSpanProj = loadSpanProj(st, p + "inter_span_proj", d);
            condProj = loadLinear(st, p + "cond_proj", false);
            interScores = loadScoreHead(st, p + "inter_");
        }

        EncoderLayerW[] encLayers = new EncoderLayerW[cfg.layers()];
        for (int i = 0; i < cfg.layers(); i++) {
            String lp = p + "encoder.layers." + i + ".";
            encLayers[i] = new EncoderLayerW(
                    loadLayerNorm(st, lp + "norm1"),
                    loadSelfAttn(st, lp + "self_attn", true),
                    loadLayerNorm(st, lp + "norm2"),
                    loadLinear(st, lp + "linear1", true),
                    loadLinear(st, lp + "linear2", true)
            );
        }

        MitsumeConfig.PrunerHeadConfig headCfg = cfg.head();
        boolean hasEdgeStack = headCfg != null && "edge_stack".equals(headCfg.type()) && headCfg.layers() > 0;
        int stackHeads = 0;
        double stackPerChar = 3.0;
        int stackMinKeep = 8;
        LayerNormW stackMemNorm = null;
        StackLayerW[] stackLayers = new StackLayerW[0];
        if (hasEdgeStack) {
            stackHeads = headCfg.heads();
            stackPerChar = headCfg.perChar();
            stackMinKeep = headCfg.minKeep() != null ? headCfg.minKeep() : 8;
            stackMemNorm = loadLayerNorm(st, p + "stack.memory_norm");
            stackLayers = new StackLayerW[headCfg.layers()];
            for (int i = 0; i < headCfg.layers(); i++) {
                String sp = p + "stack.layers." + i + ".";
                stackLayers[i] = new StackLayerW(
                        loadLayerNorm(st, sp + "norm1"),
                        loadSelfAttn(st, sp + "self_attn", true),
                        loadLayerNorm(st, sp + "norm2"),
                        loadCrossAttn(st, sp + "cross_attn", d, true),
                        loadLayerNorm(st, sp + "norm3"),
                        loadLinear(st, sp + "linear1", true),
                        loadLinear(st, sp + "linear2", true),
                        requireFloatArray(st, sp + "rel_emb"),
                        requireFloatArray(st, sp + "marg_scale")
                );
            }
        }

        return new MitsumePruner(
                cfg, ops, threads, charEmb, segEmb, posEmb, surfLenEmb,
                featTables, featRows, styleTables, historyTables, historyRows,
                hasWordEmb, wordInt8, wordDim, wordBuckets, wordEmbI8, wordEmbScale, wordEmbF32, wordProj,
                surfProj, spanProj, encNorm, edgeNorm, finalScores,
                interNorm, interEdgeNorm, interSpanProj, condProj, interScores,
                encLayers, hasEdgeStack, stackHeads, stackPerChar, stackMinKeep, stackMemNorm, stackLayers
        );
    }

    /** Returns the estimated retained weight memory footprint in bytes (Q8 matrices + FP32/INT8 tables). */
    public long estimatedWeightMemoryBytes() {
        return estimatedWeightMemoryBytes;
    }

    /** Returns the default worker thread count used for batched {@link TensorOps#gemmQ8Parallel} calls. */
    public int defaultThreads() {
        return defaultThreads;
    }

    /** Executes the full 2-pass Self-Conditioned Pruner + EdgeStack over a lattice. */
    public PrunerScores score(
            MitsumeVocab vocab, String leftContext, String reading, LatticeEdge[] edges) {
        PrunerInputBuilder.PrunerInputs inputs = PrunerInputBuilder.build(vocab, cfg, leftContext, reading, edges);
        return score(inputs, defaultThreads);
    }

    /** Executes the full 2-pass Self-Conditioned Pruner + EdgeStack from prepared inputs. */
    public PrunerScores score(PrunerInputBuilder.PrunerInputs inputs) {
        return score(inputs, defaultThreads);
    }

    /** Executes the full 2-pass Self-Conditioned Pruner + EdgeStack using the specified thread budget. */
    public PrunerScores score(PrunerInputBuilder.PrunerInputs inputs, int requestedThreads) {
        Objects.requireNonNull(inputs, "inputs");
        int eCount = inputs.edgeStarts().length;
        int n = inputs.readingLength();
        if (eCount == 0 || n == 0) {
            return new PrunerScores(new float[0], new float[0], new float[0], rank, bos.clone(), eos.clone());
        }
        int threads = resolveThreads(requestedThreads);
        int tLen = inputs.tokens().length;
        int uCount = inputs.uniqueCount();
        int d = dModel;
        int charVocab = charEmb.vocabSize;

        // 1. Flat contiguous token embeddings [T * D] = char_emb + seg_emb + pos_emb
        int maxPos = Math.max(1, posEmb.length / d);
        int maxSeg = Math.max(1, segEmb.length / d);
        float[] x = new float[tLen * d];
        for (int t = 0; t < tLen; t++) {
            int cid = clamp(inputs.tokens()[t], 0, charVocab - 1);
            int sid = clamp(inputs.segments()[t], 0, maxSeg - 1);
            int pid = clamp(t, 0, maxPos - 1);
            int xOff = t * d;
            int sOff = sid * d;
            int pOff = pid * d;
            for (int c = 0; c < d; c++) {
                x[xOff + c] = segEmb[sOff + c] + posEmb[pOff + c];
            }
            charEmb.addScaledRow(cid, 1.0f, x, xOff);
        }

        // 2. Batched unique surface embeddings [U * D] = surf_proj(bag + surf_len_emb) + word_proj(hash_sum)
        float[] surfBag = new float[uCount * d];
        int maxSurfLenIdx = Math.max(1, surfLenEmb.length / d) - 1;
        for (int u = 0; u < uCount; u++) {
            int bagOff = u * d;
            int cnt = inputs.surfLengths()[u];
            int rowBase = u * PrunerInputBuilder.MAX_SURFACE_CHARS;
            if (cnt > 0) {
                float share = 1.0f / (float) cnt;
                for (int j = 0; j < cnt; j++) {
                    int cid = clamp(inputs.uniqueSurfaces()[rowBase + j], 0, charVocab - 1);
                    charEmb.addScaledRow(cid, share, surfBag, bagOff);
                }
            }
            int lenIdx = clamp(cnt, 0, maxSurfLenIdx);
            int lenOff = lenIdx * d;
            for (int c = 0; c < d; c++) {
                surfBag[bagOff + c] += surfLenEmb[lenOff + c];
            }
        }
        float[] surfOut = new float[uCount * d];
        applyLinearBatch(surfBag, uCount, surfProj, surfOut, threads);

        if (hasWordEmb && inputs.wordBuckets().length >= uCount * 2) {
            float[] wordSum = new float[uCount * wordDim];
            for (int u = 0; u < uCount; u++) {
                int b0 = clamp(inputs.wordBuckets()[u * 2], 0, wordBuckets - 1);
                int b1 = clamp(inputs.wordBuckets()[u * 2 + 1], 0, wordBuckets - 1);
                int wOff = u * wordDim;
                int off0 = b0 * wordDim;
                int off1 = b1 * wordDim;
                if (wordInt8) {
                    float s0 = wordEmbScale[b0];
                    float s1 = wordEmbScale[b1];
                    for (int c = 0; c < wordDim; c++) {
                        wordSum[wOff + c] = wordEmbI8[off0 + c] * s0 + wordEmbI8[off1 + c] * s1;
                    }
                } else {
                    for (int c = 0; c < wordDim; c++) {
                        wordSum[wOff + c] = wordEmbF32[off0 + c] + wordEmbF32[off1 + c];
                    }
                }
            }
            float[] wordProjOut = new float[uCount * d];
            applyLinearBatch(wordSum, uCount, wordProj, wordProjOut, threads);
            ops.addInPlace(surfOut, wordProjOut, uCount * d);
        }

        // 3. Per-edge features [E * D] = surf[surfaceIdx] + categorical[5] + optional history/style
        float[] edgeFeat = new float[eCount * d];
        int featWidth = PrunerInputBuilder.EDGE_FEATURES;
        for (int e = 0; e < eCount; e++) {
            int dstOff = e * d;
            int uOff = inputs.edgeSurfaceIndex()[e] * d;
            System.arraycopy(surfOut, uOff, edgeFeat, dstOff, d);
            int fBase = e * featWidth + 2;
            for (int f = 0; f < 5; f++) {
                int idx = clamp(inputs.edgeFeatures()[fBase + f], 0, featRows[f] - 1);
                int tOff = idx * d;
                float[] table = featTables[f];
                for (int c = 0; c < d; c++) {
                    edgeFeat[dstOff + c] += table[tOff + c];
                }
            }
            if (historyTables.length == 7 && inputs.historyWidth() == 7 && inputs.history().length >= (e + 1) * 7) {
                for (int h = 0; h < 7; h++) {
                    int b = inputs.history()[e * 7 + h] & 0xFF;
                    if (b != 0) {
                        int idx = clamp(b, 0, historyRows[h] - 1);
                        int tOff = idx * d;
                        float[] table = historyTables[h];
                        for (int c = 0; c < d; c++) {
                            edgeFeat[dstOff + c] += table[tOff + c];
                        }
                    }
                }
            }
            if (styleTables.length > 0 && inputs.styleWidth() > 0) {
                int axes = Math.min(styleTables.length, inputs.styleWidth());
                if (inputs.style().length >= (e + 1) * inputs.styleWidth()) {
                    for (int a = 0; a < axes; a++) {
                        int b = inputs.style()[e * inputs.styleWidth() + a] & 0xFF;
                        if (b != 0) {
                            int idx = clamp(b, 0, 4);
                            int tOff = idx * d;
                            float[] table = styleTables[a];
                            for (int c = 0; c < d; c++) {
                                edgeFeat[dstOff + c] += table[tOff + c];
                            }
                        }
                    }
                }
            }
        }

        // Reusable row scratch buffers for layer norms
        float[] lnIn = new float[d];
        float[] lnOut = new float[d];

        // 4. Lower pass + intermediate CRF marginals + batched condProj feedback injection
        float[] interMarginals = null;
        if (selfCond) {
            for (int l = 0; l < interLayer; l++) {
                runEncoderLayer(x, tLen, encLayers[l], lnIn, lnOut, threads);
            }
            float[] interQ = computeSpanPlusFeat(
                    x, inputs.readPositions(), n,
                    inputs.edgeStarts(), inputs.edgeEnds(), edgeFeat, eCount,
                    interNorm, interSpanProj, interEdgeNorm, lnIn, lnOut, threads);
            PrunerScores interOut = runScoreHead(interQ, eCount, interScores, interBos, interEos, lnIn, lnOut, threads);
            interMarginals = SemiMarkovCrf.marginalsWithTemp(
                    interOut.phi(), interOut.leftFactor(), interOut.rightFactor(), rank,
                    interBos, interEos, inputs.edgeStarts(), inputs.edgeEnds(), n, 1.0f);

            // Linearity identity: sum_e cov[pos, e] * (W @ ef[e] + b) = W @ (sum_e cov[pos, e] * ef[e]) + covSum * b
            float[] aggAll = new float[n * d];
            float[] covSum = new float[n];
            for (int pos = 0; pos < n; pos++) {
                int aOff = pos * d;
                float csum = 0.0f;
                for (int e = 0; e < eCount; e++) {
                    if (inputs.edgeStarts()[e] <= pos && pos < inputs.edgeEnds()[e]) {
                        float m = interMarginals[e];
                        if (m > 0.0f) {
                            csum += m;
                            int efOff = e * d;
                            for (int c = 0; c < d; c++) {
                                aggAll[aOff + c] += m * edgeFeat[efOff + c];
                            }
                        }
                    }
                }
                covSum[pos] = csum;
            }
            float[] projAll = new float[n * d];
            applyLinearBatchNoBias(aggAll, n, condProj, projAll, threads);
            for (int pos = 0; pos < n; pos++) {
                float cs = covSum[pos];
                if (cs <= 0.0f) {
                    continue;
                }
                int tok = inputs.readPositions()[pos];
                if (tok < 0 || tok >= tLen) {
                    continue;
                }
                int xOff = tok * d;
                int pOff = pos * d;
                float[] cb = condProj.b;
                if (cb != null) {
                    for (int c = 0; c < d; c++) {
                        x[xOff + c] += projAll[pOff + c] + cs * cb[c];
                    }
                } else {
                    for (int c = 0; c < d; c++) {
                        x[xOff + c] += projAll[pOff + c];
                    }
                }
            }
        }

        // 5. Upper encoder layers -> enc_norm -> span_proj + edge_feat -> edge_norm -> q0 [E * D]
        for (int l = interLayer; l < encLayersCount; l++) {
            runEncoderLayer(x, tLen, encLayers[l], lnIn, lnOut, threads);
        }
        float[] mem = new float[tLen * d];
        layerNormRows(x, tLen, encNorm, mem, lnIn, lnOut);

        float[] q0 = computeSpanPlusFeatAlreadyNormed(
                mem, inputs.readPositions(), n,
                inputs.edgeStarts(), inputs.edgeEnds(), edgeFeat, eCount,
                spanProj, edgeNorm, lnIn, lnOut, threads);

        // 6. EdgeStack head over top-K edges ranked by intermediate CRF marginals
        if (hasEdgeStack && eCount > 0) {
            float[] selMarginals = (interMarginals != null) ? interMarginals : uniformMarginals(eCount);
            EdgeStackPlan plan = EdgeStackPlan.build(
                    inputs.edgeStarts(), inputs.edgeEnds(), selMarginals, n, stackPerChar, stackMinKeep);
            int k = plan.k;
            float[] cur = new float[k * d];
            for (int i = 0; i < k; i++) {
                System.arraycopy(q0, plan.indices[i] * d, cur, i * d, d);
            }
            float[] memN = new float[tLen * d];
            layerNormRows(mem, tLen, stackMemNorm, memN, lnIn, lnOut);

            float[] tmpNorm = new float[k * d];
            for (int l = 0; l < stackLayers.length; l++) {
                StackLayerW sl = stackLayers[l];
                float[] bias = plan.buildLayerBias(sl.relEmb, sl.margScale, stackHeads);
                layerNormRows(cur, k, sl.norm1, tmpNorm, lnIn, lnOut);
                runSelfAttn(tmpNorm, k, sl.selfAttn, stackHeads, bias, cur, threads);
                layerNormRows(cur, k, sl.norm2, tmpNorm, lnIn, lnOut);
                runCrossAttn(tmpNorm, k, memN, tLen, sl.crossAttn, stackHeads, cur, threads);
                layerNormRows(cur, k, sl.norm3, tmpNorm, lnIn, lnOut);
                runFfn(tmpNorm, k, sl.fc1, sl.fc2, cur, threads);
            }
            for (int i = 0; i < k; i++) {
                System.arraycopy(cur, i * d, q0, plan.indices[i] * d, d);
            }
        }

        // 7. Final unary + factor head
        return runScoreHead(q0, eCount, finalScores, bos, eos, lnIn, lnOut, threads);
    }

    private float[] computeSpanPlusFeat(
            float[] x, int[] readPos, int n,
            int[] starts, int[] ends, float[] edgeFeat, int eCount,
            LayerNormW preNorm, SpanProjW sp, LayerNormW postEdgeNorm,
            float[] lnIn, float[] lnOut, int threads) {
        int d = dModel;
        float[] reading = new float[n * d];
        for (int r = 0; r < n; r++) {
            int pos = readPos[r];
            System.arraycopy(x, pos * d, lnIn, 0, d);
            ops.layerNorm(lnIn, preNorm.w, preNorm.b, LAYER_NORM_EPS, lnOut);
            System.arraycopy(lnOut, 0, reading, r * d, d);
        }
        return finishSpanPlusFeat(reading, n, starts, ends, edgeFeat, eCount, sp, postEdgeNorm, lnIn, lnOut, threads);
    }

    private float[] computeSpanPlusFeatAlreadyNormed(
            float[] mem, int[] readPos, int n,
            int[] starts, int[] ends, float[] edgeFeat, int eCount,
            SpanProjW sp, LayerNormW postEdgeNorm,
            float[] lnIn, float[] lnOut, int threads) {
        int d = dModel;
        float[] reading = new float[n * d];
        for (int r = 0; r < n; r++) {
            int pos = readPos[r];
            System.arraycopy(mem, pos * d, reading, r * d, d);
        }
        return finishSpanPlusFeat(reading, n, starts, ends, edgeFeat, eCount, sp, postEdgeNorm, lnIn, lnOut, threads);
    }

    private float[] finishSpanPlusFeat(
            float[] reading, int n, int[] starts, int[] ends, float[] edgeFeat, int eCount,
            SpanProjW sp, LayerNormW postEdgeNorm,
            float[] lnIn, float[] lnOut, int threads) {
        int d = dModel;
        float[] pFirst = new float[n * d];
        float[] pLast = new float[n * d];
        float[] pMean = new float[n * d];
        applyLinearBatchNoBias(reading, n, sp.wFirst, pFirst, threads);
        applyLinearBatchNoBias(reading, n, sp.wLast, pLast, threads);
        applyLinearBatchNoBias(reading, n, sp.wMean, pMean, threads);

        // Prefix sums for O(1) span mean
        float[] psum = new float[(n + 1) * d];
        for (int r = 0; r < n; r++) {
            int prevOff = r * d;
            int curOff = (r + 1) * d;
            int mOff = r * d;
            for (int c = 0; c < d; c++) {
                psum[curOff + c] = psum[prevOff + c] + pMean[mOff + c];
            }
        }

        int maxR = Math.max(0, n - 1);
        float[] q = new float[eCount * d];
        for (int e = 0; e < eCount; e++) {
            int s = clamp(starts[e], 0, maxR);
            int t = clamp(ends[e] - 1, 0, maxR);
            int lo = Math.max(0, starts[e]);
            int hi = Math.min(n, ends[e]);
            float invLen = (hi > lo) ? (1.0f / (float) (hi - lo)) : 0.0f;
            int fOff = s * d;
            int lOff = t * d;
            int loOff = lo * d;
            int hiOff = hi * d;
            int efOff = e * d;
            for (int c = 0; c < d; c++) {
                lnIn[c] = pFirst[fOff + c] + pLast[lOff + c] + sp.b[c]
                        + edgeFeat[efOff + c] + (psum[hiOff + c] - psum[loOff + c]) * invLen;
            }
            ops.layerNorm(lnIn, postEdgeNorm.w, postEdgeNorm.b, LAYER_NORM_EPS, lnOut);
            System.arraycopy(lnOut, 0, q, efOff, d);
        }
        return q;
    }

    private PrunerScores runScoreHead(
            float[] q, int eCount, ScoreHeadW head, float[] bosVec, float[] eosVec,
            float[] lnIn, float[] lnOut, int threads) {
        int d = dModel;
        int r = rank;
        float[] uNormed = new float[eCount * d];
        float[] fNormed = new float[eCount * d];
        for (int e = 0; e < eCount; e++) {
            int off = e * d;
            System.arraycopy(q, off, lnIn, 0, d);
            ops.layerNorm(lnIn, head.unaryNorm.w, head.unaryNorm.b, LAYER_NORM_EPS, lnOut);
            System.arraycopy(lnOut, 0, uNormed, off, d);

            ops.layerNorm(lnIn, head.outNorm.w, head.outNorm.b, LAYER_NORM_EPS, lnOut);
            System.arraycopy(lnOut, 0, fNormed, off, d);
        }

        int ffnDim = head.unaryFc1.outDim;
        float[] hid = new float[eCount * ffnDim];
        applyLinearBatch(uNormed, eCount, head.unaryFc1, hid, threads);
        geluErfInPlace(hid, eCount * ffnDim);
        float[] phi = new float[eCount];
        applyLinearBatch(hid, eCount, head.unaryFc2, phi, threads);

        float[] left = new float[eCount * r];
        float[] right = new float[eCount * r];
        applyLinearBatch(fNormed, eCount, head.left, left, threads);
        applyLinearBatch(fNormed, eCount, head.right, right, threads);
        return new PrunerScores(phi, left, right, r, bosVec.clone(), eosVec.clone());
    }

    private void runEncoderLayer(
            float[] x, int tLen, EncoderLayerW layer, float[] lnIn, float[] lnOut, int threads) {
        int d = dModel;
        float[] norm = new float[tLen * d];
        layerNormRows(x, tLen, layer.norm1, norm, lnIn, lnOut);
        runSelfAttn(norm, tLen, layer.attn, encHeads, null, x, threads);
        layerNormRows(x, tLen, layer.norm2, norm, lnIn, lnOut);
        runFfn(norm, tLen, layer.fc1, layer.fc2, x, threads);
    }

    private void runSelfAttn(
            float[] x, int tLen, SelfAttnW attn, int heads, float[] biasMask, float[] residualDst, int threads) {
        int d = dModel;
        int hd = d / heads;
        float scale = 1.0f / (float) Math.sqrt(hd);
        float[] qkv = new float[tLen * 3 * d];
        applyLinearBatch(x, tLen, attn.inProj, qkv, threads);

        float[] ctx = new float[tLen * d];
        float[] scores = new float[tLen];
        for (int h = 0; h < heads; h++) {
            int hOff = h * hd;
            int biasBase = h * tLen * tLen;
            for (int qi = 0; qi < tLen; qi++) {
                int qOff = qi * 3 * d + hOff;
                boolean anyFinite = false;
                for (int ki = 0; ki < tLen; ki++) {
                    int kOff = ki * 3 * d + d + hOff;
                    float s = ops.dot(qkv, qOff, qkv, kOff, hd) * scale;
                    if (biasMask != null) {
                        s += biasMask[biasBase + qi * tLen + ki];
                    }
                    scores[ki] = s;
                    if (Float.isFinite(s)) {
                        anyFinite = true;
                    }
                }
                if (!anyFinite) {
                    continue;
                }
                ops.softmaxInPlace(scores, 0, tLen);
                int ctxOff = qi * d + hOff;
                for (int ki = 0; ki < tLen; ki++) {
                    float w = scores[ki];
                    if (w == 0.0f) {
                        continue;
                    }
                    int vOff = ki * 3 * d + 2 * d + hOff;
                    for (int c = 0; c < hd; c++) {
                        ctx[ctxOff + c] += w * qkv[vOff + c];
                    }
                }
            }
        }

        float[] proj = new float[tLen * d];
        applyLinearBatch(ctx, tLen, attn.outProj, proj, threads);
        ops.addInPlace(residualDst, proj, tLen * d);
    }

    private void runCrossAttn(
            float[] qIn, int kLen, float[] mem, int tLen, CrossAttnW attn, int heads, float[] residualDst, int threads) {
        int d = dModel;
        int hd = d / heads;
        float scale = 1.0f / (float) Math.sqrt(hd);

        float[] qMat = new float[kLen * d];
        applyLinearBatch(qIn, kLen, attn.qProj, qMat, threads);
        float[] kvMat = new float[tLen * 2 * d];
        applyLinearBatch(mem, tLen, attn.kvProj, kvMat, threads);

        float[] ctx = new float[kLen * d];
        float[] scores = new float[tLen];
        for (int h = 0; h < heads; h++) {
            int hOff = h * hd;
            for (int qi = 0; qi < kLen; qi++) {
                int qOff = qi * d + hOff;
                for (int ki = 0; ki < tLen; ki++) {
                    int kOff = ki * 2 * d + hOff;
                    scores[ki] = ops.dot(qMat, qOff, kvMat, kOff, hd) * scale;
                }
                ops.softmaxInPlace(scores, 0, tLen);
                int ctxOff = qi * d + hOff;
                for (int ki = 0; ki < tLen; ki++) {
                    float w = scores[ki];
                    if (w == 0.0f) {
                        continue;
                    }
                    int vOff = ki * 2 * d + d + hOff;
                    for (int c = 0; c < hd; c++) {
                        ctx[ctxOff + c] += w * kvMat[vOff + c];
                    }
                }
            }
        }

        float[] proj = new float[kLen * d];
        applyLinearBatch(ctx, kLen, attn.outProj, proj, threads);
        ops.addInPlace(residualDst, proj, kLen * d);
    }

    private void runFfn(
            float[] x, int rows, LinearW fc1, LinearW fc2, float[] residualDst, int threads) {
        int d = dModel;
        int f = fc1.outDim;
        float[] hid = new float[rows * f];
        applyLinearBatch(x, rows, fc1, hid, threads);
        geluErfInPlace(hid, rows * f);
        float[] out = new float[rows * d];
        applyLinearBatch(hid, rows, fc2, out, threads);
        ops.addInPlace(residualDst, out, rows * d);
    }

    private void layerNormRows(float[] x, int rows, LayerNormW ln, float[] out, float[] lnIn, float[] lnOut) {
        int d = dModel;
        for (int r = 0; r < rows; r++) {
            int off = r * d;
            System.arraycopy(x, off, lnIn, 0, d);
            ops.layerNorm(lnIn, ln.w, ln.b, LAYER_NORM_EPS, lnOut);
            System.arraycopy(lnOut, 0, out, off, d);
        }
    }

    private void applyLinearBatch(float[] x, int m, LinearW lin, float[] out, int threads) {
        applyLinearBatchNoBias(x, m, lin, out, threads);
        if (lin.b != null) {
            addBiasInPlace(out, m, lin.outDim, lin.b);
        }
    }

    private void applyLinearBatchNoBias(float[] x, int m, LinearW lin, float[] out, int threads) {
        if (m == 0) {
            return;
        }
        if (lin.q8 != null) {
            ops.gemmQ8Parallel(x, m, lin.inDim, lin.q8, out, threads);
            return;
        }
        int k = lin.inDim;
        int n = lin.outDim;
        float[] w = lin.w;
        float[] inRow = (m == 1) ? x : new float[k];
        float[] outRow = (m == 1) ? out : new float[n];
        if (m == 1) {
            ops.matvec(w, n, k, inRow, outRow);
            return;
        }
        for (int r = 0; r < m; r++) {
            System.arraycopy(x, r * k, inRow, 0, k);
            ops.matvec(w, n, k, inRow, outRow);
            System.arraycopy(outRow, 0, out, r * n, n);
        }
    }

    private static void addBiasInPlace(float[] mat, int rows, int cols, float[] bias) {
        for (int r = 0; r < rows; r++) {
            int off = r * cols;
            for (int c = 0; c < cols; c++) {
                mat[off + c] += bias[c];
            }
        }
    }

    private static void geluErfInPlace(float[] data, int len) {
        for (int i = 0; i < len; i++) {
            data[i] = geluErf(data[i]);
        }
    }

    /** Exact GELU-erf matching {@code ggml_common.hpp::fast_gelu_erf_f32}. */
    static float geluErf(float x) {
        float z = x * INV_SQRT_2;
        float az = Math.abs(z);
        float t = 1.0f / (1.0f + 0.3275911f * az);
        float poly = t * (0.254829592f + t * (-0.284496736f
                + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float erfcAz = poly * (float) Math.exp(-az * az);
        float erfZ = z >= 0.0f ? (1.0f - erfcAz) : (erfcAz - 1.0f);
        return 0.5f * x * (1.0f + erfZ);
    }

    private static int resolveThreads(int requested) {
        if (requested > 0) {
            return requested;
        }
        return Math.max(1, Math.min(DEFAULT_MAX_THREADS, Runtime.getRuntime().availableProcessors()));
    }

    private long computeWeightMemoryBytes() {
        long bytes = 0L;
        bytes += charEmb.memoryBytes();
        bytes += floatBytes(segEmb) + floatBytes(posEmb) + floatBytes(surfLenEmb);
        bytes += floatBytes(bos) + floatBytes(eos);
        if (interBos != bos) {
            bytes += floatBytes(interBos);
        }
        if (interEos != eos) {
            bytes += floatBytes(interEos);
        }
        for (float[] ft : featTables) {
            bytes += floatBytes(ft);
        }
        for (float[] st : styleTables) {
            bytes += floatBytes(st);
        }
        for (float[] ht : historyTables) {
            bytes += floatBytes(ht);
        }
        if (wordEmbI8 != null) {
            bytes += wordEmbI8.length;
        }
        bytes += floatBytes(wordEmbScale) + floatBytes(wordEmbF32);
        bytes += linearBytes(wordProj);
        bytes += linearBytes(surfProj) + spanBytes(spanProj);
        bytes += lnBytes(encNorm) + lnBytes(edgeNorm) + scoreHeadBytes(finalScores);
        bytes += lnBytes(interNorm) + lnBytes(interEdgeNorm) + spanBytes(interSpanProj)
                + linearBytes(condProj) + scoreHeadBytes(interScores);
        for (EncoderLayerW el : encLayers) {
            bytes += lnBytes(el.norm1) + selfAttnBytes(el.attn) + lnBytes(el.norm2)
                    + linearBytes(el.fc1) + linearBytes(el.fc2);
        }
        bytes += lnBytes(stackMemNorm);
        for (StackLayerW sl : stackLayers) {
            bytes += lnBytes(sl.norm1) + selfAttnBytes(sl.selfAttn)
                    + lnBytes(sl.norm2) + crossAttnBytes(sl.crossAttn)
                    + lnBytes(sl.norm3) + linearBytes(sl.fc1) + linearBytes(sl.fc2)
                    + floatBytes(sl.relEmb) + floatBytes(sl.margScale);
        }
        return bytes;
    }

    private static long floatBytes(float[] arr) {
        return arr == null ? 0L : (long) arr.length * Float.BYTES;
    }

    private static long lnBytes(LayerNormW ln) {
        return ln == null ? 0L : floatBytes(ln.w) + floatBytes(ln.b);
    }

    private static long linearBytes(LinearW lin) {
        if (lin == null) {
            return 0L;
        }
        long wb = lin.q8 != null ? lin.q8.memoryBytes() : floatBytes(lin.w);
        return wb + floatBytes(lin.b);
    }

    private static long spanBytes(SpanProjW sp) {
        return sp == null ? 0L
                : linearBytes(sp.wFirst) + linearBytes(sp.wLast) + linearBytes(sp.wMean) + floatBytes(sp.b);
    }

    private static long selfAttnBytes(SelfAttnW sa) {
        return sa == null ? 0L : linearBytes(sa.inProj) + linearBytes(sa.outProj);
    }

    private static long crossAttnBytes(CrossAttnW ca) {
        return ca == null ? 0L : linearBytes(ca.qProj) + linearBytes(ca.kvProj) + linearBytes(ca.outProj);
    }

    private static long scoreHeadBytes(ScoreHeadW sh) {
        return sh == null ? 0L
                : lnBytes(sh.unaryNorm) + linearBytes(sh.unaryFc1) + linearBytes(sh.unaryFc2)
                + lnBytes(sh.outNorm) + linearBytes(sh.left) + linearBytes(sh.right);
    }

    /** EdgeStack top-K selection and relation matrix matching {@code pruner_plan.rs}. */
    static final class EdgeStackPlan {
        final int k;
        final int[] indices;
        final byte[] rel;
        final float[] logM;

        private EdgeStackPlan(int k, int[] indices, byte[] rel, float[] logM) {
            this.k = k;
            this.indices = indices;
            this.rel = rel;
            this.logM = logM;
        }

        static EdgeStackPlan build(
                int[] starts, int[] ends, float[] marginals, int nReading, double perChar, int minKeep) {
            int eCount = Math.min(Math.min(starts.length, ends.length), marginals.length);
            if (eCount == 0) {
                return new EdgeStackPlan(0, new int[0], new byte[0], new float[0]);
            }
            int want = Math.max((int) Math.ceil(Math.max(0.0, nReading * perChar)), Math.max(minKeep, 8));
            int k = Math.max(1, Math.min(want, eCount));

            Integer[] order = new Integer[eCount];
            for (int i = 0; i < eCount; i++) {
                order[i] = i;
            }
            Arrays.sort(order, (a, b) -> {
                int cmp = Float.compare(marginals[b], marginals[a]);
                return cmp != 0 ? cmp : Integer.compare(a, b);
            });
            int[] indices = new int[k];
            float[] logM = new float[k];
            for (int i = 0; i < k; i++) {
                int ei = order[i];
                indices[i] = ei;
                logM[i] = (float) Math.log(Math.max(marginals[ei], 1e-6f));
            }
            byte[] rel = new byte[k * k];
            for (int i = 0; i < k; i++) {
                int si = starts[indices[i]];
                int ti = ends[indices[i]];
                int rowOff = i * k;
                for (int j = 0; j < k; j++) {
                    if (i == j) {
                        rel[rowOff + j] = REL_SELF;
                        continue;
                    }
                    int sj = starts[indices[j]];
                    int tj = ends[indices[j]];
                    if (sj == ti) {
                        rel[rowOff + j] = REL_NEXT_ADJ;
                    } else if (sj > ti) {
                        rel[rowOff + j] = REL_AFTER;
                    } else if (tj == si) {
                        rel[rowOff + j] = REL_PREV_ADJ;
                    } else if (tj < si) {
                        rel[rowOff + j] = REL_BEFORE;
                    } else {
                        rel[rowOff + j] = REL_OVERLAP;
                    }
                }
            }
            return new EdgeStackPlan(k, indices, rel, logM);
        }

        float[] buildLayerBias(float[] relEmb, float[] margScale, int heads) {
            float[] bias = new float[heads * k * k];
            for (int h = 0; h < heads; h++) {
                float ms = margScale[h];
                int reOff = h * 6;
                int bhOff = h * k * k;
                for (int i = 0; i < k; i++) {
                    int rOff = i * k;
                    int bOff = bhOff + rOff;
                    for (int j = 0; j < k; j++) {
                        int r = rel[rOff + j] & 0xFF;
                        bias[bOff + j] = (r == REL_OVERLAP)
                                ? Float.NEGATIVE_INFINITY
                                : relEmb[reOff + r] + ms * logM[j];
                    }
                }
            }
            return bias;
        }
    }

    private static float[] uniformMarginals(int eCount) {
        float[] m = new float[eCount];
        Arrays.fill(m, 1.0f / Math.max(1, eCount));
        return m;
    }

    private static void scaleInPlace(float[] arr, float scale) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] *= scale;
        }
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(value, max));
    }

    private static TensorView requireTensor(SafeTensorsFile st, String name) throws IOException {
        if (!st.hasTensor(name)) {
            throw new IOException("Pruner missing required tensor: " + name);
        }
        return st.tensor(name);
    }

    private static float[] requireFloatArray(SafeTensorsFile st, String name) throws IOException {
        return requireTensor(st, name).copyToFloatArray();
    }

    private static LayerNormW loadLayerNorm(SafeTensorsFile st, String prefix) throws IOException {
        return new LayerNormW(
                requireFloatArray(st, prefix + ".weight"),
                requireFloatArray(st, prefix + ".bias"));
    }

    private static LinearW loadLinear(SafeTensorsFile st, String prefix, boolean forceQ8) throws IOException {
        TensorView wTv = requireTensor(st, prefix + ".weight");
        long[] shape = wTv.info().shape();
        int outDim = (int) shape[0];
        int inDim = (int) shape[1];
        float[] b = st.hasTensor(prefix + ".bias") ? st.tensor(prefix + ".bias").copyToFloatArray() : null;
        if (forceQ8 || (long) outDim * inDim >= Q8_THRESHOLD) {
            return new LinearW(Q8Matrix.quantizeFromTensor(wTv, outDim, inDim), null, b, outDim, inDim);
        }
        return new LinearW(null, wTv.copyToFloatArray(), b, outDim, inDim);
    }

    private static LinearW wrapLinear(float[] w, float[] b, int outDim, int inDim, boolean forceQ8) {
        if (forceQ8 || (long) outDim * inDim >= Q8_THRESHOLD) {
            return new LinearW(Q8Matrix.quantizeFromFloat(w, outDim, inDim), null, b, outDim, inDim);
        }
        return new LinearW(null, w, b, outDim, inDim);
    }

    private static SpanProjW loadSpanProj(SafeTensorsFile st, String prefix, int d) throws IOException {
        float[] raw = requireFloatArray(st, prefix + ".weight"); // [D, 3*D]
        float[] wFirst = new float[d * d];
        float[] wLast = new float[d * d];
        float[] wMean = new float[d * d];
        for (int outC = 0; outC < d; outC++) {
            int rawRow = outC * 3 * d;
            int partRow = outC * d;
            System.arraycopy(raw, rawRow, wFirst, partRow, d);
            System.arraycopy(raw, rawRow + d, wLast, partRow, d);
            System.arraycopy(raw, rawRow + 2 * d, wMean, partRow, d);
        }
        float[] b = requireFloatArray(st, prefix + ".bias");
        boolean q8 = (long) d * d >= Q8_THRESHOLD;
        return new SpanProjW(
                wrapLinear(wFirst, null, d, d, q8),
                wrapLinear(wLast, null, d, d, q8),
                wrapLinear(wMean, null, d, d, q8),
                b);
    }

    private static SelfAttnW loadSelfAttn(SafeTensorsFile st, String prefix, boolean forceQ8) throws IOException {
        TensorView inWTv = requireTensor(st, prefix + ".in_proj_weight");
        long[] shape = inWTv.info().shape();
        int outDim = (int) shape[0];
        int inDim = (int) shape[1];
        float[] inB = requireFloatArray(st, prefix + ".in_proj_bias");
        LinearW inProj = (forceQ8 || (long) outDim * inDim >= Q8_THRESHOLD)
                ? new LinearW(Q8Matrix.quantizeFromTensor(inWTv, outDim, inDim), null, inB, outDim, inDim)
                : new LinearW(null, inWTv.copyToFloatArray(), inB, outDim, inDim);
        LinearW outProj = loadLinear(st, prefix + ".out_proj", forceQ8);
        return new SelfAttnW(inProj, outProj);
    }

    private static CrossAttnW loadCrossAttn(
            SafeTensorsFile st, String prefix, int d, boolean forceQ8) throws IOException {
        float[] fullW = requireFloatArray(st, prefix + ".in_proj_weight"); // [3*D, D]
        float[] fullB = requireFloatArray(st, prefix + ".in_proj_bias");   // [3*D]
        float[] qW = Arrays.copyOfRange(fullW, 0, d * d);
        float[] qB = Arrays.copyOfRange(fullB, 0, d);
        float[] kvW = Arrays.copyOfRange(fullW, d * d, 3 * d * d);
        float[] kvB = Arrays.copyOfRange(fullB, d, 3 * d);
        return new CrossAttnW(
                wrapLinear(qW, qB, d, d, forceQ8),
                wrapLinear(kvW, kvB, 2 * d, d, forceQ8),
                loadLinear(st, prefix + ".out_proj", forceQ8));
    }

    private static ScoreHeadW loadScoreHead(SafeTensorsFile st, String prefix) throws IOException {
        return new ScoreHeadW(
                loadLayerNorm(st, prefix + "unary.0"),
                loadLinear(st, prefix + "unary.1", false),
                loadLinear(st, prefix + "unary.3", false),
                loadLayerNorm(st, prefix + "out_norm"),
                loadLinear(st, prefix + "left", false),
                loadLinear(st, prefix + "right", false));
    }

    /**
     * Compact Q8-backed character embedding table supporting both dense {@code char_emb}
     * and 2-band adaptive {@code nano} embeddings ({@code head} + {@code tail} + {@code tail_proj}).
     */
    private static final class CharEmbTable {
        final Q8Matrix headQ8;
        final Q8Matrix tailQ8;
        final float[] tailProj; // [d, rTail]
        final int vocabSize;
        final int nHead;
        final int d;
        final int rTail;

        CharEmbTable(Q8Matrix headQ8, Q8Matrix tailQ8, float[] tailProj,
                     int vocabSize, int nHead, int d, int rTail) {
            this.headQ8 = headQ8;
            this.tailQ8 = tailQ8;
            this.tailProj = tailProj;
            this.vocabSize = vocabSize;
            this.nHead = nHead;
            this.d = d;
            this.rTail = rTail;
        }

        void addScaledRow(int id, float weight, float[] dst, int dstOff) {
            if (id < nHead || tailQ8 == null) {
                byte[] data = headQ8.data();
                float scale = headQ8.scales()[id] * weight;
                int rowOff = id * d;
                for (int c = 0; c < d; c++) {
                    dst[dstOff + c] += data[rowOff + c] * scale;
                }
            } else {
                int tailId = id - nHead;
                byte[] tailData = tailQ8.data();
                float eff = tailQ8.scales()[tailId] * weight;
                int tailOff = tailId * rTail;
                for (int c = 0; c < d; c++) {
                    int pOff = c * rTail;
                    float acc = 0.0f;
                    for (int r = 0; r < rTail; r++) {
                        acc += tailData[tailOff + r] * tailProj[pOff + r];
                    }
                    dst[dstOff + c] += eff * acc;
                }
            }
        }

        long memoryBytes() {
            long bytes = headQ8.memoryBytes();
            if (tailQ8 != null) {
                bytes += tailQ8.memoryBytes();
            }
            bytes += floatBytes(tailProj);
            return bytes;
        }
    }

    private record LayerNormW(float[] w, float[] b) {
    }

    private record LinearW(Q8Matrix q8, float[] w, float[] b, int outDim, int inDim) {
    }

    private record SpanProjW(LinearW wFirst, LinearW wLast, LinearW wMean, float[] b) {
    }

    private record SelfAttnW(LinearW inProj, LinearW outProj) {
    }

    private record CrossAttnW(LinearW qProj, LinearW kvProj, LinearW outProj) {
    }

    private record EncoderLayerW(
            LayerNormW norm1, SelfAttnW attn, LayerNormW norm2, LinearW fc1, LinearW fc2) {
    }

    private record StackLayerW(
            LayerNormW norm1, SelfAttnW selfAttn,
            LayerNormW norm2, CrossAttnW crossAttn,
            LayerNormW norm3, LinearW fc1, LinearW fc2,
            float[] relEmb, float[] margScale) {
    }

    private record ScoreHeadW(
            LayerNormW unaryNorm, LinearW unaryFc1, LinearW unaryFc2,
            LayerNormW outNorm, LinearW left, LinearW right) {
    }
}
