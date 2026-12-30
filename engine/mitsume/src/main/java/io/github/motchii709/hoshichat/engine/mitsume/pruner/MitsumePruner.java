package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.crf.SemiMarkovCrf;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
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
 * <p>Supports all four {@code mitsume-v1} variants:
 * <ul>
 *   <li>{@code nano}: 2-band adaptive {@code char_emb} ({@code head}/{@code tail}/{@code tail_proj})</li>
 *   <li>{@code xsmall} / {@code small} / {@code medium}: dense {@code char_emb}</li>
 * </ul>
 */
public final class MitsumePruner {
    private static final float LAYER_NORM_EPS = 1e-5f;
    private static final float INV_SQRT_2 = 0.7071067811865475f;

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

    private final int charVocab;
    private final float[] charEmb;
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
    private final float[] wordProjW;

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

    private MitsumePruner(
            MitsumeConfig.PrunerConfig cfg,
            TensorOps ops,
            int charVocab,
            float[] charEmb,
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
            float[] wordProjW,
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
        this.charVocab = charVocab;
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
        this.wordProjW = wordProjW;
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
    }

    /** Loads all Pruner weights from {@code st} using {@code config} and {@link TensorOpsProvider#get()}. */
    public static MitsumePruner load(SafeTensorsFile st, MitsumeConfig config) throws IOException {
        return load(st, config, TensorOpsProvider.get());
    }

    /** Loads all Pruner weights from {@code st} using {@code config} and an explicit {@link TensorOps}. */
    public static MitsumePruner load(SafeTensorsFile st, MitsumeConfig config, TensorOps ops) throws IOException {
        Objects.requireNonNull(st, "st");
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(ops, "ops");
        MitsumeConfig.PrunerConfig cfg = config.pruner();
        if (cfg == null) {
            throw new IOException("MitsumeConfig missing pruner section");
        }
        int d = cfg.dModel();
        int r = cfg.rank();
        String p = "pruner.";

        // 1. Char embedding (dense or 2-band adaptive for nano)
        int charVocab;
        float[] charEmb;
        if (st.hasTensor(p + "char_emb.weight")) {
            TensorView tv = st.tensor(p + "char_emb.weight");
            charVocab = (int) tv.info().shape()[0];
            charEmb = tv.copyToFloatArray();
        } else {
            TensorView headTv = requireTensor(st, p + "char_emb_head.weight");
            TensorView tailTv = requireTensor(st, p + "char_emb_tail.weight");
            TensorView projTv = requireTensor(st, p + "char_emb_tail_proj.weight");
            int nHead = (int) headTv.info().shape()[0];
            int nTail = (int) tailTv.info().shape()[0];
            int rTail = (int) tailTv.info().shape()[1];
            float[] headArr = headTv.copyToFloatArray();
            float[] tailArr = tailTv.copyToFloatArray();
            float[] projArr = projTv.copyToFloatArray(); // [D, rTail]
            charVocab = nHead + nTail;
            charEmb = new float[charVocab * d];
            System.arraycopy(headArr, 0, charEmb, 0, headArr.length);
            for (int i = 0; i < nTail; i++) {
                int tailOff = i * rTail;
                int outOff = (nHead + i) * d;
                for (int c = 0; c < d; c++) {
                    charEmb[outOff + c] = ops.dot(tailArr, tailOff, projArr, c * rTail, rTail);
                }
            }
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

        // Optional hashed word embedding (INT8 + scale or F32)
        int wordBucketsCfg = cfg.surfaceBuckets() != null ? cfg.surfaceBuckets() : 0;
        boolean hasWordEmb = false;
        boolean wordInt8 = false;
        int wordDim = 0;
        int wordBuckets = 0;
        byte[] wordEmbI8 = null;
        float[] wordEmbScale = null;
        float[] wordEmbF32 = null;
        float[] wordProjW = null;
        if (wordBucketsCfg > 0) {
            if (st.hasTensor(p + "word_emb.int8") && st.hasTensor(p + "word_emb.scale")) {
                TensorView i8Tv = st.tensor(p + "word_emb.int8");
                TensorView scTv = st.tensor(p + "word_emb.scale");
                wordBuckets = (int) i8Tv.info().shape()[0];
                wordDim = (int) i8Tv.info().shape()[1];
                wordEmbI8 = i8Tv.copyToByteArray();
                wordEmbScale = scTv.copyToFloatArray();
                wordProjW = requireFloatArray(st, p + "word_proj.weight");
                hasWordEmb = true;
                wordInt8 = true;
            } else if (st.hasTensor(p + "word_emb.weight")) {
                TensorView wTv = st.tensor(p + "word_emb.weight");
                wordBuckets = (int) wTv.info().shape()[0];
                wordDim = (int) wTv.info().shape()[1];
                wordEmbF32 = wTv.copyToFloatArray();
                wordProjW = requireFloatArray(st, p + "word_proj.weight");
                hasWordEmb = true;
                wordInt8 = false;
            }
        }

        LinearW surfProj = loadLinear(st, p + "surf_proj");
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
            condProj = loadLinear(st, p + "cond_proj");
            interScores = loadScoreHead(st, p + "inter_");
        }

        EncoderLayerW[] encLayers = new EncoderLayerW[cfg.layers()];
        for (int i = 0; i < cfg.layers(); i++) {
            String lp = p + "encoder.layers." + i + ".";
            encLayers[i] = new EncoderLayerW(
                    loadLayerNorm(st, lp + "norm1"),
                    loadSelfAttn(st, lp + "self_attn"),
                    loadLayerNorm(st, lp + "norm2"),
                    loadLinear(st, lp + "linear1"),
                    loadLinear(st, lp + "linear2")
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
                        loadSelfAttn(st, sp + "self_attn"),
                        loadLayerNorm(st, sp + "norm2"),
                        loadCrossAttn(st, sp + "cross_attn", d),
                        loadLayerNorm(st, sp + "norm3"),
                        loadLinear(st, sp + "linear1"),
                        loadLinear(st, sp + "linear2"),
                        requireFloatArray(st, sp + "rel_emb"),
                        requireFloatArray(st, sp + "marg_scale")
                );
            }
        }

        return new MitsumePruner(
                cfg, ops, charVocab, charEmb, segEmb, posEmb, surfLenEmb,
                featTables, featRows, styleTables, historyTables, historyRows,
                hasWordEmb, wordInt8, wordDim, wordBuckets, wordEmbI8, wordEmbScale, wordEmbF32, wordProjW,
                surfProj, spanProj, encNorm, edgeNorm, finalScores,
                interNorm, interEdgeNorm, interSpanProj, condProj, interScores,
                encLayers, hasEdgeStack, stackHeads, stackPerChar, stackMinKeep, stackMemNorm, stackLayers
        );
    }

    /** Executes the full 2-pass Self-Conditioned Pruner + EdgeStack over a lattice. */
    public PrunerScores score(
            MitsumeVocab vocab, String leftContext, String reading, LatticeEdge[] edges) {
        PrunerInputBuilder.PrunerInputs inputs = PrunerInputBuilder.build(vocab, cfg, leftContext, reading, edges);
        return score(inputs);
    }

    /** Executes the full 2-pass Self-Conditioned Pruner + EdgeStack from prepared inputs. */
    public PrunerScores score(PrunerInputBuilder.PrunerInputs inputs) {
        Objects.requireNonNull(inputs, "inputs");
        int eCount = inputs.edgeStarts().length;
        int n = inputs.readingLength();
        if (eCount == 0 || n == 0) {
            return new PrunerScores(new float[0], new float[0], new float[0], rank, bos.clone(), eos.clone());
        }
        int tLen = inputs.tokens().length;
        int uCount = inputs.uniqueCount();
        int d = dModel;

        // 1. Token embeddings [T, D] = char_emb + seg_emb + pos_emb
        int maxPos = Math.max(1, posEmb.length / d);
        int maxSeg = Math.max(1, segEmb.length / d);
        float[] x = new float[tLen * d];
        for (int t = 0; t < tLen; t++) {
            int cid = clamp(inputs.tokens()[t], 0, charVocab - 1);
            int sid = clamp(inputs.segments()[t], 0, maxSeg - 1);
            int pid = clamp(t, 0, maxPos - 1);
            int xOff = t * d;
            int cOff = cid * d;
            int sOff = sid * d;
            int pOff = pid * d;
            for (int c = 0; c < d; c++) {
                x[xOff + c] = charEmb[cOff + c] + segEmb[sOff + c] + posEmb[pOff + c];
            }
        }

        // 2. Unique surface embeddings [U, D] = surf_proj(bag + surf_len_emb) + word_proj(hash_sum)
        float[] surfOut = new float[uCount * d];
        float[] bagRow = new float[d];
        float[] wordSum = hasWordEmb ? new float[wordDim] : null;
        float[] wordProjOut = hasWordEmb ? new float[d] : null;
        int maxSurfLenIdx = Math.max(1, surfLenEmb.length / d) - 1;
        for (int u = 0; u < uCount; u++) {
            Arrays.fill(bagRow, 0.0f);
            int cnt = inputs.surfLengths()[u];
            int rowBase = u * PrunerInputBuilder.MAX_SURFACE_CHARS;
            if (cnt > 0) {
                float share = 1.0f / (float) cnt;
                for (int j = 0; j < cnt; j++) {
                    int cid = clamp(inputs.uniqueSurfaces()[rowBase + j], 0, charVocab - 1);
                    int cOff = cid * d;
                    for (int c = 0; c < d; c++) {
                        bagRow[c] += share * charEmb[cOff + c];
                    }
                }
            }
            int lenIdx = clamp(cnt, 0, maxSurfLenIdx);
            int lenOff = lenIdx * d;
            for (int c = 0; c < d; c++) {
                bagRow[c] += surfLenEmb[lenOff + c];
            }
            float[] dst = new float[d];
            linearRow(bagRow, surfProj, dst);

            if (hasWordEmb && inputs.wordBuckets().length >= (u + 1) * 2) {
                int b0 = clamp(inputs.wordBuckets()[u * 2], 0, wordBuckets - 1);
                int b1 = clamp(inputs.wordBuckets()[u * 2 + 1], 0, wordBuckets - 1);
                if (wordInt8) {
                    int off0 = b0 * wordDim;
                    int off1 = b1 * wordDim;
                    float s0 = wordEmbScale[b0];
                    float s1 = wordEmbScale[b1];
                    for (int c = 0; c < wordDim; c++) {
                        wordSum[c] = wordEmbI8[off0 + c] * s0 + wordEmbI8[off1 + c] * s1;
                    }
                } else {
                    int off0 = b0 * wordDim;
                    int off1 = b1 * wordDim;
                    for (int c = 0; c < wordDim; c++) {
                        wordSum[c] = wordEmbF32[off0 + c] + wordEmbF32[off1 + c];
                    }
                }
                ops.matvec(wordProjW, d, wordDim, wordSum, wordProjOut);
                ops.addInPlace(dst, wordProjOut, d);
            }
            System.arraycopy(dst, 0, surfOut, u * d, d);
        }

        // 3. Per-edge features [E, D] = surf[surfaceIdx] + categorical[5] + optional history/style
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

        // 4. Lower pass + intermediate CRF marginals + feedback injection
        float[] interMarginals = null;
        if (selfCond) {
            for (int l = 0; l < interLayer; l++) {
                runEncoderLayer(x, tLen, encLayers[l]);
            }
            float[] interQ = computeSpanPlusFeat(
                    x, inputs.readPositions(), n,
                    inputs.edgeStarts(), inputs.edgeEnds(), edgeFeat, eCount,
                    interNorm, interSpanProj, interEdgeNorm);
            PrunerScores interOut = runScoreHead(interQ, eCount, interScores, interBos, interEos);
            interMarginals = SemiMarkovCrf.marginalsWithTemp(
                    interOut.phi(), interOut.leftFactor(), interOut.rightFactor(), rank,
                    interBos, interEos, inputs.edgeStarts(), inputs.edgeEnds(), n, 1.0f);

            // Linearity identity: sum_e cov[pos, e] * (W @ ef[e] + b) = W @ (sum_e cov[pos, e] * ef[e]) + sum_e cov[pos, e] * b
            float[] agg = new float[d];
            float[] proj = new float[d];
            for (int pos = 0; pos < n; pos++) {
                int tok = inputs.readPositions()[pos];
                if (tok < 0 || tok >= tLen) {
                    continue;
                }
                Arrays.fill(agg, 0.0f);
                float covSum = 0.0f;
                for (int e = 0; e < eCount; e++) {
                    if (inputs.edgeStarts()[e] <= pos && pos < inputs.edgeEnds()[e]) {
                        float m = interMarginals[e];
                        if (m > 0.0f) {
                            covSum += m;
                            int efOff = e * d;
                            for (int c = 0; c < d; c++) {
                                agg[c] += m * edgeFeat[efOff + c];
                            }
                        }
                    }
                }
                if (covSum > 0.0f) {
                    ops.matvec(condProj.w, d, d, agg, proj);
                    int xOff = tok * d;
                    for (int c = 0; c < d; c++) {
                        x[xOff + c] += proj[c] + covSum * condProj.b[c];
                    }
                }
            }
        }

        // 5. Upper encoder layers -> enc_norm -> span_proj + edge_feat -> edge_norm -> q0 [E, D]
        for (int l = interLayer; l < encLayersCount; l++) {
            runEncoderLayer(x, tLen, encLayers[l]);
        }
        float[] mem = new float[tLen * d];
        layerNormRows(x, tLen, encNorm, mem);

        float[] q0 = computeSpanPlusFeatAlreadyNormed(
                mem, inputs.readPositions(), n,
                inputs.edgeStarts(), inputs.edgeEnds(), edgeFeat, eCount,
                spanProj, edgeNorm);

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
            layerNormRows(mem, tLen, stackMemNorm, memN);

            float[] tmpNorm = new float[k * d];
            for (int l = 0; l < stackLayers.length; l++) {
                StackLayerW sl = stackLayers[l];
                float[] bias = plan.buildLayerBias(sl.relEmb, sl.margScale, stackHeads);
                layerNormRows(cur, k, sl.norm1, tmpNorm);
                runSelfAttn(tmpNorm, k, sl.selfAttn, stackHeads, bias, cur);
                layerNormRows(cur, k, sl.norm2, tmpNorm);
                runCrossAttn(tmpNorm, k, memN, tLen, sl.crossAttn, stackHeads, cur);
                layerNormRows(cur, k, sl.norm3, tmpNorm);
                runFfn(tmpNorm, k, sl.fc1, sl.fc2, cur);
            }
            for (int i = 0; i < k; i++) {
                System.arraycopy(cur, i * d, q0, plan.indices[i] * d, d);
            }
        }

        // 7. Final unary + factor head
        return runScoreHead(q0, eCount, finalScores, bos, eos);
    }

    private float[] computeSpanPlusFeat(
            float[] x, int[] readPos, int n,
            int[] starts, int[] ends, float[] edgeFeat, int eCount,
            LayerNormW preNorm, SpanProjW sp, LayerNormW postEdgeNorm) {
        int d = dModel;
        float[] reading = new float[n * d];
        float[] rowIn = new float[d];
        float[] rowOut = new float[d];
        for (int r = 0; r < n; r++) {
            int pos = readPos[r];
            System.arraycopy(x, pos * d, rowIn, 0, d);
            ops.layerNorm(rowIn, preNorm.w, preNorm.b, LAYER_NORM_EPS, rowOut);
            System.arraycopy(rowOut, 0, reading, r * d, d);
        }
        return finishSpanPlusFeat(reading, n, starts, ends, edgeFeat, eCount, sp, postEdgeNorm);
    }

    private float[] computeSpanPlusFeatAlreadyNormed(
            float[] mem, int[] readPos, int n,
            int[] starts, int[] ends, float[] edgeFeat, int eCount,
            SpanProjW sp, LayerNormW postEdgeNorm) {
        int d = dModel;
        float[] reading = new float[n * d];
        for (int r = 0; r < n; r++) {
            int pos = readPos[r];
            System.arraycopy(mem, pos * d, reading, r * d, d);
        }
        return finishSpanPlusFeat(reading, n, starts, ends, edgeFeat, eCount, sp, postEdgeNorm);
    }

    private float[] finishSpanPlusFeat(
            float[] reading, int n, int[] starts, int[] ends, float[] edgeFeat, int eCount,
            SpanProjW sp, LayerNormW postEdgeNorm) {
        int d = dModel;
        float[] pFirst = new float[n * d];
        float[] pLast = new float[n * d];
        float[] pMean = new float[n * d];
        float[] row = new float[d];
        float[] out = new float[d];
        for (int r = 0; r < n; r++) {
            System.arraycopy(reading, r * d, row, 0, d);
            ops.matvec(sp.wFirst, d, d, row, out);
            System.arraycopy(out, 0, pFirst, r * d, d);
            ops.matvec(sp.wLast, d, d, row, out);
            System.arraycopy(out, 0, pLast, r * d, d);
            ops.matvec(sp.wMean, d, d, row, out);
            System.arraycopy(out, 0, pMean, r * d, d);
        }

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
        float[] sum = new float[d];
        float[] normed = new float[d];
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
                sum[c] = pFirst[fOff + c] + pLast[lOff + c] + sp.b[c]
                        + edgeFeat[efOff + c] + (psum[hiOff + c] - psum[loOff + c]) * invLen;
            }
            ops.layerNorm(sum, postEdgeNorm.w, postEdgeNorm.b, LAYER_NORM_EPS, normed);
            System.arraycopy(normed, 0, q, efOff, d);
        }
        return q;
    }

    private PrunerScores runScoreHead(float[] q, int eCount, ScoreHeadW head, float[] bosVec, float[] eosVec) {
        int d = dModel;
        int r = rank;
        float[] phi = new float[eCount];
        float[] left = new float[eCount * r];
        float[] right = new float[eCount * r];
        float[] row = new float[d];
        float[] normed = new float[d];
        int ffnDim = head.unaryFc1.outDim;
        float[] hid = new float[ffnDim];
        float[] single = new float[1];
        float[] lOut = new float[r];
        float[] rOut = new float[r];

        for (int e = 0; e < eCount; e++) {
            System.arraycopy(q, e * d, row, 0, d);
            ops.layerNorm(row, head.unaryNorm.w, head.unaryNorm.b, LAYER_NORM_EPS, normed);
            linearRow(normed, head.unaryFc1, hid);
            for (int i = 0; i < ffnDim; i++) {
                hid[i] = geluErf(hid[i]);
            }
            linearRow(hid, head.unaryFc2, single);
            phi[e] = single[0];

            ops.layerNorm(row, head.outNorm.w, head.outNorm.b, LAYER_NORM_EPS, normed);
            linearRow(normed, head.left, lOut);
            linearRow(normed, head.right, rOut);
            System.arraycopy(lOut, 0, left, e * r, r);
            System.arraycopy(rOut, 0, right, e * r, r);
        }
        return new PrunerScores(phi, left, right, r, bosVec.clone(), eosVec.clone());
    }

    private void runEncoderLayer(float[] x, int tLen, EncoderLayerW layer) {
        int d = dModel;
        float[] norm = new float[tLen * d];
        layerNormRows(x, tLen, layer.norm1, norm);
        runSelfAttn(norm, tLen, layer.attn, encHeads, null, x);
        layerNormRows(x, tLen, layer.norm2, norm);
        runFfn(norm, tLen, layer.fc1, layer.fc2, x);
    }

    private void runSelfAttn(float[] x, int tLen, SelfAttnW attn, int heads, float[] biasMask, float[] residualDst) {
        int d = dModel;
        int hd = d / heads;
        float scale = 1.0f / (float) Math.sqrt(hd);
        float[] qkv = new float[tLen * 3 * d];
        float[] inRow = new float[d];
        float[] outRow = new float[3 * d];
        for (int t = 0; t < tLen; t++) {
            System.arraycopy(x, t * d, inRow, 0, d);
            linearRow(inRow, attn.inProj, outRow);
            System.arraycopy(outRow, 0, qkv, t * 3 * d, 3 * d);
        }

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

        float[] projIn = new float[d];
        float[] projOut = new float[d];
        for (int t = 0; t < tLen; t++) {
            System.arraycopy(ctx, t * d, projIn, 0, d);
            linearRow(projIn, attn.outProj, projOut);
            int dstOff = t * d;
            for (int c = 0; c < d; c++) {
                residualDst[dstOff + c] += projOut[c];
            }
        }
    }

    private void runCrossAttn(
            float[] qIn, int kLen, float[] mem, int tLen, CrossAttnW attn, int heads, float[] residualDst) {
        int d = dModel;
        int hd = d / heads;
        float scale = 1.0f / (float) Math.sqrt(hd);

        float[] qMat = new float[kLen * d];
        float[] qRowIn = new float[d];
        float[] qRowOut = new float[d];
        for (int i = 0; i < kLen; i++) {
            System.arraycopy(qIn, i * d, qRowIn, 0, d);
            linearRow(qRowIn, attn.qProj, qRowOut);
            System.arraycopy(qRowOut, 0, qMat, i * d, d);
        }

        float[] kvMat = new float[tLen * 2 * d];
        float[] mRowIn = new float[d];
        float[] kvRowOut = new float[2 * d];
        for (int t = 0; t < tLen; t++) {
            System.arraycopy(mem, t * d, mRowIn, 0, d);
            linearRow(mRowIn, attn.kvProj, kvRowOut);
            System.arraycopy(kvRowOut, 0, kvMat, t * 2 * d, 2 * d);
        }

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

        float[] projIn = new float[d];
        float[] projOut = new float[d];
        for (int i = 0; i < kLen; i++) {
            System.arraycopy(ctx, i * d, projIn, 0, d);
            linearRow(projIn, attn.outProj, projOut);
            int dstOff = i * d;
            for (int c = 0; c < d; c++) {
                residualDst[dstOff + c] += projOut[c];
            }
        }
    }

    private void runFfn(float[] x, int rows, LinearW fc1, LinearW fc2, float[] residualDst) {
        int d = dModel;
        int f = fc1.outDim;
        float[] inRow = new float[d];
        float[] hid = new float[f];
        float[] outRow = new float[d];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(x, r * d, inRow, 0, d);
            linearRow(inRow, fc1, hid);
            for (int i = 0; i < f; i++) {
                hid[i] = geluErf(hid[i]);
            }
            linearRow(hid, fc2, outRow);
            int dstOff = r * d;
            for (int c = 0; c < d; c++) {
                residualDst[dstOff + c] += outRow[c];
            }
        }
    }

    private void layerNormRows(float[] x, int rows, LayerNormW ln, float[] out) {
        int d = dModel;
        float[] inRow = new float[d];
        float[] outRow = new float[d];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(x, r * d, inRow, 0, d);
            ops.layerNorm(inRow, ln.w, ln.b, LAYER_NORM_EPS, outRow);
            System.arraycopy(outRow, 0, out, r * d, d);
        }
    }

    private void linearRow(float[] x, LinearW lin, float[] out) {
        ops.matvec(lin.w, lin.outDim, lin.inDim, x, out);
        if (lin.b != null) {
            ops.addInPlace(out, lin.b, lin.outDim);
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

    private static LinearW loadLinear(SafeTensorsFile st, String prefix) throws IOException {
        TensorView wTv = requireTensor(st, prefix + ".weight");
        long[] shape = wTv.info().shape();
        int outDim = (int) shape[0];
        int inDim = (int) shape[1];
        float[] b = st.hasTensor(prefix + ".bias") ? st.tensor(prefix + ".bias").copyToFloatArray() : null;
        return new LinearW(wTv.copyToFloatArray(), b, outDim, inDim);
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
        return new SpanProjW(wFirst, wLast, wMean, b);
    }

    private static SelfAttnW loadSelfAttn(SafeTensorsFile st, String prefix) throws IOException {
        TensorView inWTv = requireTensor(st, prefix + ".in_proj_weight");
        long[] shape = inWTv.info().shape();
        LinearW inProj = new LinearW(
                inWTv.copyToFloatArray(),
                requireFloatArray(st, prefix + ".in_proj_bias"),
                (int) shape[0],
                (int) shape[1]);
        LinearW outProj = loadLinear(st, prefix + ".out_proj");
        return new SelfAttnW(inProj, outProj);
    }

    private static CrossAttnW loadCrossAttn(SafeTensorsFile st, String prefix, int d) throws IOException {
        float[] fullW = requireFloatArray(st, prefix + ".in_proj_weight"); // [3*D, D]
        float[] fullB = requireFloatArray(st, prefix + ".in_proj_bias");   // [3*D]
        float[] qW = Arrays.copyOfRange(fullW, 0, d * d);
        float[] qB = Arrays.copyOfRange(fullB, 0, d);
        float[] kvW = Arrays.copyOfRange(fullW, d * d, 3 * d * d);
        float[] kvB = Arrays.copyOfRange(fullB, d, 3 * d);
        return new CrossAttnW(
                new LinearW(qW, qB, d, d),
                new LinearW(kvW, kvB, 2 * d, d),
                loadLinear(st, prefix + ".out_proj"));
    }

    private static ScoreHeadW loadScoreHead(SafeTensorsFile st, String prefix) throws IOException {
        return new ScoreHeadW(
                loadLayerNorm(st, prefix + "unary.0"),
                loadLinear(st, prefix + "unary.1"),
                loadLinear(st, prefix + "unary.3"),
                loadLayerNorm(st, prefix + "out_norm"),
                loadLinear(st, prefix + "left"),
                loadLinear(st, prefix + "right"));
    }

    private record LayerNormW(float[] w, float[] b) {
    }

    private record LinearW(float[] w, float[] b, int outDim, int inDim) {
    }

    private record SpanProjW(float[] wFirst, float[] wLast, float[] wMean, float[] b) {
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
