package io.github.motchii709.hoshichat.engine.mitsume.lm;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOps;
import io.github.motchii709.hoshichat.engine.safetensors.TensorView;

import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Q8-quantized weights for a single {@code mitsume-v1} CharLM ({@code lm.shared.}, {@code lm.fwd.},
 * or {@code lm.rev.}).
 *
 * <p>All 2D weight matrices are stored as per-row symmetric INT8 {@link Q8Matrix} instances streamed
 * directly from {@link SafeTensorsFile}, cutting weight RAM ~4x (and ~8x on {@code nano}'s 2-band
 * adaptive embedding without ever materializing a full FP32 {@code [vocab, dModel]} matrix).
 * Shared weights referenced through {@code attn_map}, {@code ffn_map}, or {@code layer_map} are
 * quantized and stored once and reused across layers.
 *
 * <p>Supports all four model variants matching {@code mitsume-ggml/cpp/ggml_common.hpp}:
 * <ul>
 *   <li><b>nano</b> ({@code apex_v7_decoupled_fwd}): decoupled {@code layers.{l}.ln1/ln2},
 *       shared {@code attns.{ai}.*} via {@code attn_map}, independent SwiGLU {@code ffns.{fi}.*}
 *       with heterogeneous widths ({@code unique_ffn_dims}), RMSNorm (no bias), and 2-band adaptive
 *       tied embeddings ({@code emb_head}, {@code emb_tail}, {@code emb_tail_proj}).</li>
 *   <li><b>xsmall / small</b>: standard {@code blocks.{l}.*} with LayerNorm (bias), GELU-erf FFN,
 *       and full tied {@code emb.weight}.</li>
 *   <li><b>medium</b>: independent {@code lm.fwd.*} and {@code lm.rev.*} weight sets with
 *       LayerNorm (bias), GELU-erf FFN, and full tied {@code emb.weight}.</li>
 * </ul>
 */
public final class CharLmWeights {
    public static final float LAYER_NORM_EPS = 1e-5f;
    public static final float RMS_NORM_EPS = 1e-6f;

    /** Q8-quantized weights for one resolved Transformer layer (shared references preserved). */
    public record LayerWeights(
            float[] ln1Weight,
            float[] ln1Bias,
            float[] ln2Weight,
            float[] ln2Bias,
            Q8Matrix qkvWeight,
            Q8Matrix projWeight,
            Q8Matrix fcGateWeight,
            Q8Matrix fc1Weight,
            Q8Matrix fc2Weight,
            int ffnDim) {
    }

    private final String prefix;
    private final int dModel;
    private final int layers;
    private final int heads;
    private final int kvHeads;
    private final int headDim;
    private final int embRows;
    private final int embDim;
    private final int outputVocabSize;
    private final boolean useRmsNorm;
    private final boolean swiGlu;
    private final float normEps;

    // Standard tied embedding (non-null when !twoBandEmbedding)
    private final Q8Matrix embWeight;     // [embRows, embDim]
    // 2-band adaptive tied embedding (non-null when twoBandEmbedding, e.g. nano)
    private final Q8Matrix embHead;       // [embCutoff, dModel]
    private final Q8Matrix embTail;       // [embRows - embCutoff, tailDim]
    private final Q8Matrix embTailProj;   // [dModel, tailDim] (for token lookup: proj @ tailRow)
    private final Q8Matrix embTailProjT;  // [tailDim, dModel] (for LM head: proj^T @ hidden)
    private final int embCutoff;
    private final int tailDim;

    private final Q8Matrix embProjIn;     // [dModel, embDim] or null when embDim == dModel
    private final Q8Matrix embProjOut;    // [embDim, dModel] or null when embDim == dModel
    private final float[] normWeight;     // [dModel]
    private final float[] normBias;       // [dModel] or null for RMSNorm
    private final LayerWeights[] blocks;

    /** Full constructor supporting both standard tied and 2-band adaptive {@link Q8Matrix} embeddings. */
    public CharLmWeights(
            String prefix,
            int dModel,
            int layers,
            int heads,
            int kvHeads,
            int embRows,
            int embDim,
            int outputVocabSize,
            boolean useRmsNorm,
            boolean swiGlu,
            Q8Matrix embWeight,
            Q8Matrix embHead,
            Q8Matrix embTail,
            Q8Matrix embTailProj,
            Q8Matrix embTailProjT,
            int embCutoff,
            int tailDim,
            Q8Matrix embProjIn,
            Q8Matrix embProjOut,
            float[] normWeight,
            float[] normBias,
            LayerWeights[] blocks) {
        this.prefix = Objects.requireNonNull(prefix, "prefix");
        if (dModel <= 0 || layers <= 0 || heads <= 0 || kvHeads <= 0) {
            throw new IllegalArgumentException("Model dimensions must be positive");
        }
        if (dModel % heads != 0) {
            throw new IllegalArgumentException("dModel (" + dModel + ") not divisible by heads (" + heads + ")");
        }
        if (heads % kvHeads != 0) {
            throw new IllegalArgumentException("heads (" + heads + ") not divisible by kvHeads (" + kvHeads + ")");
        }
        if (embWeight == null && (embHead == null || embTail == null || embTailProj == null || embTailProjT == null)) {
            throw new IllegalArgumentException("Must supply either embWeight or all 2-band embedding matrices");
        }
        this.dModel = dModel;
        this.layers = layers;
        this.heads = heads;
        this.kvHeads = kvHeads;
        this.headDim = dModel / heads;
        this.embRows = embRows;
        this.embDim = embDim;
        this.outputVocabSize = Math.min(Math.max(0, outputVocabSize), embRows);
        this.useRmsNorm = useRmsNorm;
        this.swiGlu = swiGlu;
        this.normEps = useRmsNorm ? RMS_NORM_EPS : LAYER_NORM_EPS;
        this.embWeight = embWeight;
        this.embHead = embHead;
        this.embTail = embTail;
        this.embTailProj = embTailProj;
        this.embTailProjT = embTailProjT;
        this.embCutoff = embCutoff;
        this.tailDim = tailDim;
        this.embProjIn = embProjIn;
        this.embProjOut = embProjOut;
        this.normWeight = Objects.requireNonNull(normWeight, "normWeight");
        this.normBias = normBias;
        this.blocks = Objects.requireNonNull(blocks, "blocks");
    }

    /** Convenience constructor for standard tied {@link Q8Matrix} embeddings. */
    public CharLmWeights(
            String prefix,
            int dModel,
            int layers,
            int heads,
            int kvHeads,
            int embRows,
            int embDim,
            int outputVocabSize,
            boolean useRmsNorm,
            boolean swiGlu,
            Q8Matrix embWeight,
            Q8Matrix embProjIn,
            Q8Matrix embProjOut,
            float[] normWeight,
            float[] normBias,
            LayerWeights[] blocks) {
        this(
                prefix, dModel, layers, heads, kvHeads, embRows, embDim, outputVocabSize,
                useRmsNorm, swiGlu,
                Objects.requireNonNull(embWeight, "embWeight"),
                null, null, null, null, 0, 0,
                embProjIn, embProjOut, normWeight, normBias, blocks);
    }

    /**
     * Backward-compatible convenience constructor accepting FP32 embedding/projection arrays and
     * quantizing them to {@link Q8Matrix}.
     */
    public CharLmWeights(
            String prefix,
            int dModel,
            int layers,
            int heads,
            int kvHeads,
            int embRows,
            int embDim,
            int outputVocabSize,
            boolean useRmsNorm,
            boolean swiGlu,
            float[] embWeight,
            float[] embProjIn,
            float[] embProjOut,
            float[] normWeight,
            float[] normBias,
            LayerWeights[] blocks) {
        this(
                prefix, dModel, layers, heads, kvHeads, embRows, embDim, outputVocabSize,
                useRmsNorm, swiGlu,
                Q8Matrix.quantizeFromFloat(Objects.requireNonNull(embWeight, "embWeight"), embRows, embDim),
                embProjIn != null ? Q8Matrix.quantizeFromFloat(embProjIn, dModel, embDim) : null,
                embProjOut != null ? Q8Matrix.quantizeFromFloat(embProjOut, embDim, dModel) : null,
                normWeight, normBias, blocks);
    }

    /**
     * Loads and Q8-quantizes a CharLM weight set from {@code sf} under {@code prefix}
     * (e.g. {@code "lm.shared."}, {@code "lm.fwd."}, or {@code "lm.rev."}).
     *
     * <p>Streams 2D tensors row-by-row directly into {@link Q8Matrix} and caches shared matrices
     * referenced through {@code attn_map}/{@code ffn_map}/{@code layer_map} so they are quantized
     * and stored once.
     */
    public static CharLmWeights load(
            SafeTensorsFile sf,
            String prefix,
            MitsumeConfig.CharLmConfig cfg,
            int outputVocabSize) {
        Objects.requireNonNull(sf, "sf");
        Objects.requireNonNull(prefix, "prefix");
        Objects.requireNonNull(cfg, "cfg");
        String pfx = prefix.endsWith(".") ? prefix : prefix + ".";

        int dModel = cfg.dModel();
        int numLayers = cfg.layers();
        int heads = cfg.heads();
        int kvHeads = (cfg.kvHeads() != null && cfg.kvHeads() > 0) ? cfg.kvHeads() : heads;
        if (dModel % heads != 0) {
            throw new IllegalArgumentException("d_model (" + dModel + ") not divisible by heads (" + heads + ")");
        }
        if (heads % kvHeads != 0) {
            throw new IllegalArgumentException("heads (" + heads + ") not divisible by kv_heads (" + kvHeads + ")");
        }
        int headDim = dModel / heads;
        int qkvOut = (heads + 2 * kvHeads) * headDim;
        int defaultFfn = cfg.ffn();

        boolean useRmsNorm = !sf.hasTensor(pfx + "norm.bias");
        boolean isSwiGlu = sf.hasTensor(pfx + "blocks.0.fc_gate.weight")
                || sf.hasTensor(pfx + "ffns.0.fc_gate.weight");

        // Embeddings: streaming Q8 standard tied emb.weight OR native 2-band adaptive Q8 matrices.
        Q8Matrix embWeight = null;
        Q8Matrix embHead = null;
        Q8Matrix embTail = null;
        Q8Matrix embTailProj = null;
        Q8Matrix embTailProjT = null;
        int embRows;
        int embDim;
        int embCutoff = 0;
        int tailDim = 0;
        if (sf.hasTensor(pfx + "emb.weight")) {
            TensorView tv = sf.tensor(pfx + "emb.weight");
            long[] shape = tv.info().shape();
            if (shape.length != 2) {
                throw new IllegalArgumentException("Expected 2D tensor for " + pfx + "emb.weight");
            }
            embRows = Math.toIntExact(shape[0]);
            embDim = Math.toIntExact(shape[1]);
            embWeight = Q8Matrix.quantizeFromTensor(tv, embRows, embDim);
        } else {
            TensorView vh = requireTensor(sf, pfx + "emb_head.weight");
            TensorView vt = requireTensor(sf, pfx + "emb_tail.weight");
            TensorView vp = requireTensor(sf, pfx + "emb_tail_proj.weight");
            long[] sh = vh.info().shape();
            long[] st = vt.info().shape();
            long[] sp = vp.info().shape();
            if (sh.length != 2 || st.length != 2 || sp.length != 2
                    || sh[1] != dModel || sp[0] != dModel || sp[1] != st[1]) {
                throw new IllegalArgumentException("Invalid 2-band adaptive embedding shapes under " + pfx);
            }
            embCutoff = Math.toIntExact(sh[0]);
            int nTail = Math.toIntExact(st[0]);
            tailDim = Math.toIntExact(st[1]);
            embRows = embCutoff + nTail;
            embDim = dModel;
            embHead = Q8Matrix.quantizeFromTensor(vh, embCutoff, dModel);
            embTail = Q8Matrix.quantizeFromTensor(vt, nTail, tailDim);
            // emb_tail_proj is tiny ([dModel, tailDim], e.g. 512x64 = 128 KB on nano).
            float[] projArr = vp.copyToFloatArray();
            embTailProj = Q8Matrix.quantizeFromFloat(projArr, dModel, tailDim);
            float[] projT = new float[tailDim * dModel];
            for (int d = 0; d < dModel; d++) {
                int pOff = d * tailDim;
                for (int k = 0; k < tailDim; k++) {
                    projT[k * dModel + d] = projArr[pOff + k];
                }
            }
            embTailProjT = Q8Matrix.quantizeFromFloat(projT, tailDim, dModel);
        }

        // Optional factorized embedding input/output projection when embDim != dModel.
        Q8Matrix embProjIn = null;
        Q8Matrix embProjOut = null;
        if (embDim != dModel) {
            float[] inArr = loadFloatMatrix(sf, pfx + "emb_proj.weight", dModel, embDim);
            embProjIn = Q8Matrix.quantizeFromFloat(inArr, dModel, embDim);
            float[] outArr = new float[embDim * dModel];
            for (int d = 0; d < dModel; d++) {
                for (int e = 0; e < embDim; e++) {
                    outArr[e * dModel + d] = inArr[d * embDim + e];
                }
            }
            embProjOut = Q8Matrix.quantizeFromFloat(outArr, embDim, dModel);
        }

        float[] normWeight = requireTensor(sf, pfx + "norm.weight").copyToFloatArray();
        float[] normBias = useRmsNorm ? null : requireTensor(sf, pfx + "norm.bias").copyToFloatArray();

        boolean isDecoupled = sf.hasTensor(pfx + "attns.0.qkv.weight");
        int[] attnMap = cfg.attnMap();
        int[] ffnMap = cfg.ffnMap();
        int[] layerMap = cfg.layerMap();
        int[] uniqueFfnDims = cfg.uniqueFfnDims();

        int numUniqueAttn = 0;
        int numUniqueFfn = 0;
        int numUniqueBlocks = 0;
        if (isDecoupled) {
            while (sf.hasTensor(pfx + "attns." + numUniqueAttn + ".qkv.weight")) {
                numUniqueAttn++;
            }
            String fProbe = isSwiGlu ? ".fc_gate.weight" : ".fc1.weight";
            while (sf.hasTensor(pfx + "ffns." + numUniqueFfn + fProbe)) {
                numUniqueFfn++;
            }
            if (numUniqueAttn <= 0 || numUniqueFfn <= 0) {
                throw new IllegalArgumentException("Decoupled CharLM missing attns.0 or ffns.0 under " + pfx);
            }
        } else {
            while (sf.hasTensor(pfx + "blocks." + numUniqueBlocks + ".qkv.weight")) {
                numUniqueBlocks++;
            }
        }

        // Deduplicate shared Q8Matrix instances (e.g. nano attn_map=[0,1,0,1,0,1] or recursive layer_map).
        Map<String, Q8Matrix> q8Cache = new HashMap<>();
        LayerWeights[] blocks = new LayerWeights[numLayers];
        for (int l = 0; l < numLayers; l++) {
            String stdPfx = pfx + "blocks." + l + ".";
            boolean isRecursive = !isDecoupled
                    && !sf.hasTensor(stdPfx + "ln1.weight")
                    && sf.hasTensor(pfx + "layers." + l + ".ln1.weight");

            String lnPfx = stdPfx;
            String attnPfx = stdPfx;
            String ffnPfx = stdPfx;
            int ffnIndex = l;
            if (isDecoupled) {
                int ai = (attnMap != null && l < attnMap.length) ? attnMap[l] : (l % numUniqueAttn);
                int fi = (ffnMap != null && l < ffnMap.length) ? ffnMap[l] : (l % numUniqueFfn);
                lnPfx = pfx + "layers." + l + ".";
                attnPfx = pfx + "attns." + ai + ".";
                ffnPfx = pfx + "ffns." + fi + ".";
                ffnIndex = fi;
            } else if (isRecursive) {
                if (numUniqueBlocks <= 0) {
                    throw new IllegalArgumentException("Recursive CharLM missing blocks.0.qkv.weight under " + pfx);
                }
                int bi = (layerMap != null && l < layerMap.length) ? layerMap[l] : (l % numUniqueBlocks);
                lnPfx = pfx + "layers." + l + ".";
                attnPfx = pfx + "blocks." + bi + ".";
                ffnPfx = attnPfx;
                ffnIndex = bi;
            }

            float[] ln1W = requireTensor(sf, lnPfx + "ln1.weight").copyToFloatArray();
            float[] ln2W = requireTensor(sf, lnPfx + "ln2.weight").copyToFloatArray();
            float[] ln1B = useRmsNorm ? null : requireTensor(sf, lnPfx + "ln1.bias").copyToFloatArray();
            float[] ln2B = useRmsNorm ? null : requireTensor(sf, lnPfx + "ln2.bias").copyToFloatArray();

            int ffnLayer = defaultFfn;
            String fKey = ffnPfx + (isSwiGlu ? "fc_gate.weight" : "fc1.weight");
            if (sf.hasTensor(fKey)) {
                long[] fShape = sf.tensor(fKey).info().shape();
                if (fShape.length == 2) {
                    ffnLayer = Math.toIntExact(fShape[0]);
                }
            } else if (uniqueFfnDims != null && ffnIndex < uniqueFfnDims.length) {
                ffnLayer = uniqueFfnDims[ffnIndex];
            }

            boolean checkLora = isRecursive || isDecoupled;
            Q8Matrix wQkv = loadMatrixQ8(sf, attnPfx + "qkv.weight", qkvOut, dModel,
                    checkLora ? lnPfx : null, "qkv", q8Cache);
            Q8Matrix wProj = loadMatrixQ8(sf, attnPfx + "proj.weight", dModel, dModel,
                    checkLora ? lnPfx : null, "proj", q8Cache);
            Q8Matrix wGate = null;
            Q8Matrix wFc1;
            Q8Matrix wFc2;
            if (isSwiGlu) {
                wGate = loadMatrixQ8(sf, ffnPfx + "fc_gate.weight", ffnLayer, dModel,
                        checkLora ? lnPfx : null, "fc_gate", q8Cache);
                wFc1 = loadMatrixQ8(sf, ffnPfx + "fc_up.weight", ffnLayer, dModel,
                        checkLora ? lnPfx : null, "fc_up", q8Cache);
                wFc2 = loadMatrixQ8(sf, ffnPfx + "fc_down.weight", dModel, ffnLayer,
                        checkLora ? lnPfx : null, "fc_down", q8Cache);
            } else {
                wFc1 = loadMatrixQ8(sf, ffnPfx + "fc1.weight", ffnLayer, dModel,
                        checkLora ? lnPfx : null, "fc1", q8Cache);
                wFc2 = loadMatrixQ8(sf, ffnPfx + "fc2.weight", dModel, ffnLayer,
                        checkLora ? lnPfx : null, "fc2", q8Cache);
            }

            blocks[l] = new LayerWeights(ln1W, ln1B, ln2W, ln2B, wQkv, wProj, wGate, wFc1, wFc2, ffnLayer);
        }

        return new CharLmWeights(
                pfx, dModel, numLayers, heads, kvHeads, embRows, embDim, outputVocabSize,
                useRmsNorm, isSwiGlu,
                embWeight, embHead, embTail, embTailProj, embTailProjT, embCutoff, tailDim,
                embProjIn, embProjOut, normWeight, normBias, blocks);
    }

    /**
     * Looks up a single token embedding row into {@code dst[dstOff .. dstOff + embDim)}, supporting
     * both standard tied embeddings and 2-band adaptive embeddings without full-table expansion.
     */
    public void lookupEmbeddingRow(int tok, float[] dst, int dstOff, float[] tailScratch, TensorOps ops) {
        if (embWeight != null) {
            embWeight.dequantizeRow(tok, dst, dstOff);
            return;
        }
        if (tok < embCutoff) {
            embHead.dequantizeRow(tok, dst, dstOff);
        } else {
            embTail.dequantizeRow(tok - embCutoff, tailScratch, 0);
            if (dstOff == 0 && dst.length == dModel) {
                ops.matvecQ8(embTailProj, tailScratch, dst);
            } else {
                float[] tmp = new float[dModel];
                ops.matvecQ8(embTailProj, tailScratch, tmp);
                System.arraycopy(tmp, 0, dst, dstOff, dModel);
            }
        }
    }

    /**
     * Returns the deduplicated weight memory footprint in bytes (using identity deduplication so
     * shared {@code attn_map}/{@code ffn_map}/{@code layer_map} matrices are counted only once).
     */
    public long estimatedWeightMemoryBytes() {
        Set<Q8Matrix> seenQ8 = Collections.newSetFromMap(new IdentityHashMap<>());
        Set<float[]> seenF32 = Collections.newSetFromMap(new IdentityHashMap<>());
        addQ8(seenQ8, embWeight);
        addQ8(seenQ8, embHead);
        addQ8(seenQ8, embTail);
        addQ8(seenQ8, embTailProj);
        addQ8(seenQ8, embTailProjT);
        addQ8(seenQ8, embProjIn);
        addQ8(seenQ8, embProjOut);
        addF32(seenF32, normWeight);
        addF32(seenF32, normBias);
        for (LayerWeights blk : blocks) {
            addF32(seenF32, blk.ln1Weight());
            addF32(seenF32, blk.ln1Bias());
            addF32(seenF32, blk.ln2Weight());
            addF32(seenF32, blk.ln2Bias());
            addQ8(seenQ8, blk.qkvWeight());
            addQ8(seenQ8, blk.projWeight());
            addQ8(seenQ8, blk.fcGateWeight());
            addQ8(seenQ8, blk.fc1Weight());
            addQ8(seenQ8, blk.fc2Weight());
        }
        long bytes = 0L;
        for (Q8Matrix m : seenQ8) {
            bytes += m.memoryBytes();
        }
        for (float[] arr : seenF32) {
            bytes += (long) arr.length * Float.BYTES;
        }
        return bytes;
    }

    private static void addQ8(Set<Q8Matrix> set, Q8Matrix m) {
        if (m != null) {
            set.add(m);
        }
    }

    private static void addF32(Set<float[]> set, float[] arr) {
        if (arr != null) {
            set.add(arr);
        }
    }

    private static TensorView requireTensor(SafeTensorsFile sf, String name) {
        if (!sf.hasTensor(name)) {
            throw new IllegalArgumentException("CharLM missing required tensor: " + name);
        }
        return sf.tensor(name);
    }

    private static float[] loadFloatMatrix(SafeTensorsFile sf, String name, int rows, int cols) {
        TensorView tv = requireTensor(sf, name);
        long[] shape = tv.info().shape();
        if (shape.length != 2 || shape[0] != rows || shape[1] != cols) {
            throw new IllegalArgumentException(
                    "Unexpected shape for tensor " + name + ": expected [" + rows + ", " + cols + "]");
        }
        return tv.copyToFloatArray();
    }

    private static Q8Matrix loadMatrixQ8(
            SafeTensorsFile sf,
            String name,
            int rows,
            int cols,
            String loraLayerPfx,
            String loraProjName,
            Map<String, Q8Matrix> cache) {
        boolean hasLora = loraLayerPfx != null && hasLoraPair(sf, loraLayerPfx, loraProjName);
        if (!hasLora) {
            Q8Matrix cached = cache.get(name);
            if (cached != null) {
                return cached;
            }
            TensorView tv = requireTensor(sf, name);
            long[] shape = tv.info().shape();
            if (shape.length != 2 || shape[0] != rows || shape[1] != cols) {
                throw new IllegalArgumentException(
                        "Unexpected shape for tensor " + name + ": expected [" + rows + ", " + cols + "]");
            }
            Q8Matrix q8 = Q8Matrix.quantizeFromTensor(tv, rows, cols);
            cache.put(name, q8);
            return q8;
        }
        float[] w = loadFloatMatrix(sf, name, rows, cols);
        applyOptionalLora(sf, loraLayerPfx, loraProjName, rows, cols, w);
        return Q8Matrix.quantizeFromFloat(w, rows, cols);
    }

    private static boolean hasLoraPair(SafeTensorsFile sf, String layerPfx, String projName) {
        boolean hasA = sf.hasTensor(layerPfx + projName + "_a.weight");
        boolean hasB = sf.hasTensor(layerPfx + projName + "_b.weight");
        if (hasA != hasB) {
            throw new IllegalArgumentException("Mismatched LoRA pair for " + layerPfx + projName);
        }
        return hasA;
    }

    private static void applyOptionalLora(
            SafeTensorsFile sf, String layerPfx, String projName, int rows, int cols, float[] w) {
        String aName = layerPfx + projName + "_a.weight";
        String bName = layerPfx + projName + "_b.weight";
        TensorView ta = sf.tensor(aName);
        TensorView tb = sf.tensor(bName);
        long[] sa = ta.info().shape();
        long[] sb = tb.info().shape();
        if (sa.length != 2 || sb.length != 2 || sa[1] != cols || sb[0] != rows || sa[0] != sb[1]) {
            throw new IllegalArgumentException("Invalid LoRA shape for " + layerPfx + projName);
        }
        int r = Math.toIntExact(sa[0]);
        float[] a = ta.copyToFloatArray();
        float[] b = tb.copyToFloatArray();
        for (int o = 0; o < rows; o++) {
            int wOff = o * cols;
            int bOff = o * r;
            for (int k = 0; k < r; k++) {
                float bk = b[bOff + k];
                int aOff = k * cols;
                for (int i = 0; i < cols; i++) {
                    w[wOff + i] += bk * a[aOff + i];
                }
            }
        }
    }

    public String prefix() {
        return prefix;
    }

    public int dModel() {
        return dModel;
    }

    public int layers() {
        return layers;
    }

    public int heads() {
        return heads;
    }

    public int kvHeads() {
        return kvHeads;
    }

    public int headDim() {
        return headDim;
    }

    public int embRows() {
        return embRows;
    }

    public int embDim() {
        return embDim;
    }

    public int outputVocabSize() {
        return outputVocabSize;
    }

    public boolean useRmsNorm() {
        return useRmsNorm;
    }

    public boolean isSwiGlu() {
        return swiGlu;
    }

    public float normEps() {
        return normEps;
    }

    public boolean isTwoBandEmbedding() {
        return embWeight == null;
    }

    public Q8Matrix embWeight() {
        return embWeight;
    }

    public Q8Matrix embHead() {
        return embHead;
    }

    public Q8Matrix embTail() {
        return embTail;
    }

    public Q8Matrix embTailProj() {
        return embTailProj;
    }

    public Q8Matrix embTailProjT() {
        return embTailProjT;
    }

    public int embCutoff() {
        return embCutoff;
    }

    public int tailDim() {
        return tailDim;
    }

    public Q8Matrix embProjIn() {
        return embProjIn;
    }

    public Q8Matrix embProjOut() {
        return embProjOut;
    }

    public float[] normWeight() {
        return normWeight;
    }

    public float[] normBias() {
        return normBias;
    }

    public LayerWeights[] blocks() {
        return blocks;
    }
}
