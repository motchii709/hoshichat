package io.github.motchii709.hoshichat.engine.mitsume.lm;

import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorView;

import java.util.Objects;

/**
 * Loaded weights for a single {@code mitsume-v1} CharLM ({@code lm.shared.}, {@code lm.fwd.}, or
 * {@code lm.rev.}).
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

    /** Weights for one resolved Transformer layer (after applying {@code attn_map}/{@code ffn_map}/{@code layer_map}). */
    public record LayerWeights(
            float[] ln1Weight,
            float[] ln1Bias,
            float[] ln2Weight,
            float[] ln2Bias,
            float[] qkvWeight,
            float[] projWeight,
            float[] fcGateWeight,
            float[] fc1Weight,
            float[] fc2Weight,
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
    private final float[] embWeight;     // [embRows, embDim] row-major
    private final float[] embProjIn;     // [dModel, embDim] or null when embDim == dModel
    private final float[] embProjOut;    // [embDim, dModel] or null when embDim == dModel
    private final float[] normWeight;    // [dModel]
    private final float[] normBias;      // [dModel] or null for RMSNorm
    private final LayerWeights[] blocks;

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
        this.embWeight = Objects.requireNonNull(embWeight, "embWeight");
        this.embProjIn = embProjIn;
        this.embProjOut = embProjOut;
        this.normWeight = Objects.requireNonNull(normWeight, "normWeight");
        this.normBias = normBias;
        this.blocks = Objects.requireNonNull(blocks, "blocks");
    }

    /**
     * Loads a CharLM weight set from {@code sf} under {@code prefix} (e.g. {@code "lm.shared."},
     * {@code "lm.fwd."}, or {@code "lm.rev."}).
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

        // Embeddings: standard tied emb.weight OR 2-band adaptive (emb_head + emb_tail + emb_tail_proj).
        float[] embWeight;
        int embRows;
        int embDim;
        if (sf.hasTensor(pfx + "emb.weight")) {
            TensorView tv = sf.tensor(pfx + "emb.weight");
            long[] shape = tv.info().shape();
            if (shape.length != 2) {
                throw new IllegalArgumentException("Expected 2D tensor for " + pfx + "emb.weight");
            }
            embRows = Math.toIntExact(shape[0]);
            embDim = Math.toIntExact(shape[1]);
            embWeight = tv.copyToFloatArray();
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
            int cutoff = Math.toIntExact(sh[0]);
            int nTail = Math.toIntExact(st[0]);
            int tailDim = Math.toIntExact(st[1]);
            float[] headArr = vh.copyToFloatArray();
            float[] tailArr = vt.copyToFloatArray();
            float[] projArr = vp.copyToFloatArray(); // [dModel, tailDim]
            embRows = cutoff + nTail;
            embDim = dModel;
            embWeight = new float[embRows * dModel];
            System.arraycopy(headArr, 0, embWeight, 0, headArr.length);
            for (int r = 0; r < nTail; r++) {
                int tOff = r * tailDim;
                int outOff = (cutoff + r) * dModel;
                for (int d = 0; d < dModel; d++) {
                    int pOff = d * tailDim;
                    double acc = 0.0;
                    for (int k = 0; k < tailDim; k++) {
                        acc += (double) tailArr[tOff + k] * (double) projArr[pOff + k];
                    }
                    embWeight[outOff + d] = (float) acc;
                }
            }
        }

        // Optional factorized embedding input/output projection when embDim != dModel.
        float[] embProjIn = null;
        float[] embProjOut = null;
        if (embDim != dModel) {
            embProjIn = loadMatrix(sf, pfx + "emb_proj.weight", dModel, embDim);
            embProjOut = new float[embDim * dModel];
            for (int d = 0; d < dModel; d++) {
                for (int e = 0; e < embDim; e++) {
                    embProjOut[e * dModel + d] = embProjIn[d * embDim + e];
                }
            }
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

            float[] wQkv = loadMatrix(sf, attnPfx + "qkv.weight", qkvOut, dModel);
            float[] wProj = loadMatrix(sf, attnPfx + "proj.weight", dModel, dModel);
            float[] wGate = null;
            float[] wFc1;
            float[] wFc2;
            if (isSwiGlu) {
                wGate = loadMatrix(sf, ffnPfx + "fc_gate.weight", ffnLayer, dModel);
                wFc1 = loadMatrix(sf, ffnPfx + "fc_up.weight", ffnLayer, dModel);
                wFc2 = loadMatrix(sf, ffnPfx + "fc_down.weight", dModel, ffnLayer);
            } else {
                wFc1 = loadMatrix(sf, ffnPfx + "fc1.weight", ffnLayer, dModel);
                wFc2 = loadMatrix(sf, ffnPfx + "fc2.weight", dModel, ffnLayer);
            }

            if (isRecursive || isDecoupled) {
                applyOptionalLora(sf, lnPfx, "qkv", qkvOut, dModel, wQkv);
                applyOptionalLora(sf, lnPfx, "proj", dModel, dModel, wProj);
                if (isSwiGlu) {
                    applyOptionalLora(sf, lnPfx, "fc_gate", ffnLayer, dModel, wGate);
                    applyOptionalLora(sf, lnPfx, "fc_up", ffnLayer, dModel, wFc1);
                    applyOptionalLora(sf, lnPfx, "fc_down", dModel, ffnLayer, wFc2);
                } else {
                    applyOptionalLora(sf, lnPfx, "fc1", ffnLayer, dModel, wFc1);
                    applyOptionalLora(sf, lnPfx, "fc2", dModel, ffnLayer, wFc2);
                }
            }

            blocks[l] = new LayerWeights(ln1W, ln1B, ln2W, ln2B, wQkv, wProj, wGate, wFc1, wFc2, ffnLayer);
        }

        return new CharLmWeights(
                pfx, dModel, numLayers, heads, kvHeads, embRows, embDim, outputVocabSize,
                useRmsNorm, isSwiGlu, embWeight, embProjIn, embProjOut, normWeight, normBias, blocks);
    }

    private static TensorView requireTensor(SafeTensorsFile sf, String name) {
        if (!sf.hasTensor(name)) {
            throw new IllegalArgumentException("CharLM missing required tensor: " + name);
        }
        return sf.tensor(name);
    }

    private static float[] loadMatrix(SafeTensorsFile sf, String name, int rows, int cols) {
        TensorView tv = requireTensor(sf, name);
        long[] shape = tv.info().shape();
        if (shape.length != 2 || shape[0] != rows || shape[1] != cols) {
            throw new IllegalArgumentException(
                    "Unexpected shape for tensor " + name + ": expected [" + rows + ", " + cols + "]");
        }
        return tv.copyToFloatArray();
    }

    private static void applyOptionalLora(
            SafeTensorsFile sf, String layerPfx, String projName, int rows, int cols, float[] w) {
        String aName = layerPfx + projName + "_a.weight";
        String bName = layerPfx + projName + "_b.weight";
        boolean hasA = sf.hasTensor(aName);
        boolean hasB = sf.hasTensor(bName);
        if (!hasA && !hasB) {
            return;
        }
        if (!hasA || !hasB) {
            throw new IllegalArgumentException("Mismatched LoRA pair for " + layerPfx + projName);
        }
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

    public float[] embWeight() {
        return embWeight;
    }

    public float[] embProjIn() {
        return embProjIn;
    }

    public float[] embProjOut() {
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
