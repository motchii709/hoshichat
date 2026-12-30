package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.safetensors.HalfFloat;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorView;

import java.util.Objects;

/**
 * In-memory weights and precomputed RoPE tables for {@code zenz_hc4} inference.
 *
 * <p>Active projections, routers, embeddings, and RMSNorm weights are decoded to {@code float[]},
 * while the large Engram hash tables ({@code table2}, {@code table3}, {@code table4}) stay packed
 * as raw BF16 {@code short[]} values and are converted on O(1) row lookup.
 */
public final class ZenzWeights {
    public static final float ROPE_THETA = 10_000.0f;

    public static final class StreamRouterWeights {
        public final float[] weight; // [2 * numStreams, numStreams * hiddenSize]
        public final float[] bias;   // [2 * numStreams]

        public StreamRouterWeights(float[] weight, float[] bias) {
            this.weight = weight;
            this.bias = bias;
        }
    }

    public static final class DenseMlpWeights {
        public final float[] gateProj; // [intermediateSize, hiddenSize]
        public final float[] upProj;   // [intermediateSize, hiddenSize]
        public final float[] downProj; // [hiddenSize, intermediateSize]

        public DenseMlpWeights(float[] gateProj, float[] upProj, float[] downProj) {
            this.gateProj = gateProj;
            this.upProj = upProj;
            this.downProj = downProj;
        }
    }

    public static final class MoeLayerWeights {
        public final float[] routerWeight;     // [numLocalExperts, hiddenSize]
        public final DenseMlpWeights[] experts;

        public MoeLayerWeights(float[] routerWeight, DenseMlpWeights[] experts) {
            this.routerWeight = routerWeight;
            this.experts = experts;
        }
    }

    public static final class LayerWeights {
        public final StreamRouterWeights attnRouter;
        public final StreamRouterWeights ffnRouter;
        public final float[] inputLayernorm;
        public final float[] postAttentionLayernorm;
        public final float[] qProj; // [hiddenSize, hiddenSize]
        public final float[] kProj; // [kvHiddenSize, hiddenSize]
        public final float[] vProj; // [kvHiddenSize, hiddenSize]
        public final float[] oProj; // [hiddenSize, hiddenSize]
        public final DenseMlpWeights denseMlp;
        public final MoeLayerWeights moeMlp;

        public LayerWeights(
                StreamRouterWeights attnRouter,
                StreamRouterWeights ffnRouter,
                float[] inputLayernorm,
                float[] postAttentionLayernorm,
                float[] qProj,
                float[] kProj,
                float[] vProj,
                float[] oProj,
                DenseMlpWeights denseMlp,
                MoeLayerWeights moeMlp
        ) {
            this.attnRouter = attnRouter;
            this.ffnRouter = ffnRouter;
            this.inputLayernorm = inputLayernorm;
            this.postAttentionLayernorm = postAttentionLayernorm;
            this.qProj = qProj;
            this.kProj = kProj;
            this.vProj = vProj;
            this.oProj = oProj;
            this.denseMlp = denseMlp;
            this.moeMlp = moeMlp;
        }

        public boolean isMoe() {
            return moeMlp != null;
        }
    }

    private final ZenzConfig config;
    private final float[] embedTokens;
    private final short[] engramTable2;
    private final short[] engramTable3;
    private final short[] engramTable4;
    private final int engramDim2;
    private final int engramDim3;
    private final int engramDim4;
    private final int engramMemDim;
    private final int engramGateDim;
    private final float[] engramValue;
    private final float[] engramQuery;
    private final float[] engramKey;
    private final LayerWeights[] layers;
    private final float[] finalNorm;
    private final float[] ropeCos;
    private final float[] ropeSin;

    private ZenzWeights(
            ZenzConfig config,
            float[] embedTokens,
            short[] engramTable2,
            short[] engramTable3,
            short[] engramTable4,
            int engramDim2,
            int engramDim3,
            int engramDim4,
            int engramGateDim,
            float[] engramValue,
            float[] engramQuery,
            float[] engramKey,
            LayerWeights[] layers,
            float[] finalNorm,
            float[] ropeCos,
            float[] ropeSin
    ) {
        this.config = config;
        this.embedTokens = embedTokens;
        this.engramTable2 = engramTable2;
        this.engramTable3 = engramTable3;
        this.engramTable4 = engramTable4;
        this.engramDim2 = engramDim2;
        this.engramDim3 = engramDim3;
        this.engramDim4 = engramDim4;
        this.engramMemDim = engramDim2 + engramDim3 + engramDim4;
        this.engramGateDim = engramGateDim;
        this.engramValue = engramValue;
        this.engramQuery = engramQuery;
        this.engramKey = engramKey;
        this.layers = layers;
        this.finalNorm = finalNorm;
        this.ropeCos = ropeCos;
        this.ropeSin = ropeSin;
    }

    public static ZenzWeights load(ZenzModelBundle bundle) {
        Objects.requireNonNull(bundle, "bundle");
        return load(bundle.weights(), bundle.config());
    }

    public static ZenzWeights load(SafeTensorsFile st, ZenzConfig config) {
        Objects.requireNonNull(st, "st");
        Objects.requireNonNull(config, "config");

        int headDim = config.headDim();
        int halfHeadDim = headDim / 2;

        float[] embedTokens = loadFloats(st, "embed_tokens.weight");

        short[] table2 = loadBf16Shorts(st, "engram.table2");
        short[] table3 = loadBf16Shorts(st, "engram.table3");
        short[] table4 = loadBf16Shorts(st, "engram.table4");
        float[] engramValue = loadFloats(st, "engram.value");
        float[] engramQuery = loadFloats(st, "engram.query");
        float[] engramKey = loadFloats(st, "engram.key");

        LayerWeights[] layers = new LayerWeights[config.numHiddenLayers()];
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            String prefix = "layers." + i + ".";
            StreamRouterWeights attnRouter = new StreamRouterWeights(
                    loadFloats(st, prefix + "attn.router.weight"),
                    loadFloats(st, prefix + "attn.router.bias")
            );
            StreamRouterWeights ffnRouter = new StreamRouterWeights(
                    loadFloats(st, prefix + "ffn.router.weight"),
                    loadFloats(st, prefix + "ffn.router.bias")
            );
            float[] inputNorm = loadFloats(st, prefix + "input_layernorm.weight");
            float[] postAttnNorm = loadFloats(st, prefix + "post_attention_layernorm.weight");
            float[] qProj = loadFloats(st, prefix + "self_attn.q_proj.weight");
            float[] kProj = loadFloats(st, prefix + "self_attn.k_proj.weight");
            float[] vProj = loadFloats(st, prefix + "self_attn.v_proj.weight");
            float[] oProj = loadFloats(st, prefix + "self_attn.o_proj.weight");

            DenseMlpWeights denseMlp = null;
            MoeLayerWeights moeMlp = null;
            if (config.isMoeLayer(i)) {
                float[] routerWeight = loadFloats(st, prefix + "mlp.router.weight");
                DenseMlpWeights[] experts = new DenseMlpWeights[config.numLocalExperts()];
                for (int e = 0; e < config.numLocalExperts(); e++) {
                    String expertPrefix = prefix + "mlp.experts." + e + ".";
                    experts[e] = new DenseMlpWeights(
                            loadFloats(st, expertPrefix + "gate_proj.weight"),
                            loadFloats(st, expertPrefix + "up_proj.weight"),
                            loadFloats(st, expertPrefix + "down_proj.weight")
                    );
                }
                moeMlp = new MoeLayerWeights(routerWeight, experts);
            } else {
                denseMlp = new DenseMlpWeights(
                        loadFloats(st, prefix + "mlp.gate_proj.weight"),
                        loadFloats(st, prefix + "mlp.up_proj.weight"),
                        loadFloats(st, prefix + "mlp.down_proj.weight")
                );
            }

            layers[i] = new LayerWeights(
                    attnRouter,
                    ffnRouter,
                    inputNorm,
                    postAttnNorm,
                    qProj,
                    kProj,
                    vProj,
                    oProj,
                    denseMlp,
                    moeMlp
            );
        }

        float[] finalNorm = loadFloats(st, "norm.weight");

        int maxPos = config.maxPositionEmbeddings();
        float[] ropeCos = new float[maxPos * halfHeadDim];
        float[] ropeSin = new float[maxPos * halfHeadDim];
        precomputeRope(maxPos, headDim, ropeCos, ropeSin);

        return new ZenzWeights(
                config,
                embedTokens,
                table2,
                table3,
                table4,
                headDim,
                halfHeadDim,
                halfHeadDim,
                headDim,
                engramValue,
                engramQuery,
                engramKey,
                layers,
                finalNorm,
                ropeCos,
                ropeSin
        );
    }

    /**
     * Looks up the 3 Engram rows and concatenates them into {@code outMemory[0..engramMemDim)}.
     */
    public void lookupEngramMemory(int slot2, int slot3, int slot4, float[] outMemory) {
        int off2 = slot2 * engramDim2;
        for (int i = 0; i < engramDim2; i++) {
            outMemory[i] = HalfFloat.bf16ToFloat(engramTable2[off2 + i]);
        }
        int off3 = slot3 * engramDim3;
        int dst3 = engramDim2;
        for (int i = 0; i < engramDim3; i++) {
            outMemory[dst3 + i] = HalfFloat.bf16ToFloat(engramTable3[off3 + i]);
        }
        int off4 = slot4 * engramDim4;
        int dst4 = engramDim2 + engramDim3;
        for (int i = 0; i < engramDim4; i++) {
            outMemory[dst4 + i] = HalfFloat.bf16ToFloat(engramTable4[off4 + i]);
        }
    }

    public ZenzConfig config() {
        return config;
    }

    public float[] embedTokens() {
        return embedTokens;
    }

    public int engramMemDim() {
        return engramMemDim;
    }

    public int engramGateDim() {
        return engramGateDim;
    }

    public float[] engramValue() {
        return engramValue;
    }

    public float[] engramQuery() {
        return engramQuery;
    }

    public float[] engramKey() {
        return engramKey;
    }

    public LayerWeights layer(int index) {
        return layers[index];
    }

    public float[] finalNorm() {
        return finalNorm;
    }

    public float[] ropeCos() {
        return ropeCos;
    }

    public float[] ropeSin() {
        return ropeSin;
    }

    private static float[] loadFloats(SafeTensorsFile st, String name) {
        TensorView view = st.tensor(name);
        return view.copyToFloatArray();
    }

    private static short[] loadBf16Shorts(SafeTensorsFile st, String name) {
        TensorView view = st.tensor(name);
        byte[] raw = view.copyToByteArray();
        int count = raw.length / 2;
        short[] shorts = new short[count];
        for (int i = 0; i < count; i++) {
            int lo = raw[i * 2] & 0xFF;
            int hi = raw[i * 2 + 1] & 0xFF;
            shorts[i] = (short) ((hi << 8) | lo);
        }
        return shorts;
    }

    private static void precomputeRope(int maxPos, int headDim, float[] cosOut, float[] sinOut) {
        int half = headDim / 2;
        double[] omega = new double[half];
        for (int i = 0; i < half; i++) {
            omega[i] = Math.pow(ROPE_THETA, -(2.0 * i) / headDim);
        }
        for (int pos = 0; pos < maxPos; pos++) {
            int rowOff = pos * half;
            for (int i = 0; i < half; i++) {
                double angle = pos * omega[i];
                cosOut[rowOff + i] = (float) Math.cos(angle);
                sinOut[rowOff + i] = (float) Math.sin(angle);
            }
        }
    }
}
