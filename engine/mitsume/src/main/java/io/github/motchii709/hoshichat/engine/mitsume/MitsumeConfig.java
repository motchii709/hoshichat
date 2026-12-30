package io.github.motchii709.hoshichat.engine.mitsume;

import com.google.gson.Gson;
import com.google.gson.JsonParseException;
import com.google.gson.annotations.SerializedName;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;

/**
 * Gson model for {@code mitsume-v1} {@code config.json}, supporting all four model variants:
 * {@code nano} ({@code apex_v7_decoupled_fwd}, 2-band embedding, {@code exact_pruner_weight}),
 * {@code xsmall}/{@code small} ({@code shared_bidir}, {@code rev_bos}), and
 * {@code medium} (separate {@code lm.fwd} and {@code lm.rev}).
 */
public final class MitsumeConfig {
    private static final Gson GSON = new Gson();

    private final String model;
    private final PrunerConfig pruner;
    private final LmSection lm;

    public MitsumeConfig(String model, PrunerConfig pruner, LmSection lm) {
        this.model = model;
        this.pruner = pruner;
        this.lm = lm;
    }

    /** Reads and validates a {@code config.json} file from disk. */
    public static MitsumeConfig open(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        return parse(Files.readString(path, StandardCharsets.UTF_8));
    }

    /** Parses and validates a {@code config.json} string. */
    public static MitsumeConfig parse(String json) throws IOException {
        Objects.requireNonNull(json, "json");
        try {
            MitsumeConfig cfg = GSON.fromJson(json, MitsumeConfig.class);
            if (cfg == null) {
                throw new IOException("Empty mitsume config.json");
            }
            if (cfg.model == null || cfg.model.isBlank()) {
                throw new IOException("mitsume config.json missing required field \"model\"");
            }
            if (cfg.pruner == null) {
                throw new IOException("mitsume config.json missing required field \"pruner\"");
            }
            return cfg;
        } catch (JsonParseException e) {
            throw new IOException("Failed to parse mitsume config.json", e);
        }
    }

    public String model() {
        return model;
    }

    public PrunerConfig pruner() {
        return pruner;
    }

    public LmSection lm() {
        return lm;
    }

    /** Verified runtime pruning defaults matching {@code mitsume-core/src/prune.rs}. */
    public PruneConfig defaultPruneConfig() {
        return PruneConfig.defaults();
    }

    /** Decoupled-temperature DAG pruning parameters ({@code T_prune = 1.35f}, {@code minHomM = 1e-5f}). */
    public record PruneConfig(
            float temp,
            float tau,
            float maxRegret,
            int kHom,
            float minHomM,
            float maxEpc) {
        public static final float DEFAULT_TEMP = 1.35f;
        public static final float DEFAULT_TAU = 0.002f;
        public static final float DEFAULT_MAX_REGRET = 7.5f;
        public static final int DEFAULT_K_HOM = 6;
        public static final float DEFAULT_MIN_HOM_M = 1e-5f;
        public static final float DEFAULT_MAX_EPC = 2.25f;

        public static PruneConfig defaults() {
            return new PruneConfig(
                    DEFAULT_TEMP,
                    DEFAULT_TAU,
                    DEFAULT_MAX_REGRET,
                    DEFAULT_K_HOM,
                    DEFAULT_MIN_HOM_M,
                    DEFAULT_MAX_EPC);
        }
    }

    public static final class PrunerConfig {
        private int layers;
        private int heads;
        @SerializedName("d_model")
        private int dModel;
        private int rank;
        @SerializedName("max_tokens")
        private int maxTokens;
        private float[] bos;
        private float[] eos;
        private String source;
        private Integer step;
        @SerializedName("top_n")
        private Integer topN;
        private LatticeConfig lattice;
        @SerializedName("inter_layer")
        private Integer interLayer;
        @SerializedName("self_cond")
        private Boolean selfCond;
        @SerializedName("inter_bos")
        private float[] interBos;
        @SerializedName("inter_eos")
        private float[] interEos;
        @SerializedName("surface_buckets")
        private Integer surfaceBuckets;
        @SerializedName("surface_dim")
        private Integer surfaceDim;
        @SerializedName("word_hash")
        private long[][] wordHash;
        @SerializedName("word_emb")
        private String wordEmb;
        private PrunerHeadConfig head;
        private PrunerStyleConfig style;
        private PrunerHistoryConfig history;

        public int layers() {
            return layers;
        }

        public int heads() {
            return heads;
        }

        public int dModel() {
            return dModel;
        }

        public int rank() {
            return rank;
        }

        public int maxTokens() {
            return maxTokens;
        }

        public float[] bos() {
            return bos;
        }

        public float[] eos() {
            return eos;
        }

        public String source() {
            return source;
        }

        public Integer step() {
            return step;
        }

        public Integer topN() {
            return topN;
        }

        public LatticeConfig lattice() {
            return lattice;
        }

        public Integer interLayer() {
            return interLayer;
        }

        public boolean selfCond() {
            return Boolean.TRUE.equals(selfCond);
        }

        public float[] interBos() {
            return interBos;
        }

        public float[] interEos() {
            return interEos;
        }

        public Integer surfaceBuckets() {
            return surfaceBuckets;
        }

        public Integer surfaceDim() {
            return surfaceDim;
        }

        public long[][] wordHash() {
            return wordHash;
        }

        public String wordEmb() {
            return wordEmb;
        }

        public PrunerHeadConfig head() {
            return head;
        }

        public PrunerStyleConfig style() {
            return style;
        }

        public PrunerHistoryConfig history() {
            return history;
        }
    }

    public static final class LatticeConfig {
        @SerializedName("top_n")
        private int topN;
        @SerializedName("top_n_sudachi")
        private int topNSudachi;

        public int topN() {
            return topN;
        }

        public int topNSudachi() {
            return topNSudachi;
        }
    }

    public static final class PrunerHeadConfig {
        private String type;
        private int layers;
        private int heads;
        private int ffn;
        @SerializedName("per_char")
        private double perChar;
        @SerializedName("min_keep")
        private Integer minKeep;

        public String type() {
            return type;
        }

        public int layers() {
            return layers;
        }

        public int heads() {
            return heads;
        }

        public int ffn() {
            return ffn;
        }

        public double perChar() {
            return perChar;
        }

        public Integer minKeep() {
            return minKeep;
        }
    }

    public static final class PrunerStyleConfig {
        private float scale;
        private Integer axes;

        public float scale() {
            return scale;
        }

        public Integer axes() {
            return axes;
        }
    }

    public static final class PrunerHistoryConfig {
        private float scale;

        public float scale() {
            return scale;
        }
    }

    public static final class LmSection {
        private CharLmConfig shared;
        private CharLmConfig fwd;
        private CharLmConfig rev;

        public CharLmConfig shared() {
            return shared;
        }

        public CharLmConfig fwd() {
            return fwd;
        }

        public CharLmConfig rev() {
            return rev;
        }

        /** True for nano/xsmall/small where forward (or bidirectional) LM shares weights. */
        public boolean isShared() {
            return shared != null;
        }

        /** True for medium where forward and reverse CharLMs have separate weight sets. */
        public boolean isSplitFwdRev() {
            return fwd != null || rev != null;
        }
    }

    public static final class CharLmConfig {
        public static final String ARCH_APEX_V7_DECOUPLED_FWD = "apex_v7_decoupled_fwd";

        private String name;
        private String arch;
        private Integer step;
        @SerializedName("d_model")
        private int dModel;
        private int layers;
        private int heads;
        @SerializedName("kv_heads")
        private Integer kvHeads;
        private int ffn;
        @SerializedName("layer_map")
        private int[] layerMap;
        @SerializedName("attn_map")
        private int[] attnMap;
        @SerializedName("ffn_map")
        private int[] ffnMap;
        @SerializedName("unique_ffn_dims")
        private int[] uniqueFfnDims;
        @SerializedName("emb_cutoff")
        private Integer embCutoff;
        @SerializedName("tail_dim")
        private Integer tailDim;
        @SerializedName("vocab_size")
        private int vocabSize;
        @SerializedName("shared_bidir")
        private Boolean sharedBidir;
        private Boolean reverse;
        @SerializedName("rev_bos")
        private Integer revBos;
        @SerializedName("max_context")
        private int maxContext;
        @SerializedName("rev_max_context")
        private Integer revMaxContext;
        private Float weight;
        @SerializedName("rev_ctx_weight")
        private Float revCtxWeight;
        private Float gate;
        @SerializedName("crf_weight")
        private Float crfWeight;
        @SerializedName("exact_pruner_weight")
        private Float exactPrunerWeight;

        public String name() {
            return name;
        }

        public String arch() {
            return arch;
        }

        public Integer step() {
            return step;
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

        public Integer kvHeads() {
            return kvHeads;
        }

        public int ffn() {
            return ffn;
        }

        public int[] layerMap() {
            return layerMap;
        }

        public int[] attnMap() {
            return attnMap;
        }

        public int[] ffnMap() {
            return ffnMap;
        }

        public int[] uniqueFfnDims() {
            return uniqueFfnDims;
        }

        public Integer embCutoff() {
            return embCutoff;
        }

        public Integer tailDim() {
            return tailDim;
        }

        public int vocabSize() {
            return vocabSize;
        }

        /** Raw JSON {@code shared_bidir} flag (may be null on xsmall/small). */
        public Boolean sharedBidir() {
            return sharedBidir;
        }

        /**
         * Effective bidirectional-sharing mode: explicit {@code shared_bidir} when set, otherwise
         * inferred from the presence of {@code rev_bos} (true for xsmall/small, false for nano).
         */
        public boolean effectiveSharedBidir() {
            if (sharedBidir != null) {
                return sharedBidir;
            }
            return revBos != null;
        }

        public boolean isReverse() {
            return Boolean.TRUE.equals(reverse);
        }

        public boolean isDecoupledApexFwd() {
            return ARCH_APEX_V7_DECOUPLED_FWD.equals(arch);
        }

        public boolean isTwoBandEmbedding() {
            return embCutoff != null && tailDim != null;
        }

        public Integer revBos() {
            return revBos;
        }

        public int maxContext() {
            return maxContext;
        }

        public Integer revMaxContext() {
            return revMaxContext;
        }

        public Float weight() {
            return weight;
        }

        public Float revCtxWeight() {
            return revCtxWeight;
        }

        public Float gate() {
            return gate;
        }

        public Float crfWeight() {
            return crfWeight;
        }

        public Float exactPrunerWeight() {
            return exactPrunerWeight;
        }
    }
}
