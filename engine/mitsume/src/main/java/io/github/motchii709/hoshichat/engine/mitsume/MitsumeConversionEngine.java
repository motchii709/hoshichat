package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ConversionCandidate;
import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.JapaneseWordOracle;
import io.github.motchii709.hoshichat.engine.mitsume.decode.ThreeTierConfig;
import io.github.motchii709.hoshichat.engine.mitsume.decode.ThreeTierFusionDecoder;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.LatticeBuilder;
import io.github.motchii709.hoshichat.engine.mitsume.lm.CharLmRunner;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
import io.github.motchii709.hoshichat.engine.mitsume.pruner.DagPruner;
import io.github.motchii709.hoshichat.engine.mitsume.pruner.MitsumePruner;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import io.github.motchii709.hoshichat.engine.safetensors.TensorOpsProvider;

import java.io.IOException;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Full Pure Java 17 {@link ConversionEngine} for {@code mitsume-v1} models
 * ({@code nano}, {@code xsmall}, {@code small}, {@code medium}).
 *
 * <p>Executes the complete pipeline:
 * {@link LatticeBuilder} -> {@link MitsumePruner} (2-pass Self-Conditioned + EdgeStack) ->
 * {@link DagPruner} (homophone-safe decoupled temperature {@code T_prune = 1.35}) ->
 * {@link ThreeTierFusionDecoder} + {@link CharLmRunner} (or CRF-only fallback when {@code lm == null}).
 *
 * <p>Thread-safe: serializes inference calls cleanly to keep memory bounded.
 */
public final class MitsumeConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "mitsume";

    private final MitsumeModelBundle bundle;
    private final MdictOverlay overlay;
    private final LatticeBuilder latticeBuilder;
    private final MitsumePruner pruner;
    private final CharLmRunner charLm;
    private final ThreeTierFusionDecoder decoder;
    private final MitsumeConfig.PruneConfig pruneConfig;
    private final EnglishWordOracle englishOracle;
    private final JapaneseWordOracle japaneseOracle;
    private final Object inferLock = new Object();
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public static MitsumeConversionEngine open(MitsumeModelBundle bundle) throws IOException {
        return open(bundle, new MdictOverlay(Objects.requireNonNull(bundle, "bundle").lexicon()), 0);
    }

    public static MitsumeConversionEngine open(MitsumeModelBundle bundle, int threads) throws IOException {
        return open(bundle, new MdictOverlay(Objects.requireNonNull(bundle, "bundle").lexicon()), threads);
    }

    public static MitsumeConversionEngine open(MitsumeModelBundle bundle, MdictOverlay overlay) throws IOException {
        return open(bundle, overlay, 0);
    }

    public static MitsumeConversionEngine open(
            MitsumeModelBundle bundle,
            MdictOverlay overlay,
            int threads) throws IOException {
        Objects.requireNonNull(bundle, "bundle");
        Objects.requireNonNull(overlay, "overlay");
        SafeTensorsFile st = bundle.safeTensors();
        if (st == null) {
            throw new IOException("SafeTensorsFile was already released for model: " + bundle.modelId());
        }
        final MitsumePruner pruner;
        final CharLmRunner charLm;
        try {
            pruner = MitsumePruner.load(st, bundle.config(), TensorOpsProvider.get(), threads);
            charLm = CharLmRunner.load(st, bundle.config(), bundle.vocab(), threads);
        } finally {
            // Weights are now resident in compact Q8Matrix arrays; release the mmap handle immediately.
            bundle.releaseSafeTensors();
        }
        LatticeBuilder latticeBuilder = new LatticeBuilder(bundle.lexicon(), overlay, bundle.english());
        ThreeTierConfig fusionConfig = ThreeTierConfig.fromConfig(bundle.config());
        ThreeTierFusionDecoder decoder = new ThreeTierFusionDecoder(charLm, bundle.vocab(), fusionConfig);
        MitsumeConfig.PruneConfig pruneConfig = bundle.config().defaultPruneConfig();
        return new MitsumeConversionEngine(bundle, overlay, latticeBuilder, pruner, charLm, decoder, pruneConfig);
    }

    public MitsumeConversionEngine(
            MitsumeModelBundle bundle,
            MdictOverlay overlay,
            LatticeBuilder latticeBuilder,
            MitsumePruner pruner,
            CharLmRunner charLm,
            ThreeTierFusionDecoder decoder,
            MitsumeConfig.PruneConfig pruneConfig) {
        this.bundle = Objects.requireNonNull(bundle, "bundle");
        this.overlay = Objects.requireNonNull(overlay, "overlay");
        this.latticeBuilder = Objects.requireNonNull(latticeBuilder, "latticeBuilder");
        this.pruner = Objects.requireNonNull(pruner, "pruner");
        this.charLm = charLm;
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.pruneConfig = pruneConfig != null ? pruneConfig : MitsumeConfig.PruneConfig.defaults();
        EnglishDatReader english = bundle.english();
        this.englishOracle = english != null ? new EnglishDatOracle(english) : null;
        MtsmDictReader lexicon = bundle.lexicon();
        this.japaneseOracle = lexicon != null ? new MtsmDictJapaneseOracle(lexicon) : null;
    }

    @Override
    public String engineId() {
        return ENGINE_ID;
    }

    @Override
    public String modelId() {
        return bundle.modelId();
    }

    @Override
    public boolean isReady() {
        return !closed.get() && !bundle.isClosed();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request");
        long startNanos = System.nanoTime();
        if (!isReady()) {
            return new ConversionResult(List.of(), 0L, ENGINE_ID, bundle.modelId(), true, "mitsume engine is closed");
        }
        String inputReading = request.readingHiragana();
        if (inputReading.isEmpty()) {
            return new ConversionResult(
                    List.of(new ConversionCandidate("", 0.0f)),
                    0L,
                    ENGINE_ID,
                    bundle.modelId(),
                    false,
                    "empty reading"
            );
        }

        long deadlineNanos = request.deadlineMs() > 0L
                ? startNanos + TimeUnit.MILLISECONDS.toNanos(request.deadlineMs())
                : 0L;

        synchronized (inferLock) {
            if (!isReady()) {
                return new ConversionResult(
                        List.of(), elapsedMs(startNanos), ENGINE_ID, bundle.modelId(), true, "mitsume engine is closed"
                );
            }

            // 1. Build lattice with dynamic user/server dictionaries injected directly.
            LatticeBuilder.LatticeBuildResult built = latticeBuilder.build(
                    inputReading,
                    request.userDict(),
                    request.serverDict()
            );
            String normalizedReading = built.reading();
            int readingLength = normalizedReading.codePointCount(0, normalizedReading.length());
            if (built.edges().length == 0 || readingLength == 0) {
                return new ConversionResult(
                        List.of(),
                        elapsedMs(startNanos),
                        ENGINE_ID,
                        bundle.modelId(),
                        true,
                        "empty lattice"
                );
            }
            if (isDeadlineExceeded(deadlineNanos)) {
                return deadlineResult(startNanos);
            }

            // 2. Score lattice edges with 2-pass Self-Conditioned Pruner + EdgeStack.
            PrunerScores scores = pruner.score(
                    bundle.vocab(),
                    request.leftContext(),
                    normalizedReading,
                    built.edges()
            );
            if (isDeadlineExceeded(deadlineNanos)) {
                return deadlineResult(startNanos);
            }

            // 3. Prune lattice to homophone-safe connected DAG (T_prune = 1.35, T_attn = 1.0).
            PrunedDag dag = DagPruner.prune(
                    normalizedReading,
                    readingLength,
                    built.edges(),
                    scores,
                    pruneConfig,
                    new int[0]
            );
            if (dag.edges().length == 0) {
                return new ConversionResult(
                        List.of(),
                        elapsedMs(startNanos),
                        ENGINE_ID,
                        bundle.modelId(),
                        true,
                        "empty pruned DAG"
                );
            }
            if (isDeadlineExceeded(deadlineNanos)) {
                return deadlineResult(startNanos);
            }

            // 4. Decode Top-K candidates via 3-Tier CharLM fusion (or CRF-only when lm == null).
            List<ConversionCandidate> candidates = decoder.decode(
                    dag,
                    request.leftContext(),
                    request.maxCandidates()
            );
            if (candidates.isEmpty()) {
                return new ConversionResult(
                        List.of(),
                        elapsedMs(startNanos),
                        ENGINE_ID,
                        bundle.modelId(),
                        true,
                        "no candidates decoded"
                );
            }

            String note = charLm != null ? "ok" : "ok (crf-only)";
            return new ConversionResult(
                    candidates,
                    elapsedMs(startNanos),
                    ENGINE_ID,
                    bundle.modelId(),
                    false,
                    note
            );
        }
    }

    public MitsumeModelBundle bundle() {
        return bundle;
    }

    public MdictOverlay overlay() {
        return overlay;
    }

    public boolean hasCharLm() {
        return charLm != null;
    }

    public boolean hasReverseCharLm() {
        return charLm != null && charLm.hasReverse();
    }

    public long estimatedWeightMemoryBytes() {
        return pruner.estimatedWeightMemoryBytes()
                + (charLm != null ? charLm.estimatedWeightMemoryBytes() : 0L);
    }

    @Override
    public Optional<EnglishWordOracle> englishWordOracle() {
        return Optional.ofNullable(englishOracle);
    }

    @Override
    public Optional<JapaneseWordOracle> japaneseWordOracle() {
        return Optional.ofNullable(japaneseOracle);
    }

    private final class MtsmDictJapaneseOracle implements JapaneseWordOracle {
        private final MtsmDictReader lexicon;

        private MtsmDictJapaneseOracle(MtsmDictReader lexicon) {
            this.lexicon = lexicon;
        }

        @Override
        public boolean containsReading(String hiragana) {
            if (hiragana == null || hiragana.isEmpty() || !isReady()) {
                return false;
            }
            try {
                return lexicon.lookupIndex(hiragana) >= 0;
            } catch (IllegalStateException e) {
                return false;
            }
        }

        @Override
        public int maxReadingLength() {
            int span = lexicon.maxSpan();
            return span > 0 ? span : 16;
        }
    }

    private static final class EnglishDatOracle implements EnglishWordOracle {
        private final EnglishDatReader english;

        private EnglishDatOracle(EnglishDatReader english) {
            this.english = english;
        }

        @Override
        public Optional<String> lookupCanonical(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return Optional.empty();
            }
            Optional<EnglishDatReader.WordEntry> entry = english.lookup(lowerWord);
            if (entry.isEmpty() || entry.get().surfaces().isEmpty()) {
                return Optional.empty();
            }
            return Optional.of(entry.get().surfaces().get(0));
        }

        @Override
        public double englishVsJapaneseScore(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return 0.0;
            }
            return english.typedScore(lowerWord);
        }

        @Override
        public int maxWordLength() {
            return english.maxLen() > 0 ? english.maxLen() : DEFAULT_MAX_WORD_LENGTH;
        }
    }

    private ConversionResult deadlineResult(long startNanos) {
        return new ConversionResult(
                List.of(),
                elapsedMs(startNanos),
                ENGINE_ID,
                bundle.modelId(),
                true,
                "mitsume inference deadline exceeded"
        );
    }

    private static boolean isDeadlineExceeded(long deadlineNanos) {
        return deadlineNanos != 0L && System.nanoTime() > deadlineNanos;
    }

    private static long elapsedMs(long startNanos) {
        return Math.max(0L, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos));
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            synchronized (inferLock) {
                overlay.close();
                bundle.close();
            }
        }
    }
}
