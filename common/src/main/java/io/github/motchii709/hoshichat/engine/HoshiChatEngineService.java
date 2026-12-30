package io.github.motchii709.hoshichat.engine;

import io.github.motchii709.hoshichat.Constants;
import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EngineManager;
import io.github.motchii709.hoshichat.engine.api.EngineOptions;
import io.github.motchii709.hoshichat.engine.api.EngineProvider;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.GoogleConversionEngine;
import io.github.motchii709.hoshichat.engine.api.JapaneseWordOracle;
import io.github.motchii709.hoshichat.engine.api.ModelDownloader;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import io.github.motchii709.hoshichat.engine.api.RomajiOnlyConversionEngine;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeEngineProvider;
import io.github.motchii709.hoshichat.engine.zenz.ZenzEngineProvider;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Shared lifecycle and conversion facade bridging Minecraft loaders to the Pure Java engine modules.
 */
public final class HoshiChatEngineService {
    public static final String ENGINE_GOOGLE = GoogleConversionEngine.ENGINE_ID;
    public static final String ENGINE_ROMAJI_ONLY = RomajiOnlyConversionEngine.ENGINE_ID;
    public static final String ENGINE_MITSUME = MitsumeEngineProvider.FAMILY_ID;
    public static final String ENGINE_ZENZ = ZenzEngineProvider.FAMILY_ID;

    public static final Set<String> VALID_ENGINES = Set.of(
            ENGINE_GOOGLE,
            ENGINE_MITSUME,
            ENGINE_ZENZ,
            ENGINE_ROMAJI_ONLY
    );

    private static final HoshiChatEngineService INSTANCE = new HoshiChatEngineService();

    private final Object lifecycleLock = new Object();
    private volatile Supplier<EngineSettings> settingsSupplier;
    private volatile EngineSettings currentSettings;
    private volatile EnglishWordOracle loadedModOracle;
    private volatile EngineManager manager;
    private volatile ExecutorService downloadExecutor;
    private final ModelDownloader downloader = new ModelDownloader();
    private final AtomicBoolean downloadInProgress = new AtomicBoolean(false);
    private final AtomicLong totalConversions = new AtomicLong(0L);
    private final AtomicLong lastLatencyMs = new AtomicLong(0L);
    private final AtomicReference<String> lastEngineUsed = new AtomicReference<>("none");
    private final AtomicBoolean lastFallbackUsed = new AtomicBoolean(false);
    private final AtomicReference<String> lastStatusNote = new AtomicReference<>("not initialized");

    private HoshiChatEngineService() {
    }

    public static HoshiChatEngineService get() {
        return INSTANCE;
    }

    public void setSettingsSupplier(Supplier<EngineSettings> supplier) {
        this.settingsSupplier = Objects.requireNonNull(supplier, "supplier");
    }

    public EngineSettings currentSettings() {
        EngineSettings settings = currentSettings;
        return settings != null ? settings : readSettings();
    }

    public void start() {
        synchronized (lifecycleLock) {
            EngineSettings settings = readSettings();
            ensureManagerLocked(settings);
            applySettingsLocked(settings);
        }
    }

    public EngineActionResult reload() {
        synchronized (lifecycleLock) {
            EngineSettings settings = readSettings();
            ensureManagerLocked(settings);
            return applySettingsLocked(settings);
        }
    }

    public EngineActionResult switchEngine(String engineIdRaw, String modelIdOrNull) {
        String engineId = normalizeEngineId(engineIdRaw);
        if (!VALID_ENGINES.contains(engineId)) {
            return new EngineActionResult(
                    false,
                    "不明なエンジン: " + engineIdRaw + " (利用可能: google, mitsume, zenz, romaji_only)"
            );
        }

        synchronized (lifecycleLock) {
            EngineSettings base = currentSettings != null ? currentSettings : readSettings();
            String nextModelId = (modelIdOrNull != null && !modelIdOrNull.isBlank())
                    ? modelIdOrNull.trim()
                    : base.neuralModelId();

            if (isNeuralEngine(engineId)) {
                Optional<ModelSpec> resolved = resolveModelForFamily(engineId, nextModelId);
                if (resolved.isEmpty()) {
                    return new EngineActionResult(
                            false,
                            "エンジン '" + engineId + "' に対応するモデルが見つかりません: " + nextModelId
                    );
                }
                nextModelId = resolved.get().modelId();
            }

            EngineSettings nextSettings = new EngineSettings(
                    engineId,
                    nextModelId,
                    base.autoDownload(),
                    base.threads(),
                    base.timeoutMs(),
                    base.fallbackToGoogle(),
                    base.modelRootDir()
            );
            ensureManagerLocked(nextSettings);
            return applySettingsLocked(nextSettings);
        }
    }

    public String convertHiragana(
            String hiragana,
            Map<String, String> userDict,
            Map<String, String> serverDict
    ) {
        return convertHiragana(hiragana, "", userDict, serverDict);
    }

    public String convertHiragana(
            String hiragana,
            String leftContext,
            Map<String, String> userDict,
            Map<String, String> serverDict
    ) {
        if (hiragana == null || hiragana.isEmpty()) {
            return "";
        }
        EngineManager activeManager = ensureStarted();
        EngineSettings settings = currentSettings;
        long timeoutMs = settings != null ? settings.timeoutMs() : EngineManager.DEFAULT_TIMEOUT_MS;

        ConversionRequest request = new ConversionRequest(
                hiragana,
                leftContext == null ? "" : leftContext,
                userDict,
                serverDict,
                timeoutMs,
                1
        );
        try {
            ConversionResult result = activeManager.convert(request);
            totalConversions.incrementAndGet();
            lastLatencyMs.set(result.latencyMs());
            lastEngineUsed.set(result.engineId());
            lastFallbackUsed.set(result.fallbackUsed());
            if (!result.note().isBlank()) {
                lastStatusNote.set(result.note());
            }
            return result.topText().orElse(hiragana);
        } catch (RuntimeException e) {
            Constants.LOGGER.error("HoshiChat engine conversion error", e);
            lastStatusNote.set("error: " + e.getMessage());
            return hiragana;
        }
    }

    public void setLoadedModNames(Collection<String> modNames) {
        if (modNames == null || modNames.isEmpty()) {
            this.loadedModOracle = null;
            return;
        }
        this.loadedModOracle = EnglishWordOracle.fromModNames(modNames);
    }

    public EnglishWordOracle resolveEnglishOracle() {
        EngineManager activeManager = manager;
        ConversionEngine active = activeManager != null ? activeManager.activeEngine() : null;
        EnglishWordOracle engineOracle = active != null ? active.englishWordOracle().orElse(null) : null;
        return EnglishWordOracle.composite(
                EnglishWordOracle.defaultMinecraftOracle(),
                loadedModOracle,
                engineOracle
        );
    }

    public JapaneseWordOracle resolveJapaneseOracle() {
        EngineManager activeManager = manager;
        ConversionEngine active = activeManager != null ? activeManager.activeEngine() : null;
        return active != null ? active.japaneseWordOracle().orElse(null) : null;
    }

    public String convertRomajiSegmented(
            String rawInput,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        if (rawInput == null || rawInput.isEmpty()) {
            return "";
        }
        ensureStarted();
        EnglishWordOracle oracle = resolveEnglishOracle();
        JapaneseWordOracle jaOracle = resolveJapaneseOracle();
        return RomajiEnglishSegmenter.convertSegmented(
                rawInput,
                "",
                userDict,
                serverDict,
                oracle,
                jaOracle,
                romajiToHiragana,
                hiraganaConverter
        );
    }

    public void benchAsync(String romaji, Function<String, String> romajiToHiragana, Consumer<String> feedback) {
        EngineManager activeManager = ensureStarted();
        EngineSettings settings = currentSettings();
        CompletableFuture.runAsync(() -> {
            try {
                EnglishWordOracle oracle = resolveEnglishOracle();
                JapaneseWordOracle jaOracle = resolveJapaneseOracle();
                List<RomajiEnglishSegmenter.Segment> segments = RomajiEnglishSegmenter.segment(
                        romaji, Map.of(), Map.of(), oracle, jaOracle, romajiToHiragana);
                StringBuilder segDesc = new StringBuilder();
                for (int i = 0; i < segments.size(); i++) {
                    if (i > 0) segDesc.append(" + ");
                    RomajiEnglishSegmenter.Segment seg = segments.get(i);
                    if (seg.isEnglish()) {
                        segDesc.append("§b").append(seg.text()).append("§7");
                    } else {
                        segDesc.append("§f").append(romajiToHiragana.apply(seg.text())).append("§7");
                    }
                }

                AtomicReference<ConversionResult> lastResult = new AtomicReference<>();
                long startNanos = System.nanoTime();
                String output = RomajiEnglishSegmenter.convertSegmented(
                        romaji,
                        "",
                        Map.of(),
                        Map.of(),
                        oracle,
                        jaOracle,
                        romajiToHiragana,
                        (hira, ctx) -> {
                            ConversionRequest request = new ConversionRequest(
                                    hira,
                                    ctx,
                                    Map.of(),
                                    Map.of(),
                                    settings.timeoutMs(),
                                    3
                            );
                            ConversionResult result = activeManager.convert(request);
                            lastResult.set(result);
                            return result.topText().orElse(hira);
                        }
                );
                long totalMs = Math.max(0L, (System.nanoTime() - startNanos) / 1_000_000L);

                ConversionResult last = lastResult.get();
                String engineId = last != null ? last.engineId() : "segmenter";
                String modelId = last != null ? last.modelId() : "inline";
                String fallbackLabel = (last != null && last.fallbackUsed()) ? "§eON§7" : "§aOFF§7";
                String noteSuffix = (last != null && !last.note().isBlank()) ? " (" + last.note() + ")" : "";
                String msg = "ベンチマーク結果:\n"
                        + "§7  入力: §f" + romaji + " §7→ " + segDesc + "\n"
                        + "§7  出力: §f" + output + "\n"
                        + "§7  エンジン: §f" + engineId + " (" + modelId + ")"
                        + " §7/ §f" + totalMs + "ms"
                        + " §7/ fallback=" + fallbackLabel + noteSuffix;
                feedback.accept(msg);
            } catch (RuntimeException e) {
                Constants.LOGGER.error("HoshiChat bench error", e);
                feedback.accept("§cベンチマーク失敗: " + e.getMessage());
            }
        });
    }

    public EngineActionResult downloadAsync(String modelId, Consumer<String> feedback) {
        Optional<ModelSpec> specOpt = ModelRegistry.findById(modelId);
        if (specOpt.isEmpty()) {
            return new EngineActionResult(false, "不明なモデルID: " + modelId + " (/hoshichat engine list で確認)");
        }
        ModelSpec spec = specOpt.get();
        if (!downloadInProgress.compareAndSet(false, true)) {
            return new EngineActionResult(false, "別のモデルをダウンロード中です。完了をお待ちください。");
        }

        EngineSettings settings;
        ExecutorService executor;
        synchronized (lifecycleLock) {
            settings = currentSettings != null ? currentSettings : readSettings();
            ensureDownloadExecutorLocked();
            executor = downloadExecutor;
        }
        Path modelRoot = settings.modelRootDir();

        if (ModelRegistry.isDownloaded(spec, modelRoot)) {
            downloadInProgress.set(false);
            return new EngineActionResult(true, "モデル '" + spec.modelId() + "' は既にダウンロード済みです。");
        }

        AtomicInteger lastPercentBucket = new AtomicInteger(-1);
        AtomicInteger lastFileIndex = new AtomicInteger(-1);

        executor.submit(() -> {
            try {
                feedback.accept("§aダウンロード開始: §f" + spec.modelId()
                        + " §7(" + formatMegabytes(spec.totalSizeBytes()) + ", " + spec.licenseId() + ")");
                downloader.downloadModel(spec, modelRoot, (id, relPath, downloaded, total, fileIdx, totalFiles) -> {
                    int fileNum = fileIdx + 1;
                    if (lastFileIndex.getAndSet(fileIdx) != fileIdx) {
                        feedback.accept("§7[" + fileNum + "/" + totalFiles + "] 取得中: §f" + relPath);
                        lastPercentBucket.set(-1);
                    }
                    if (total > 0L) {
                        int bucket = (int) ((downloaded * 100L / total) / 25L) * 25;
                        if (bucket >= 25 && bucket <= 100 && lastPercentBucket.getAndSet(bucket) != bucket) {
                            feedback.accept("§7  " + relPath + ": " + bucket + "% ("
                                    + formatMegabytes(downloaded) + " / " + formatMegabytes(total) + ")");
                        }
                    }
                });
                feedback.accept("§aダウンロード & SHA-256 検証完了: §f" + spec.modelId()
                        + " §7(/hoshichat engine set " + spec.familyId() + " " + spec.modelId() + " で切替)");
                Constants.LOGGER.info("Downloaded and verified model {} into {}", spec.modelId(), modelRoot);
            } catch (IOException | RuntimeException e) {
                Constants.LOGGER.error("Failed to download model {}", spec.modelId(), e);
                feedback.accept("§cダウンロード失敗 (" + spec.modelId() + "): " + e.getMessage());
            } finally {
                downloadInProgress.set(false);
            }
        });

        return new EngineActionResult(
                true,
                "モデル '" + spec.modelId() + "' のダウンロードをバックグラウンドで開始しました。"
        );
    }

    public String statusReport() {
        EngineManager activeManager = ensureStarted();
        EngineSettings settings = currentSettings;
        ConversionEngine active = activeManager.activeEngine();
        ConversionEngine fallback = activeManager.fallbackEngine();

        String activeDesc = active == null
                ? "none"
                : active.engineId() + " (" + active.modelId() + ", ready=" + active.isReady() + ")";
        String fallbackDesc = fallback == null
                ? "romaji_only (builtin)"
                : fallback.engineId() + " (" + fallback.modelId() + ")";

        StringBuilder sb = new StringBuilder();
        sb.append("エンジン状態:\n");
        sb.append("§7  設定: §f").append(settings.conversionEngine())
                .append(" §7(model=").append(settings.neuralModelId())
                .append(", timeout=").append(settings.timeoutMs()).append("ms")
                .append(", fallbackGoogle=").append(settings.fallbackToGoogle()).append(")\n");
        sb.append("§7  稼働中: §f").append(activeDesc).append('\n');
        sb.append("§7  フォールバック: §f").append(fallbackDesc).append('\n');
        sb.append("§7  モデル保存先: §f").append(settings.modelRootDir()).append('\n');
        sb.append("§7  変換回数: §f").append(totalConversions.get())
                .append(" §7(直近: ").append(lastEngineUsed.get())
                .append(", ").append(lastLatencyMs.get()).append("ms")
                .append(", fallback=").append(lastFallbackUsed.get()).append(")\n");
        sb.append("§7  状態メモ: §f").append(lastStatusNote.get());
        if (downloadInProgress.get()) {
            sb.append("\n§e  ※ バックグラウンドでモデルをダウンロード中");
        }
        return sb.toString();
    }

    public String listModelsReport() {
        EngineSettings settings = currentSettings != null ? currentSettings : readSettings();
        Path modelRoot = settings.modelRootDir();
        List<ModelSpec> models = ModelRegistry.all();
        StringBuilder sb = new StringBuilder("対応モデル一覧 (保存先: ").append(modelRoot).append("):\n");
        for (int i = 0; i < models.size(); i++) {
            ModelSpec spec = models.get(i);
            boolean downloaded = ModelRegistry.isDownloaded(spec, modelRoot);
            String badge = downloaded ? "§a[DL済]§r" : "§7[未取得]§r";
            sb.append("  ").append(badge).append(" §f").append(spec.modelId())
                    .append(" §7[").append(spec.familyId())
                    .append(", ").append(formatMegabytes(spec.totalSizeBytes()))
                    .append(", ").append(spec.licenseId()).append("]");
            if (i + 1 < models.size()) {
                sb.append('\n');
            }
        }
        return sb.toString();
    }

    public void shutdown() {
        synchronized (lifecycleLock) {
            if (manager != null) {
                Constants.LOGGER.info("Shutting down HoshiChat EngineManager");
                manager.close();
                manager = null;
            }
            if (downloadExecutor != null) {
                downloadExecutor.shutdownNow();
                downloadExecutor = null;
            }
            downloadInProgress.set(false);
            lastStatusNote.set("stopped");
        }
    }

    private EngineManager ensureStarted() {
        EngineManager existing = manager;
        if (existing != null && !existing.isClosed()) {
            return existing;
        }
        synchronized (lifecycleLock) {
            if (manager == null || manager.isClosed()) {
                EngineSettings settings = readSettings();
                ensureManagerLocked(settings);
                applySettingsLocked(settings);
            }
            return manager;
        }
    }

    private void ensureManagerLocked(EngineSettings settings) {
        if (manager != null && !manager.isClosed()) {
            return;
        }
        EngineManager created = new EngineManager(settings.threads(), settings.timeoutMs());
        // Register built-in providers explicitly in addition to ServiceLoader for mod classloader safety.
        created.registerProvider(new MitsumeEngineProvider());
        created.registerProvider(new ZenzEngineProvider());
        manager = created;
    }

    private void ensureDownloadExecutorLocked() {
        if (downloadExecutor == null || downloadExecutor.isShutdown()) {
            downloadExecutor = Executors.newSingleThreadExecutor(runnable -> {
                Thread t = new Thread(runnable, "hoshichat-download-1");
                t.setDaemon(true);
                return t;
            });
        }
    }

    private EngineActionResult applySettingsLocked(EngineSettings settings) {
        currentSettings = settings;
        ConversionEngine fallback = settings.fallbackToGoogle()
                ? new GoogleConversionEngine()
                : new RomajiOnlyConversionEngine();
        manager.setFallbackEngine(fallback);

        String requested = normalizeEngineId(settings.conversionEngine());
        if (!VALID_ENGINES.contains(requested)) {
            Constants.LOGGER.warn("Invalid conversion_engine '{}'; falling back to google", requested);
            requested = ENGINE_GOOGLE;
        }

        if (ENGINE_GOOGLE.equals(requested)) {
            manager.hotSwap(new GoogleConversionEngine());
            lastStatusNote.set("google active");
            return new EngineActionResult(true, "エンジンを §fgoogle§r に切り替えました。");
        }
        if (ENGINE_ROMAJI_ONLY.equals(requested)) {
            manager.hotSwap(new RomajiOnlyConversionEngine());
            lastStatusNote.set("romaji_only active");
            return new EngineActionResult(true, "エンジンを §fromaji_only§r に切り替えました。");
        }

        Optional<ModelSpec> specOpt = resolveModelForFamily(requested, settings.neuralModelId());
        if (specOpt.isEmpty()) {
            String note = "no model spec for " + requested + " (" + settings.neuralModelId() + ")";
            manager.hotSwap(fallbackEngineCopy(settings));
            lastStatusNote.set(note);
            Constants.LOGGER.warn("HoshiChat: {}", note);
            return new EngineActionResult(false, note);
        }
        ModelSpec spec = specOpt.get();

        if (!ModelRegistry.isDownloaded(spec, settings.modelRootDir())) {
            String msg = "モデル '" + spec.modelId() + "' が未ダウンロードです。/hoshichat engine download "
                    + spec.modelId() + " を実行してください。現在はフォールバックで動作します。";
            manager.hotSwap(fallbackEngineCopy(settings));
            lastStatusNote.set("model missing: " + spec.modelId() + " (fallback active)");
            Constants.LOGGER.warn("HoshiChat: {}", msg);
            return new EngineActionResult(true, msg);
        }

        Optional<EngineProvider> providerOpt = manager.findProvider(requested);
        if (providerOpt.isEmpty()) {
            String msg = "エンジンプロバイダ '" + requested + "' が見つかりません。";
            manager.hotSwap(fallbackEngineCopy(settings));
            lastStatusNote.set(msg);
            return new EngineActionResult(false, msg);
        }

        try {
            EngineOptions options = new EngineOptions(
                    settings.threads(),
                    settings.timeoutMs(),
                    settings.autoDownload(),
                    Map.of()
            );
            ConversionEngine loaded = providerOpt.get().load(spec, settings.modelRootDir(), options);
            manager.hotSwap(loaded);
            String msg = "エンジンを §f" + requested + " (" + spec.modelId() + ")§r に切り替えました。"
                    + " §7(Pure Java ニューラル推論有効)";
            lastStatusNote.set(requested + "/" + spec.modelId() + " active");
            Constants.LOGGER.info("Loaded {} neural engine {}", requested, spec.modelId());
            return new EngineActionResult(true, msg);
        } catch (IOException | RuntimeException e) {
            String note = "failed to load " + spec.modelId() + ": " + e.getMessage();
            manager.hotSwap(fallbackEngineCopy(settings));
            lastStatusNote.set(note);
            Constants.LOGGER.error("HoshiChat failed to load model {}", spec.modelId(), e);
            return new EngineActionResult(false, "モデル読込に失敗しました (" + spec.modelId() + "): " + e.getMessage());
        }
    }

    private ConversionEngine fallbackEngineCopy(EngineSettings settings) {
        return settings.fallbackToGoogle()
                ? new GoogleConversionEngine()
                : new RomajiOnlyConversionEngine();
    }

    private EngineSettings readSettings() {
        Supplier<EngineSettings> supplier = settingsSupplier;
        if (supplier != null) {
            return supplier.get();
        }
        return EngineSettings.defaults(Path.of("config", Constants.MODID, "models"));
    }

    private static Optional<ModelSpec> resolveModelForFamily(String familyId, String preferredModelId) {
        if (preferredModelId != null && !preferredModelId.isBlank()) {
            Optional<ModelSpec> byId = ModelRegistry.findById(preferredModelId.trim());
            if (byId.isPresent() && byId.get().familyId().equals(familyId)) {
                return byId;
            }
        }
        if (ENGINE_MITSUME.equals(familyId)) {
            return Optional.of(ModelRegistry.MITSUME_XSMALL);
        }
        if (ENGINE_ZENZ.equals(familyId)) {
            return Optional.of(ModelRegistry.ZENZ_V35_XSMALL);
        }
        return Optional.empty();
    }

    private static boolean isNeuralEngine(String engineId) {
        return ENGINE_MITSUME.equals(engineId) || ENGINE_ZENZ.equals(engineId);
    }

    private static String normalizeEngineId(String raw) {
        return raw == null ? "" : raw.trim().toLowerCase(Locale.ROOT);
    }

    private static String formatMegabytes(long bytes) {
        return String.format(Locale.ROOT, "%.1f MB", bytes / (1024.0 * 1024.0));
    }

    public record EngineSettings(
            String conversionEngine,
            String neuralModelId,
            boolean autoDownload,
            int threads,
            long timeoutMs,
            boolean fallbackToGoogle,
            Path modelRootDir
    ) {
        public EngineSettings {
            conversionEngine = conversionEngine == null || conversionEngine.isBlank()
                    ? ENGINE_GOOGLE
                    : conversionEngine.trim().toLowerCase(Locale.ROOT);
            neuralModelId = neuralModelId == null || neuralModelId.isBlank()
                    ? ModelRegistry.MITSUME_XSMALL.modelId()
                    : neuralModelId.trim();
            threads = Math.max(0, Math.min(16, threads));
            timeoutMs = Math.max(100L, Math.min(10_000L, timeoutMs));
            modelRootDir = Objects.requireNonNull(modelRootDir, "modelRootDir");
        }

        public static EngineSettings defaults(Path modelRootDir) {
            return new EngineSettings(
                    ENGINE_GOOGLE,
                    ModelRegistry.MITSUME_XSMALL.modelId(),
                    false,
                    0,
                    EngineManager.DEFAULT_TIMEOUT_MS,
                    true,
                    modelRootDir
            );
        }
    }

    public record EngineActionResult(boolean success, String message) {
    }
}
