package io.github.motchii709.hoshichat.engine;

import com.sun.management.ThreadMXBean;
import io.github.motchii709.hoshichat.engine.api.EngineManager;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConversionEngine;
import io.github.motchii709.hoshichat.engine.zenz.ZenzConversionEngine;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class ProductionChatBenchmarkTest {
    private static final List<String> INPUTS = List.of(
            "minecrafthatanosii", "forgedemodwoireru", "sharesite", "makesaseta", "makesimasu",
            "Googlehakensaku", "CreateModtsukau", "Krapfentabetai", "Xyzzy",
            "configuredwoireru", "craterlibwotsukau", "sdlinkdehanasu", "modernuiwoireru",
            "mekanismnohatsudennki", "arsnouveaudetsukau", "appliedenergisticsdetsukau",
            "gregtechdehataraku", "pneumaticcraftwotsukau", "thebumblezonewoasobu",
            "immersiveengineeringwotsukau", "arigatougozaimasu", "ashitanotenki", "konnichiwa",
            "nihongowobenkyoushimasu"
    );
    private static final Map<String, String> ROMAJI = buildRomajiTable();
    private static final Function<String, String> ROMAJI_TO_HIRAGANA = ProductionChatBenchmarkTest::romajiToHiragana;
    private static final Map<String, String> USER_DICTIONARY = Map.of("yoroshiku", "よろしく");
    private static final Map<String, String> SERVER_DICTIONARY = Map.of("minecraft", "Minecraft");

    @Test
    void benchmarkProductionChatPathWithRuntimeModListsAndRealModels() throws Exception {
        String modelDir = System.getenv("HOSHICHAT_MODEL_DIR");
        Path modelRoot = Path.of(modelDir == null || modelDir.isBlank() ? "models" : modelDir);
        ThreadMXBean bean = threadBean();
        HoshiChatEngineService service = HoshiChatEngineService.get();
        Map<String, List<String>> modNames = loadModContexts();
        System.out.printf("[chat-bench][meta] models=%s contexts=%s inputs=%d repeats=5 oracle=runtime-modlist+Mitsume-english.dat+japanese-lexicon fallbackGoogle=true modelRoot=%s%n",
                List.of(ModelRegistry.MITSUME_NANO.modelId(), ModelRegistry.MITSUME_XSMALL.modelId(), ModelRegistry.ZENZ_V35_XSMALL.modelId()),
                modNames.keySet(), INPUTS.size(), modelRoot.toAbsolutePath());

        try {
            boolean started = false;
            for (ModelSpec spec : List.of(ModelRegistry.MITSUME_NANO, ModelRegistry.MITSUME_XSMALL, ModelRegistry.ZENZ_V35_XSMALL)) {
                long heapBefore = usedHeapAfterGc();
                long loadStart = System.nanoTime();
                service.setSettingsSupplier(() -> new HoshiChatEngineService.EngineSettings(
                        spec.familyId(), spec.modelId(), false, 0, 10_000L, true, modelRoot));
                HoshiChatEngineService.EngineActionResult loadResult;
                if (!started) {
                    service.start();
                    started = true;
                    loadResult = new HoshiChatEngineService.EngineActionResult(true, "started");
                } else {
                    loadResult = service.reload();
                }
                if (!loadResult.success()) {
                    throw new IllegalStateException("Could not load " + spec.modelId() + ": " + loadResult.message());
                }
                long loadNs = System.nanoTime() - loadStart;
                long retainedHeap = usedHeapAfterGc() - heapBefore;
                long weightBytes = activeWeightBytes(service);
                System.out.printf("[chat-bench][model] id=%s loadMs=%.3f weightMiB=%.2f retainedHeapDeltaMiB=%.2f fallbackGoogle=true status=%s%n",
                        spec.modelId(), loadNs / 1_000_000.0, mib(weightBytes), mib(retainedHeap), service.statusReport().replace('\n', '|'));

                for (Map.Entry<String, List<String>> context : modNames.entrySet()) {
                    long oracleAllocStart = bean.getThreadAllocatedBytes(Thread.currentThread().getId());
                    long oracleStart = System.nanoTime();
                    service.setLoadedModNames(context.getValue());
                    service.resolveEnglishOracle();
                    long oracleNs = System.nanoTime() - oracleStart;
                    long oracleAlloc = bean.getThreadAllocatedBytes(Thread.currentThread().getId()) - oracleAllocStart;
                    var englishOracle = service.resolveEnglishOracle();
                    var japaneseOracle = service.resolveJapaneseOracle();
                    System.out.printf("[chat-bench][oracle] model=%s context=%s entries=%d buildMs=%.3f callerAllocKiB=%.1f japaneseOracle=%s%n",
                            spec.modelId(), context.getKey(), context.getValue().size(), oracleNs / 1_000_000.0,
                            oracleAlloc / 1024.0, japaneseOracle != null);

                    for (String input : INPUTS) productionConvert(service, input);
                    for (String input : INPUTS) {
                        for (int repeat = 1; repeat <= 5; repeat++) {
                            long segmentAllocStart = bean.getThreadAllocatedBytes(Thread.currentThread().getId());
                            long segmentStart = System.nanoTime();
                            var segments = RomajiEnglishSegmenter.segment(input, USER_DICTIONARY, SERVER_DICTIONARY,
                                    englishOracle, japaneseOracle, ROMAJI_TO_HIRAGANA);
                            long segmentNs = System.nanoTime() - segmentStart;
                            long segmentAlloc = bean.getThreadAllocatedBytes(Thread.currentThread().getId()) - segmentAllocStart;

                            long allBefore = allThreadAllocatedBytes(bean);
                            long callerBefore = bean.getThreadAllocatedBytes(Thread.currentThread().getId());
                            long chatStart = System.nanoTime();
                            String output = productionConvert(service, input);
                            long chatNs = System.nanoTime() - chatStart;
                            long callerAlloc = bean.getThreadAllocatedBytes(Thread.currentThread().getId()) - callerBefore;
                            long allAlloc = Math.max(0L, allThreadAllocatedBytes(bean) - allBefore);
                            String fallback = segments.stream().anyMatch(segment -> !segment.isEnglish())
                                    ? Boolean.toString(lastFallbackUsed(service)) : "n/a";
                            System.out.printf("[chat-bench][sample] model=%s context=%s input=%s repeat=%d output=%s segments=%s segmentMs=%.3f segmentAllocKiB=%.1f chatMs=%.3f callerAllocKiB=%.1f allThreadsAllocKiB=%.1f fallbackUsed=%s%n",
                                    spec.modelId(), context.getKey(), input, repeat, output, segments,
                                    segmentNs / 1_000_000.0, segmentAlloc / 1024.0, chatNs / 1_000_000.0,
                                    callerAlloc / 1024.0, allAlloc / 1024.0, fallback);
                        }
                    }
                }
            }
        } finally {
            service.shutdown();
        }
    }

    private static String productionConvert(HoshiChatEngineService service, String input) {
        return service.convertRomajiSegmented(input, USER_DICTIONARY, SERVER_DICTIONARY, ROMAJI_TO_HIRAGANA,
                (hira, context) -> service.convertHiragana(hira, context, USER_DICTIONARY, SERVER_DICTIONARY));
    }

    private static long activeWeightBytes(HoshiChatEngineService service) throws ReflectiveOperationException {
        var managerField = HoshiChatEngineService.class.getDeclaredField("manager");
        managerField.setAccessible(true);
        EngineManager manager = (EngineManager) managerField.get(service);
        Object active = manager.activeEngine();
        if (active instanceof MitsumeConversionEngine mitsume) return mitsume.estimatedWeightMemoryBytes();
        if (active instanceof ZenzConversionEngine zenz) return zenz.weights().estimatedWeightMemoryBytes();
        throw new IllegalStateException("Unexpected active engine: " + active);
    }

    private static boolean lastFallbackUsed(HoshiChatEngineService service) throws ReflectiveOperationException {
        var field = HoshiChatEngineService.class.getDeclaredField("lastFallbackUsed");
        field.setAccessible(true);
        return ((java.util.concurrent.atomic.AtomicBoolean) field.get(service)).get();
    }

    private static Map<String, List<String>> loadModContexts() throws Exception {
        Map<String, List<String>> raw = new LinkedHashMap<>();
        try (var stream = ProductionChatBenchmarkTest.class.getResourceAsStream("/chat-benchmark-mods.tsv")) {
            if (stream == null) throw new IllegalStateException("Missing chat-benchmark-mods.tsv");
            try (var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.isBlank() || line.startsWith("#")) continue;
                    String[] fields = line.split("\\|", 3);
                    if (fields.length != 3) throw new IllegalStateException("Malformed ModList fixture: " + line);
                    List<String> names = raw.computeIfAbsent(fields[0], ignored -> new ArrayList<>());
                    names.add(fields[1]);
                    names.add(fields[2]);
                }
            }
        }
        List<String> uncommon = raw.get("uncommon");
        Map<String, List<String>> contexts = new LinkedHashMap<>();
        for (String loader : List.of("forge", "neo")) {
            List<String> combined = new ArrayList<>(raw.get(loader));
            combined.addAll(uncommon);
            contexts.put(loader + "+uncommon", List.copyOf(combined));
        }
        return contexts;
    }

    private static ThreadMXBean threadBean() {
        java.lang.management.ThreadMXBean bean = ManagementFactory.getThreadMXBean();
        if (!(bean instanceof ThreadMXBean allocated) || !allocated.isThreadAllocatedMemorySupported()) {
            throw new IllegalStateException("Thread allocation counters are unavailable");
        }
        if (!allocated.isThreadAllocatedMemoryEnabled()) allocated.setThreadAllocatedMemoryEnabled(true);
        return allocated;
    }

    private static long allThreadAllocatedBytes(ThreadMXBean bean) {
        long total = 0L;
        for (long id : bean.getAllThreadIds()) {
            long allocated = bean.getThreadAllocatedBytes(id);
            if (allocated > 0L) total += allocated;
        }
        return total;
    }

    private static long usedHeapAfterGc() {
        Runtime runtime = Runtime.getRuntime();
        for (int i = 0; i < 3; i++) { System.gc(); Thread.yield(); }
        return runtime.totalMemory() - runtime.freeMemory();
    }

    private static double mib(long bytes) { return bytes / (1024.0 * 1024.0); }

    private static String romajiToHiragana(String input) {
        StringBuilder out = new StringBuilder(input.length());
        for (int i = 0; i < input.length();) {
            if (input.charAt(i) == 'n' && i + 1 < input.length() && input.charAt(i + 1) == 'n') {
                out.append('ん');
                i += 2;
                continue;
            }
            if (input.charAt(i) == 'n') {
                out.append('ん');
                i++;
                continue;
            }
            if (i + 1 < input.length() && input.charAt(i) == input.charAt(i + 1)
                    && input.charAt(i) >= 'b' && input.charAt(i) <= 'z' && input.charAt(i) != 'n') {
                out.append('っ');
                i++;
                continue;
            }
            String matched = null;
            for (int length = Math.min(3, input.length() - i); length > 0; length--) {
                String token = input.substring(i, i + length);
                if (ROMAJI.containsKey(token)) { matched = token; break; }
            }
            if (matched == null) {
                out.append(input.charAt(i++));
            } else {
                out.append(ROMAJI.get(matched));
                i += matched.length();
            }
        }
        return out.toString();
    }

    private static Map<String, String> buildRomajiTable() {
        Map<String, String> map = new LinkedHashMap<>();
        String[] rows = {
                "a あ i い u う e え o お", "ka か ki き ku く ke け ko こ",
                "sa さ shi し su す se せ so そ", "ta た chi ち tsu つ te て to と",
                "na な ni に nu ぬ ne ね no の", "ha は hi ひ fu ふ he へ ho ほ",
                "ma ま mi み mu む me め mo も", "ya や yu ゆ yo よ",
                "ra ら ri り ru る re れ ro ろ", "wa わ wo を",
                "ga が gi ぎ gu ぐ ge げ go ご", "za ざ ji じ zu ず ze ぜ zo ぞ",
                "da だ de で do ど", "ba ば bi び bu ぶ be べ bo ぼ",
                "pa ぱ pi ぴ pu ぷ pe ぺ po ぽ", "kya きゃ kyu きゅ kyo きょ",
                "sha しゃ shu しゅ sho しょ", "cha ちゃ chu ちゅ cho ちょ",
                "nya にゃ nyu にゅ nyo にょ", "hya ひゃ hyu ひゅ hyo ひょ",
                "mya みゃ myu みゅ myo みょ", "rya りゃ ryu りゅ ryo りょ",
                "gya ぎゃ gyu ぎゅ gyo ぎょ", "ja じゃ ju じゅ jo じょ",
                "bya びゃ byu びゅ byo びょ", "pya ぴゃ pyu ぴゅ pyo ぴょ"
        };
        for (String row : rows) {
            String[] pairs = row.split(" ");
            for (int i = 0; i < pairs.length; i += 2) map.put(pairs[i], pairs[i + 1]);
        }
        return Map.copyOf(map);
    }
}
