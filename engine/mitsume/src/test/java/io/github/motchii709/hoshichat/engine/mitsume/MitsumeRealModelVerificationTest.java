package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EngineOptions;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.JapaneseWordOracle;
import io.github.motchii709.hoshichat.engine.api.ModelRegistry;
import io.github.motchii709.hoshichat.engine.api.ModelSpec;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end accuracy, memory, cold/warm latency, and English-mixed romaji verification
 * against real {@code mitsume-v1} weights on CI ({@code mitsume-v1-nano}, {@code mitsume-v1-xsmall}).
 */
@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class MitsumeRealModelVerificationTest {
    private record TestCase(String reading, List<String> expectedSubstrings) {
    }

    private static final List<TestCase> CASES = List.of(
            new TestCase("きょうとではたらく", List.of("京都")),
            new TestCase("きょうはいいてんきですね", List.of("天気")),
            new TestCase("にほんごへんかん", List.of("日本語", "変換")),
            new TestCase("まいんくらふとであそぶ", List.of()),
            new TestCase("あしたはあめがふるかもしれません", List.of("雨"))
    );

    private static final Map<String, String> ROMAJI_TABLE = buildRomajiTable();

    @Test
    void convertsRealJapaneseSentencesAndMixedRomajiWithNanoAndXSmall() throws Exception {
        Path modelRoot = resolveModelRoot();
        System.out.println("[mitsume-real] Model root: " + modelRoot.toAbsolutePath());

        MitsumeEngineProvider provider = new MitsumeEngineProvider();
        int verifiedCount = 0;

        for (ModelSpec spec : List.of(ModelRegistry.MITSUME_NANO, ModelRegistry.MITSUME_XSMALL)) {
            if (!ModelRegistry.isDownloaded(spec, modelRoot)) {
                System.out.println("[mitsume-real] Skipping " + spec.modelId() + " (not downloaded under " + modelRoot + ")");
                continue;
            }
            verifyModel(provider, spec, modelRoot);
            verifiedCount++;
        }

        assertTrue(verifiedCount >= 1,
                "Expected at least mitsume-v1-nano or mitsume-v1-xsmall to be downloaded under " + modelRoot);
    }

    private static void verifyModel(MitsumeEngineProvider provider, ModelSpec spec, Path modelRoot) throws IOException {
        long heapBefore = usedHeapBytesAfterGc();
        long loadStart = System.currentTimeMillis();
        try (ConversionEngine rawEngine = provider.load(spec, modelRoot, EngineOptions.defaults())) {
            long loadMs = System.currentTimeMillis() - loadStart;
            assertTrue(rawEngine instanceof MitsumeConversionEngine, "Expected MitsumeConversionEngine");
            MitsumeConversionEngine engine = (MitsumeConversionEngine) rawEngine;
            assertNull(engine.bundle().safeTensors(),
                    "SafeTensorsFile must be released immediately after Q8 weight loading");

            long heapAfter = usedHeapBytesAfterGc();
            long weightBytes = engine.estimatedWeightMemoryBytes();
            System.out.printf(
                    "[mitsume-real][%s] Loaded Q8 model in %d ms | estimatedWeightMemory=%.2f MiB | heapDelta=%.2f MiB | ready=%s%n",
                    spec.modelId(),
                    loadMs,
                    toMiB(weightBytes),
                    toMiB(heapAfter - heapBefore),
                    engine.isReady()
            );
            assertTrue(engine.isReady(), "Engine should be ready for " + spec.modelId());

            // Warmup conversion before measuring warm latencies.
            ConversionResult warmup = engine.convert(requestOf("こんにちは", ""));
            System.out.printf(
                    "[mitsume-real][%s] WARMUP 'こんにちは' -> '%s' (latency=%d ms, fallback=%s, note=%s)%n",
                    spec.modelId(),
                    warmup.topText().orElse(""),
                    warmup.latencyMs(),
                    warmup.fallbackUsed(),
                    warmup.note()
            );

            // Cold pass per sentence.
            long[] coldMs = new long[CASES.size()];
            for (int i = 0; i < CASES.size(); i++) {
                TestCase tc = CASES.get(i);
                ConversionResult cold = engine.convert(requestOf(tc.reading(), ""));
                coldMs[i] = cold.latencyMs();
                String text = cold.topText().orElse("");
                System.out.printf(
                        "[mitsume-real][%s] COLD '%s' -> '%s' (latency=%d ms, candidates=%d, fallback=%s, note=%s)%n",
                        spec.modelId(),
                        tc.reading(),
                        text,
                        cold.latencyMs(),
                        cold.candidates().size(),
                        cold.fallbackUsed(),
                        cold.note()
                );
                assertCaseMatches(spec, tc, cold);
            }

            // Warm pass per sentence.
            long warmSum = 0L;
            for (int i = 0; i < CASES.size(); i++) {
                TestCase tc = CASES.get(i);
                ConversionResult warm = engine.convert(requestOf(tc.reading(), ""));
                warmSum += warm.latencyMs();
                String text = warm.topText().orElse("");
                System.out.printf(
                        "[mitsume-real][%s] WARM '%s' -> '%s' (cold=%d ms, warm=%d ms, candidates=%d, fallback=%s, note=%s)%n",
                        spec.modelId(),
                        tc.reading(),
                        text,
                        coldMs[i],
                        warm.latencyMs(),
                        warm.candidates().size(),
                        warm.fallbackUsed(),
                        warm.note()
                );
                assertCaseMatches(spec, tc, warm);
            }
            System.out.printf("[mitsume-real][%s] Average warm latency: %.1f ms%n",
                    spec.modelId(), (double) warmSum / CASES.size());

            // English-mixed romaji segmentation verification (defaultMinecraftOracle takes priority for canonical casing).
            EnglishWordOracle oracle = EnglishWordOracle.composite(
                    EnglishWordOracle.defaultMinecraftOracle(),
                    engine.englishWordOracle().orElse(null)
            );
            JapaneseWordOracle japaneseOracle = engine.japaneseWordOracle().orElse(null);
            verifyMixedRomaji(engine, oracle, japaneseOracle, "minecrafthatanosii", List.of("Minecraft", "楽しい"));
            verifyMixedRomaji(engine, oracle, japaneseOracle, "forgedemodwoireru", List.of("Forge", "Mod"));
            verifyMixedRomaji(engine, oracle, japaneseOracle, "logindekinai", List.of("login", "できない"));
            verifyMixedRomaji(engine, oracle, japaneseOracle, "linuxdeugoku", List.of("Linux", "動く"));
            verifyMixedRomaji(engine, oracle, japaneseOracle, "sharesite", List.of("share", "して"));
            verifyMixedRomaji(engine, oracle, japaneseOracle, "Googlehakensaku", List.of("Google", "検索"));
            String urlOutput = verifyMixedRomaji(
                    engine, oracle, japaneseOracle,
                    "https://github.com/motchii709/hoshichat womite",
                    List.of("https://github.com/motchii709/hoshichat"));
            assertTrue(
                    urlOutput.contains("見て") || urlOutput.contains("みて"),
                    "[" + spec.modelId() + "] Expected '" + urlOutput + "' to contain '見て' or 'みて'"
            );
        }
    }

    private static String verifyMixedRomaji(
            MitsumeConversionEngine engine,
            EnglishWordOracle oracle,
            JapaneseWordOracle japaneseOracle,
            String rawRomaji,
            List<String> expectedSubstrings) {
        AtomicBoolean anyFallback = new AtomicBoolean(false);
        long startNanos = System.nanoTime();
        String output = RomajiEnglishSegmenter.convertSegmented(
                rawRomaji,
                "",
                Map.of(),
                Map.of(),
                oracle,
                japaneseOracle,
                MitsumeRealModelVerificationTest::simpleRomajiToHiragana,
                (hira, ctx) -> {
                    ConversionResult res = engine.convert(requestOf(hira, ctx));
                    if (res.fallbackUsed()) {
                        anyFallback.set(true);
                    }
                    return res.topText().orElse(hira);
                }
        );
        long latencyMs = Math.max(0L, (System.nanoTime() - startNanos) / 1_000_000L);
        System.out.printf(
                "[mitsume-real][%s] MIXED '%s' -> '%s' (latency=%d ms, fallback=%s)%n",
                engine.modelId(),
                rawRomaji,
                output,
                latencyMs,
                anyFallback.get()
        );
        assertFalse(anyFallback.get(), "Expected real inference for mixed romaji: " + rawRomaji);
        assertFalse(output.isBlank(), "Expected non-empty output for mixed romaji: " + rawRomaji);
        for (String expected : expectedSubstrings) {
            assertTrue(
                    output.contains(expected),
                    "[" + engine.modelId() + "] Expected '" + output + "' (from '" + rawRomaji
                            + "') to contain '" + expected + "'"
            );
        }
        return output;
    }

    private static void assertCaseMatches(ModelSpec spec, TestCase tc, ConversionResult result) {
        String text = result.topText().orElse("");
        assertEquals("mitsume", result.engineId());
        assertEquals(spec.modelId(), result.modelId());
        assertFalse(result.fallbackUsed(),
                "Expected real inference for " + spec.modelId() + ": " + tc.reading());
        assertFalse(text.isBlank(),
                "Expected non-empty output for " + spec.modelId() + ": " + tc.reading());
        for (String expected : tc.expectedSubstrings()) {
            assertTrue(
                    text.contains(expected),
                    "[" + spec.modelId() + "] Expected '" + text + "' (from '" + tc.reading()
                            + "') to contain '" + expected + "'"
            );
        }
    }

    private static ConversionRequest requestOf(String reading, String leftContext) {
        return new ConversionRequest(reading, leftContext, Map.of(), Map.of(), 30_000L, 3);
    }

    private static long usedHeapBytesAfterGc() {
        Runtime rt = Runtime.getRuntime();
        for (int i = 0; i < 3; i++) {
            System.gc();
            Thread.yield();
        }
        return rt.totalMemory() - rt.freeMemory();
    }

    private static double toMiB(long bytes) {
        return bytes / (1024.0 * 1024.0);
    }

    private static Path resolveModelRoot() {
        String env = System.getenv("HOSHICHAT_MODEL_DIR");
        return (env == null || env.isBlank()) ? Path.of("models") : Path.of(env);
    }

    static String simpleRomajiToHiragana(String romaji) {
        StringBuilder out = new StringBuilder(romaji.length());
        int i = 0;
        int n = romaji.length();
        while (i < n) {
            if (romaji.charAt(i) == 'n' && i + 1 < n && romaji.charAt(i + 1) == 'n') {
                out.append('ん');
                i += 2;
                continue;
            }
            if (i + 1 < n) {
                char c1 = romaji.charAt(i);
                char c2 = romaji.charAt(i + 1);
                if (c1 == c2 && isConsonant(c1) && c1 != 'n') {
                    out.append('っ');
                    i++;
                    continue;
                }
            }
            boolean matched = false;
            for (int len = Math.min(3, n - i); len >= 1; len--) {
                String sub = romaji.substring(i, i + len);
                String hira = ROMAJI_TABLE.get(sub);
                if (hira != null) {
                    out.append(hira);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                if (romaji.charAt(i) == 'n') {
                    out.append('ん');
                } else {
                    out.append(romaji.charAt(i));
                }
                i++;
            }
        }
        return out.toString();
    }

    private static boolean isConsonant(char c) {
        return c >= 'a' && c <= 'z' && "aeiou".indexOf(c) < 0;
    }

    private static Map<String, String> buildRomajiTable() {
        Map<String, String> m = new LinkedHashMap<>();
        String[] entries = {
                "a", "あ", "i", "い", "u", "う", "e", "え", "o", "お",
                "ka", "か", "ki", "き", "ku", "く", "ke", "け", "ko", "こ",
                "sa", "さ", "shi", "し", "si", "し", "su", "す", "se", "せ", "so", "そ",
                "ta", "た", "chi", "ち", "ti", "ち", "tsu", "つ", "tu", "つ", "te", "て", "to", "と",
                "na", "な", "ni", "に", "nu", "ぬ", "ne", "ね", "no", "の",
                "ha", "は", "hi", "ひ", "fu", "ふ", "hu", "ふ", "he", "へ", "ho", "ほ",
                "ma", "ま", "mi", "み", "mu", "む", "me", "め", "mo", "も",
                "ya", "や", "yu", "ゆ", "yo", "よ",
                "ra", "ら", "ri", "り", "ru", "る", "re", "れ", "ro", "ろ",
                "wa", "わ", "wo", "を",
                "ga", "が", "gi", "ぎ", "gu", "ぐ", "ge", "げ", "go", "ご",
                "za", "ざ", "ji", "じ", "zi", "じ", "zu", "ず", "ze", "ぜ", "zo", "ぞ",
                "da", "だ", "di", "ぢ", "du", "づ", "de", "で", "do", "ど",
                "ba", "ば", "bi", "び", "bu", "ぶ", "be", "べ", "bo", "ぼ",
                "pa", "ぱ", "pi", "ぴ", "pu", "ぷ", "pe", "ぺ", "po", "ぽ",
                "kya", "きゃ", "kyu", "きゅ", "kyo", "きょ",
                "sha", "しゃ", "shu", "しゅ", "sho", "しょ", "sya", "しゃ", "syu", "しゅ", "syo", "しょ",
                "cha", "ちゃ", "chu", "ちゅ", "cho", "ちょ", "tya", "ちゃ", "tyu", "ちゅ", "tyo", "ちょ",
                "nya", "にゃ", "nyu", "にゅ", "nyo", "にょ",
                "hya", "ひゃ", "hyu", "ひゅ", "hyo", "ひょ",
                "mya", "みゃ", "myu", "みゅ", "myo", "みょ",
                "rya", "りゃ", "ryu", "りゅ", "ryo", "りょ",
                "gya", "ぎゃ", "gyu", "ぎゅ", "gyo", "ぎょ",
                "ja", "じゃ", "ju", "じゅ", "jo", "じょ", "zya", "じゃ", "zyu", "じゅ", "zyo", "じょ",
                "bya", "びゃ", "byu", "びゅ", "byo", "びょ",
                "pya", "ぴゃ", "pyu", "ぴゅ", "pyo", "ぴょ",
                "-", "ー"
        };
        for (int i = 0; i < entries.length; i += 2) {
            m.put(entries[i], entries[i + 1]);
        }
        return m;
    }
}
