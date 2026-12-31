package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end accuracy, memory, and cold/warm latency verification against real
 * {@code zenz-v3.5-xsmall} weights on CI.
 */
@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class ZenzRealModelVerificationTest {
    private static final Map<String, String> ROMAJI_TABLE = Map.copyOf(buildRomajiTable());

    private record TestCase(String reading, String leftContext, List<String> requiredAll, List<String> requiredAny) {
    }

    private static final List<TestCase> CASES = List.of(
            new TestCase("きょうとではたらく", "", List.of("京都", "働"), List.of()),
            new TestCase("きょうはいいてんきですね", "", List.of("今日", "天気"), List.of()),
            new TestCase("にほんごへんかん", "", List.of("日本語", "変換"), List.of()),
            new TestCase("あしたはあめがふるでしょう", "", List.of("明日", "雨"), List.of()),
            new TestCase("まいんくらふとであそぶ", "", List.of("遊"), List.of("Minecraft", "マインクラフト"))
    );

    @Test
    void convertsRealJapaneseSentencesAccurately() throws IOException {
        Path modelDir = resolveModelDir();
        System.out.println("[zenz-real] Loading model from: " + modelDir.toAbsolutePath());

        long heapBefore = usedHeapBytesAfterGc();
        long loadStart = System.currentTimeMillis();
        ZenzModelBundle bundle = ZenzModelBundle.open(modelDir);
        try (ZenzConversionEngine engine = ZenzConversionEngine.loadFromBundle("zenz-v3.5-xsmall", bundle, 0)) {
            long loadMs = System.currentTimeMillis() - loadStart;
            assertFalse(bundle.isOpen(), "SafeTensorsFile bundle must be closed immediately after weight load");

            long heapAfter = usedHeapBytesAfterGc();
            long weightBytes = engine.weights().estimatedWeightMemoryBytes();
            System.out.printf(
                    "[zenz-real] Loaded Q8 model in %d ms | estimatedWeightMemory=%.2f MiB | heapDelta=%.2f MiB | threads=%d%n",
                    loadMs,
                    toMiB(weightBytes),
                    toMiB(heapAfter - heapBefore),
                    engine.threads()
            );

            // Warmup conversion before measuring warm latencies.
            ConversionResult warmup = engine.convert(requestOf("こんにちは"));
            System.out.printf(
                    "[zenz-real] WARMUP 'こんにちは' -> '%s' (latency=%d ms, fallback=%s, note=%s)%n",
                    warmup.topText().orElse(""),
                    warmup.latencyMs(),
                    warmup.fallbackUsed(),
                    warmup.note()
            );

            // First pass (cold per sentence).
            long[] coldMs = new long[CASES.size()];
            for (int i = 0; i < CASES.size(); i++) {
                TestCase tc = CASES.get(i);
                ConversionResult cold = engine.convert(requestOf(tc.reading(), tc.leftContext()));
                coldMs[i] = cold.latencyMs();
                String text = cold.topText().orElse("");
                System.out.printf(
                        "[zenz-real] COLD '%s' -> '%s' (latency=%d ms, fallback=%s, note=%s)%n",
                        tc.reading(),
                        text,
                        cold.latencyMs(),
                        cold.fallbackUsed(),
                        cold.note()
                );
                assertCaseMatches(tc, cold);
            }

            // Second pass (warm latency).
            long warmSum = 0L;
            for (int i = 0; i < CASES.size(); i++) {
                TestCase tc = CASES.get(i);
                ConversionResult warm = engine.convert(requestOf(tc.reading(), tc.leftContext()));
                warmSum += warm.latencyMs();
                String text = warm.topText().orElse("");
                System.out.printf(
                        "[zenz-real] WARM '%s' -> '%s' (cold=%d ms, warm=%d ms, fallback=%s, note=%s)%n",
                        tc.reading(),
                        text,
                        coldMs[i],
                        warm.latencyMs(),
                        warm.fallbackUsed(),
                        warm.note()
                );
                assertCaseMatches(tc, warm);
            }
            System.out.printf("[zenz-real] Average warm latency: %.1f ms%n", (double) warmSum / CASES.size());

            // English-mixed romaji segmentation verification (IME-grade cases).
            EnglishWordOracle baseOracle = EnglishWordOracle.defaultMinecraftOracle();
            verifyMixedRomaji(engine, baseOracle, "minecrafthatanosii", List.of("Minecraft", "楽しい"), List.of());
            verifyMixedRomaji(engine, baseOracle, "forgedemodwoireru", List.of("Forge", "Mod"), List.of());
            verifyMixedRomaji(engine, baseOracle, "logindekinai", List.of("login", "できない"), List.of());
            verifyMixedRomaji(engine, baseOracle, "linuxdeugoku", List.of("Linux", "動く"), List.of());
            verifyMixedRomaji(engine, baseOracle, "sharesite", List.of("share", "して"), List.of());
            verifyMixedRomaji(engine, baseOracle, "Googlehakensaku", List.of("Google", "検索"), List.of());
            verifyMixedRomaji(
                    engine,
                    baseOracle,
                    "https://github.com/motchii709/hoshichat womite",
                    List.of("https://github.com/motchii709/hoshichat"),
                    List.of("見て", "みて")
            );
            EnglishWordOracle modOracle = EnglishWordOracle.composite(
                    baseOracle,
                    EnglishWordOracle.fromModNames(List.of("Mekanism", "Botania", "GregTech"))
            );
            verifyMixedRomaji(engine, modOracle, "mekanismnohatsudennki", List.of("Mekanism"), List.of());
        }
    }

    private static void verifyMixedRomaji(
            ZenzConversionEngine engine,
            EnglishWordOracle oracle,
            String rawRomaji,
            List<String> expectedAll,
            List<String> expectedAny
    ) {
        AtomicBoolean anyFallback = new AtomicBoolean(false);
        long startNanos = System.nanoTime();
        String output = RomajiEnglishSegmenter.convertSegmented(
                rawRomaji,
                "",
                Map.of(),
                Map.of(),
                oracle,
                ZenzRealModelVerificationTest::simpleRomajiToHiragana,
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
                "[zenz-real] MIXED '%s' -> '%s' (latency=%d ms, fallback=%s)%n",
                rawRomaji,
                output,
                latencyMs,
                anyFallback.get()
        );
        assertFalse(anyFallback.get(), "Expected real inference for mixed romaji: " + rawRomaji);
        assertFalse(output.isBlank(), "Expected non-empty output for mixed romaji: " + rawRomaji);
        for (String expected : expectedAll) {
            assertTrue(
                    output.contains(expected),
                    "Expected '" + output + "' (from '" + rawRomaji + "') to contain '" + expected + "'"
            );
        }
        if (!expectedAny.isEmpty()) {
            boolean matchedAny = false;
            for (String candidate : expectedAny) {
                if (output.contains(candidate)) {
                    matchedAny = true;
                    break;
                }
            }
            assertTrue(
                    matchedAny,
                    "Expected '" + output + "' (from '" + rawRomaji + "') to contain one of " + expectedAny
            );
        }
    }

    private static String simpleRomajiToHiragana(String romaji) {
        StringBuilder out = new StringBuilder(romaji.length());
        int i = 0;
        int n = romaji.length();
        while (i < n) {
            if (romaji.charAt(i) == 'n' && i + 1 < n && romaji.charAt(i + 1) == 'n') {
                out.append('ん');
                i += 2;
                continue;
            }
            if (i + 1 < n && romaji.charAt(i) == romaji.charAt(i + 1)
                    && romaji.charAt(i) >= 'a' && romaji.charAt(i) <= 'z'
                    && "aeioun".indexOf(romaji.charAt(i)) < 0) {
                out.append('っ');
                i++;
                continue;
            }
            boolean matched = false;
            for (int len = Math.min(3, n - i); len >= 1; len--) {
                String hira = ROMAJI_TABLE.get(romaji.substring(i, i + len));
                if (hira != null) {
                    out.append(hira);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                out.append(romaji.charAt(i) == 'n' ? 'ん' : romaji.charAt(i));
                i++;
            }
        }
        return out.toString();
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
                "-", "ー"
        };
        for (int i = 0; i < entries.length; i += 2) {
            m.put(entries[i], entries[i + 1]);
        }
        return m;
    }

    private static void assertCaseMatches(TestCase tc, ConversionResult result) {
        String text = result.topText().orElse("");
        assertFalse(result.fallbackUsed(), "Expected real inference for: " + tc.reading());
        assertFalse(text.isBlank(), "Expected non-empty output for: " + tc.reading());
        for (String expected : tc.requiredAll()) {
            assertTrue(
                    text.contains(expected),
                    "Expected '" + text + "' (from '" + tc.reading() + "') to contain '" + expected + "'"
            );
        }
        if (!tc.requiredAny().isEmpty()) {
            boolean matchedAny = false;
            for (String candidate : tc.requiredAny()) {
                if (text.contains(candidate)) {
                    matchedAny = true;
                    break;
                }
            }
            assertTrue(
                    matchedAny,
                    "Expected '" + text + "' (from '" + tc.reading() + "') to contain one of " + tc.requiredAny()
            );
        }
    }

    private static ConversionRequest requestOf(String reading) {
        return requestOf(reading, "");
    }

    private static ConversionRequest requestOf(String reading, String leftContext) {
        return new ConversionRequest(reading, leftContext, Map.of(), Map.of(), 10_000L, 1);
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

    private static Path resolveModelDir() {
        String env = System.getenv("HOSHICHAT_MODEL_DIR");
        Path base = (env == null || env.isBlank()) ? Path.of("models") : Path.of(env);
        if (Files.exists(base.resolve(ZenzModelBundle.CONFIG_FILE))) {
            return base;
        }
        return base.resolve("zenz-v3.5-xsmall");
    }
}
