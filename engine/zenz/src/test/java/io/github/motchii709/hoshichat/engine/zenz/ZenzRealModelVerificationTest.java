package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end accuracy, memory, and cold/warm latency verification against real
 * {@code zenz-v3.5-xsmall} weights on CI.
 */
@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class ZenzRealModelVerificationTest {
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
        }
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
