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
 * End-to-end verification against real {@code zenz-v3.5-xsmall} weights on CI.
 */
@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class ZenzRealModelVerificationTest {
    private record TestCase(String reading, String leftContext, List<String> expectedSubstrings) {
    }

    private static final List<TestCase> CASES = List.of(
            new TestCase("きょうとではたらく", "", List.of("京都", "働")),
            new TestCase("きょうはいいてんきですね", "", List.of("天気")),
            new TestCase("にほんごへんかん", "", List.of("日本語", "変換")),
            new TestCase("あしたはあめがふるでしょう", "", List.of("明日", "雨")),
            new TestCase("まいんくらふとであそぶ", "", List.of())
    );

    @Test
    void convertsRealJapaneseSentencesAccurately() throws IOException {
        Path modelDir = resolveModelDir();
        System.out.println("[zenz-real] Loading model from: " + modelDir.toAbsolutePath());

        long loadStart = System.currentTimeMillis();
        try (ZenzModelBundle bundle = ZenzModelBundle.open(modelDir);
             ZenzConversionEngine engine = new ZenzConversionEngine("zenz-v3.5-xsmall", bundle)) {
            long loadMs = System.currentTimeMillis() - loadStart;
            System.out.println("[zenz-real] Loaded in " + loadMs + " ms");

            for (TestCase tc : CASES) {
                ConversionRequest request = new ConversionRequest(
                        tc.reading(),
                        tc.leftContext(),
                        Map.of(),
                        Map.of(),
                        10_000L,
                        1
                );
                ConversionResult result = engine.convert(request);
                String text = result.topText().orElse("");
                System.out.printf(
                        "[zenz-real] '%s' -> '%s' (latency=%d ms, fallback=%s, note=%s)%n",
                        tc.reading(),
                        text,
                        result.latencyMs(),
                        result.fallbackUsed(),
                        result.note()
                );

                assertFalse(result.fallbackUsed(), "Expected real inference for: " + tc.reading());
                assertFalse(text.isBlank(), "Expected non-empty output for: " + tc.reading());
                for (String expected : tc.expectedSubstrings()) {
                    assertTrue(
                            text.contains(expected),
                            "Expected '" + text + "' (from '" + tc.reading() + "') to contain '" + expected + "'"
                    );
                }
            }
        }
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
