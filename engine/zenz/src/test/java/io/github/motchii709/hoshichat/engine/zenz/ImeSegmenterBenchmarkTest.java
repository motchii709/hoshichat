package io.github.motchii709.hoshichat.engine.zenz;

import com.sun.management.ThreadMXBean;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.lang.management.ManagementFactory;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class ImeSegmenterBenchmarkTest {
    private static final List<String> INPUTS = List.of(
            "minecrafthatanosii", "forgedemodwoireru", "sharesite", "makesaseta",
            "makesimasu", "Googlehakensaku", "CreateModtsukau", "Krapfentabetai", "Xyzzy"
    );
    private static final Method ROMAJI_CONVERTER = findRomajiConverter();

    @Test
    void benchmarkMixedInputAllocationAndLatency() throws Exception {
        String modelDir = System.getenv("HOSHICHAT_MODEL_DIR");
        Path path = Path.of(modelDir == null || modelDir.isBlank() ? "models" : modelDir);
        if (!Files.exists(path.resolve(ZenzModelBundle.CONFIG_FILE))) path = path.resolve("zenz-v3.5-xsmall");
        long heapBefore = usedHeapAfterGc();
        ZenzModelBundle bundle = ZenzModelBundle.open(path);
        try (ZenzConversionEngine engine = ZenzConversionEngine.loadFromBundle("zenz-v3.5-xsmall", bundle, 0)) {
            long weightBytes = engine.weights().estimatedWeightMemoryBytes();
            System.out.printf("[ime-bench][%s][zenz-v3.5-xsmall] weightMiB=%.2f postLoadHeapMiB=%.2f inputs=%d repeats=5%n",
                    sha(), mib(weightBytes), mib(usedHeapAfterGc() - heapBefore), INPUTS.size());
            warm(engine);
            measure(engine, "zenz-v3.5-xsmall");
        }
    }

    private static void warm(ZenzConversionEngine engine) {
        for (String input : INPUTS) convert(engine, input);
    }

    private static void measure(ZenzConversionEngine engine, String modelId) {
        ThreadMXBean mx = threadBean();
        long thread = Thread.currentThread().getId();
        for (String input : INPUTS) {
            for (int repeat = 1; repeat <= 5; repeat++) {
                long alloc0 = mx.getThreadAllocatedBytes(thread);
                long start = System.nanoTime();
                String output = convert(engine, input);
                long elapsed = System.nanoTime() - start;
                long allocated = mx.getThreadAllocatedBytes(thread) - alloc0;
                System.out.printf("[ime-bench][%s][%s] input=%s repeat=%d output=%s latencyMs=%.3f callerAllocKiB=%.1f%n",
                        sha(), modelId, input, repeat, output, elapsed / 1_000_000.0, allocated / 1024.0);
            }
        }
    }

    private static String convert(ZenzConversionEngine engine, String input) {
        return RomajiEnglishSegmenter.convertSegmented(input, "", Map.of(), Map.of(),
                EnglishWordOracle.defaultMinecraftOracle(), ImeSegmenterBenchmarkTest::romajiToHiragana,
                (hira, context) -> {
                    ConversionResult result = engine.convert(new ConversionRequest(hira, context, Map.of(), Map.of(), 30_000L, 1));
                    return result.topText().orElse(hira);
                });
    }

    private static String romajiToHiragana(String input) {
        try {
            return (String) ROMAJI_CONVERTER.invoke(null, input);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private static Method findRomajiConverter() {
        try {
            Method method = ZenzRealModelVerificationTest.class.getDeclaredMethod("simpleRomajiToHiragana", String.class);
            method.setAccessible(true);
            return method;
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static ThreadMXBean threadBean() {
        java.lang.management.ThreadMXBean bean = ManagementFactory.getThreadMXBean();
        if (!(bean instanceof ThreadMXBean allocated) || !allocated.isThreadAllocatedMemorySupported()) {
            throw new IllegalStateException("Thread allocation counters are unavailable");
        }
        if (!allocated.isThreadAllocatedMemoryEnabled()) allocated.setThreadAllocatedMemoryEnabled(true);
        return allocated;
    }

    private static long usedHeapAfterGc() {
        Runtime runtime = Runtime.getRuntime();
        for (int i = 0; i < 3; i++) { System.gc(); Thread.yield(); }
        return runtime.totalMemory() - runtime.freeMemory();
    }

    private static double mib(long bytes) { return bytes / (1024.0 * 1024.0); }
    private static String sha() { return System.getenv().getOrDefault("GITHUB_SHA", "local"); }
}
