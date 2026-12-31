package io.github.motchii709.hoshichat.engine.zenz;

import com.sun.management.ThreadMXBean;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;
import io.github.motchii709.hoshichat.engine.api.EnglishWordOracle;
import io.github.motchii709.hoshichat.engine.api.E4RomajiEnglishSegmenter;
import io.github.motchii709.hoshichat.engine.api.Legacy523RomajiEnglishSegmenter;
import io.github.motchii709.hoshichat.engine.api.Pre4656RomajiEnglishSegmenter;
import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.lang.management.ManagementFactory;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

@EnabledIfEnvironmentVariable(named = "HOSHICHAT_REAL_MODEL_TESTS", matches = "true")
class AllocationAttributionBenchmarkTest {
    private static final List<String> INPUTS = List.of(
            "minecrafthatanosii", "forgedemodwoireru", "sharesite", "makesaseta",
            "makesimasu", "Googlehakensaku", "CreateModtsukau", "Krapfentabetai", "Xyzzy"
    );
    private static final Map<String, String> CACHED_TABLE = Map.copyOf(buildRomajiTable());
    private static final Method REBUILD_METHOD = findMethod("rebuildingRomajiToHiragana");
    private static final Method CACHED_METHOD = findMethod("cachedRomajiToHiragana");

    private record Segment(boolean english, String text) {
    }

    private record Result(String output, int converterCalls, int modelCalls, int fallbacks) {
    }

    @FunctionalInterface
    private interface Segmenter {
        List<Segment> segment(String input, Function<String, String> converter);
    }

    @FunctionalInterface
    private interface Converter {
        String convert(String input);
    }

    private record NamedSegmenter(String name, Segmenter segmenter) {
    }

    private record NamedConverter(String name, Converter converter) {
    }

    private static final List<NamedSegmenter> SEGMENTERS = List.of(
            new NamedSegmenter("legacy-523767b", AllocationAttributionBenchmarkTest::segmentLegacy),
            new NamedSegmenter("lattice-e4b0ddc", AllocationAttributionBenchmarkTest::segmentE4),
            new NamedSegmenter("pre-4656-2e7b387", AllocationAttributionBenchmarkTest::segmentPre4656),
            new NamedSegmenter("candidate-4656fef", AllocationAttributionBenchmarkTest::segmentCandidate)
    );
    private static final List<NamedConverter> CONVERTERS = List.of(
            new NamedConverter("rebuild-direct", AllocationAttributionBenchmarkTest::rebuildingRomajiToHiragana),
            new NamedConverter("rebuild-reflective", input -> invoke(REBUILD_METHOD, input)),
            new NamedConverter("cached-direct", AllocationAttributionBenchmarkTest::cachedRomajiToHiragana),
            new NamedConverter("cached-reflective", input -> invoke(CACHED_METHOD, input))
    );

    @Test
    void attributesProbeAndInferenceAllocationsForAllNineInputs() throws Exception {
        String modelDir = System.getenv("HOSHICHAT_MODEL_DIR");
        Path path = Path.of(modelDir == null || modelDir.isBlank() ? "models" : modelDir);
        if (!Files.exists(path.resolve(ZenzModelBundle.CONFIG_FILE))) path = path.resolve("zenz-v3.5-xsmall");
        ZenzModelBundle bundle = ZenzModelBundle.open(path);
        try (ZenzConversionEngine engine = ZenzConversionEngine.loadFromBundle("zenz-v3.5-xsmall", bundle, 0)) {
            System.out.printf("[alloc-attribution][meta] sha=%s inputs=%d segmenters=%d converters=%d%n",
                    sha(), INPUTS.size(), SEGMENTERS.size(), CONVERTERS.size());
            engine.convert(requestOf("こんにちは", ""));
            for (String input : INPUTS) {
                for (NamedSegmenter segmenter : SEGMENTERS) {
                    for (NamedConverter converter : CONVERTERS) {
                        measureSegmentation(input, segmenter, converter);
                    }
                    measureInference(input, segmenter, engine, CONVERTERS.get(2));
                }
                for (NamedSegmenter segmenter : List.of(SEGMENTERS.get(2), SEGMENTERS.get(3))) {
                    measureCombined(input, segmenter, CONVERTERS.get(0), engine);
                    measureCombined(input, segmenter, CONVERTERS.get(2), engine);
                }
            }
        }
    }

    private static void measureSegmentation(String input, NamedSegmenter segmenter, NamedConverter converter) {
        int[] calls = {0};
        Function<String, String> counted = text -> {
            calls[0]++;
            return converter.converter().convert(text);
        };
        for (int i = 0; i < 2; i++) segmenter.segmenter().segment(input, counted);
        calls[0] = 0;
        ThreadMXBean mx = threadBean();
        long thread = Thread.currentThread().getId();
        long before = mx.getThreadAllocatedBytes(thread);
        List<Segment> result = List.of();
        for (int i = 0; i < 5; i++) result = segmenter.segmenter().segment(input, counted);
        long bytes = mx.getThreadAllocatedBytes(thread) - before;
        System.out.printf("[alloc-attribution][segment] input=%s segmenter=%s converter=%s avgAllocKiB=%.2f converterCalls=%d segments=%d%n",
                input, segmenter.name(), converter.name(), bytes / 5.0 / 1024.0, calls[0] / 5, result.size());
    }

    private static void measureInference(String input, NamedSegmenter segmenter, ZenzConversionEngine engine, NamedConverter converter) {
        List<Segment> segments = segmenter.segmenter().segment(input, converter.converter()::convert);
        for (int i = 0; i < 2; i++) infer(segments, converter.converter(), engine);
        ThreadMXBean mx = threadBean();
        long thread = Thread.currentThread().getId();
        long before = mx.getThreadAllocatedBytes(thread);
        Result result = new Result("", 0, 0, 0);
        for (int i = 0; i < 3; i++) result = infer(segments, converter.converter(), engine);
        long bytes = mx.getThreadAllocatedBytes(thread) - before;
        System.out.printf("[alloc-attribution][inference-only] input=%s segmentation=%s converter=%s avgAllocKiB=%.2f finalConverterCalls=%d modelCalls=%d fallbacks=%d output=%s%n",
                input, segmenter.name(), converter.name(), bytes / 3.0 / 1024.0,
                result.converterCalls(), result.modelCalls(), result.fallbacks(), result.output());
    }

    private static void measureCombined(String input, NamedSegmenter segmenter, NamedConverter converter, ZenzConversionEngine engine) {
        for (int i = 0; i < 2; i++) runCombined(input, segmenter, converter, engine);
        ThreadMXBean mx = threadBean();
        long thread = Thread.currentThread().getId();
        long before = mx.getThreadAllocatedBytes(thread);
        Result result = new Result("", 0, 0, 0);
        for (int i = 0; i < 3; i++) result = runCombined(input, segmenter, converter, engine);
        long bytes = mx.getThreadAllocatedBytes(thread) - before;
        System.out.printf("[alloc-attribution][combined] input=%s segmentation=%s converter=%s avgAllocKiB=%.2f probeConverterCalls=%d modelCalls=%d fallbacks=%d output=%s%n",
                input, segmenter.name(), converter.name(), bytes / 3.0 / 1024.0,
                result.converterCalls(), result.modelCalls(), result.fallbacks(), result.output());
    }

    private static Result runCombined(String input, NamedSegmenter segmenter, NamedConverter converter, ZenzConversionEngine engine) {
        int[] probeCalls = {0};
        List<Segment> segments = segmenter.segmenter().segment(input, text -> {
            probeCalls[0]++;
            return converter.converter().convert(text);
        });
        Result inferred = infer(segments, converter.converter(), engine);
        return new Result(inferred.output(), probeCalls[0], inferred.modelCalls(), inferred.fallbacks());
    }

    private static Result infer(List<Segment> segments, Converter converter, ZenzConversionEngine engine) {
        StringBuilder output = new StringBuilder();
        StringBuilder context = new StringBuilder();
        int converterCalls = 0;
        int modelCalls = 0;
        int fallbacks = 0;
        for (Segment segment : segments) {
            if (segment.english()) {
                output.append(segment.text());
                context.append(segment.text());
                continue;
            }
            String text = segment.text();
            int i = 0;
            while (i < text.length()) {
                char c = text.charAt(i);
                if (c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z') {
                    int end = i + 1;
                    while (end < text.length() && isAsciiLetter(text.charAt(end))) end++;
                    String hira = converter.convert(text.substring(i, end));
                    converterCalls++;
                    ConversionResult result = engine.convert(requestOf(hira, context.toString()));
                    modelCalls++;
                    if (result.fallbackUsed()) fallbacks++;
                    String converted = result.topText().orElse(hira);
                    output.append(converted);
                    context.append(converted);
                    i = end;
                } else {
                    output.append(c);
                    context.append(c);
                    i++;
                }
            }
        }
        return new Result(output.toString(), converterCalls, modelCalls, fallbacks);
    }

    private static List<Segment> segmentLegacy(String input, Function<String, String> converter) {
        List<Legacy523RomajiEnglishSegmenter.Segment> nativeSegments = Legacy523RomajiEnglishSegmenter.segment(
                input, Map.of(), Map.of(), EnglishWordOracle.defaultMinecraftOracle(), converter);
        List<Segment> result = new ArrayList<>(nativeSegments.size());
        for (Legacy523RomajiEnglishSegmenter.Segment segment : nativeSegments) result.add(new Segment(segment.isEnglish(), segment.text()));
        return result;
    }

    private static List<Segment> segmentE4(String input, Function<String, String> converter) {
        List<E4RomajiEnglishSegmenter.Segment> nativeSegments = E4RomajiEnglishSegmenter.segment(
                input, Map.of(), Map.of(), EnglishWordOracle.defaultMinecraftOracle(), converter);
        List<Segment> result = new ArrayList<>(nativeSegments.size());
        for (E4RomajiEnglishSegmenter.Segment segment : nativeSegments) result.add(new Segment(segment.isEnglish(), segment.text()));
        return result;
    }

    private static List<Segment> segmentCandidate(String input, Function<String, String> converter) {
        List<RomajiEnglishSegmenter.Segment> nativeSegments = RomajiEnglishSegmenter.segment(
                input, Map.of(), Map.of(), EnglishWordOracle.defaultMinecraftOracle(), converter);
        List<Segment> result = new ArrayList<>(nativeSegments.size());
        for (RomajiEnglishSegmenter.Segment segment : nativeSegments) result.add(new Segment(segment.isEnglish(), segment.text()));
        return result;
    }

    private static List<Segment> segmentPre4656(String input, Function<String, String> converter) {
        List<Pre4656RomajiEnglishSegmenter.Segment> nativeSegments = Pre4656RomajiEnglishSegmenter.segment(
                input, Map.of(), Map.of(), EnglishWordOracle.defaultMinecraftOracle(), converter);
        List<Segment> result = new ArrayList<>(nativeSegments.size());
        for (Pre4656RomajiEnglishSegmenter.Segment segment : nativeSegments) result.add(new Segment(segment.isEnglish(), segment.text()));
        return result;
    }

    private static String rebuildingRomajiToHiragana(String romaji) {
        return convert(romaji, buildRomajiTable());
    }

    private static String cachedRomajiToHiragana(String romaji) {
        return convert(romaji, CACHED_TABLE);
    }

    private static String convert(String romaji, Map<String, String> table) {
        StringBuilder out = new StringBuilder(romaji.length());
        int i = 0;
        while (i < romaji.length()) {
            if (romaji.charAt(i) == 'n' && i + 1 < romaji.length() && romaji.charAt(i + 1) == 'n') {
                out.append('ん'); i += 2; continue;
            }
            if (i + 1 < romaji.length() && romaji.charAt(i) == romaji.charAt(i + 1)
                    && romaji.charAt(i) >= 'a' && romaji.charAt(i) <= 'z' && "aeioun".indexOf(romaji.charAt(i)) < 0) {
                out.append('っ'); i++; continue;
            }
            boolean matched = false;
            for (int len = Math.min(3, romaji.length() - i); len >= 1; len--) {
                String hira = table.get(romaji.substring(i, i + len));
                if (hira != null) { out.append(hira); i += len; matched = true; break; }
            }
            if (!matched) { out.append(romaji.charAt(i) == 'n' ? 'ん' : romaji.charAt(i)); i++; }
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
                "ya", "や", "yu", "ゆ", "yo", "よ", "ra", "ら", "ri", "り", "ru", "る", "re", "れ", "ro", "ろ",
                "wa", "わ", "wo", "を", "ga", "が", "gi", "ぎ", "gu", "ぐ", "ge", "げ", "go", "ご",
                "za", "ざ", "ji", "じ", "zi", "じ", "zu", "ず", "ze", "ぜ", "zo", "ぞ",
                "da", "だ", "di", "ぢ", "du", "づ", "de", "で", "do", "ど",
                "ba", "ば", "bi", "び", "bu", "ぶ", "be", "べ", "bo", "ぼ",
                "pa", "ぱ", "pi", "ぴ", "pu", "ぷ", "pe", "ぺ", "po", "ぽ", "-", "ー"
        };
        for (int i = 0; i < entries.length; i += 2) m.put(entries[i], entries[i + 1]);
        return m;
    }

    private static Method findMethod(String name) {
        try {
            Method method = AllocationAttributionBenchmarkTest.class.getDeclaredMethod(name, String.class);
            method.setAccessible(true);
            return method;
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static String invoke(Method method, String text) {
        try {
            return (String) method.invoke(null, text);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private static ConversionRequest requestOf(String reading, String context) {
        return new ConversionRequest(reading, context, Map.of(), Map.of(), 30_000L, 1);
    }

    private static boolean isAsciiLetter(char c) {
        return c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z';
    }

    private static ThreadMXBean threadBean() {
        java.lang.management.ThreadMXBean bean = ManagementFactory.getThreadMXBean();
        if (!(bean instanceof ThreadMXBean allocated) || !allocated.isThreadAllocatedMemorySupported()) {
            throw new IllegalStateException("Thread allocation counters are unavailable");
        }
        if (!allocated.isThreadAllocatedMemoryEnabled()) allocated.setThreadAllocatedMemoryEnabled(true);
        return allocated;
    }

    private static String sha() {
        return System.getenv().getOrDefault("GITHUB_SHA", "local");
    }
}
