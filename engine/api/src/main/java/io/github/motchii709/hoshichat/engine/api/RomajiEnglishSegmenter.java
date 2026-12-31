package io.github.motchii709.hoshichat.engine.api;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Function;

/**
 * IME-grade deterministic segmenter that separates English words and protected
 * literal spans (URLs, filenames/domains, versions, mentions, {@code snake_case},
 * backtick escapes, and Minecraft formatting codes) from Japanese romaji while
 * using a Viterbi Japanese-vs-English lattice to avoid false splits on pure
 * Japanese input.
 */
public final class RomajiEnglishSegmenter {
    private static final double MIN_WHOLE_TOKEN_ORACLE_SCORE = 0.15;
    private static final double SPAN_COUNT_PENALTY = 2.5;
    private static final double DEFAULT_ORACLE_BONUS = 1.5;
    private static final double USER_DICT_BONUS = 0.5;
    private static final int MIN_INLINE_ENGLISH_LEN = 3;
    private static final int MIN_INLINE_DICT_LEN = 5;
    private static final int MIN_SURU_STEM_LEN = 4;
    private static final int MAX_JAPANESE_SCAN_CHARS = 24;

    private static final Set<String> ALLOWED_MINECRAFT_ACRONYMS = Set.of(
            "fps", "tps", "mod", "mods", "api", "gui", "pvp", "pve", "npc", "exp", "xp"
    );

    private static final Set<String> PROTECTED_EXTENSIONS = Set.of(
            "json", "toml", "yml", "yaml", "txt", "md", "java", "kt", "kts",
            "gradle", "jar", "zip", "png", "jpg", "gif", "mp4", "cfg",
            "properties", "log", "dict", "mdict", "safetensors",
            "com", "net", "org", "jp", "io", "dev", "gg", "moe"
    );

    private static final String[] SURU_SUFFIXES = {
            "shimasu", "simasu", "shinai", "sinai",
            "shita", "sita", "shite", "site",
            "shiyo", "siyo", "shyou", "syou",
            "suru", "sare", "deki"
    };

    private static final Set<String> BUILTIN_JP_READINGS = Set.of(
            "は", "が", "を", "に", "で", "の", "と", "も", "へ",
            "から", "まで", "より",
            "です", "ます", "する", "した", "して", "しない", "します",
            "ない", "できる", "できない", "たのしい", "もどる", "もどす",
            "もどった", "せってい", "いれる", "あそぶ", "はなそう",
            "つかう", "ためる", "みる", "おく", "おちた", "うごく",
            "つらい", "はつでんき"
    );

    private RomajiEnglishSegmenter() {
    }

    /**
     * A contiguous segment produced by {@link #segment}.
     */
    public record Segment(boolean isEnglish, String text) {
        public Segment {
            Objects.requireNonNull(text, "text must not be null");
        }
    }

    /**
     * Backward-compatible overload without an external {@link JapaneseWordOracle}.
     */
    public static List<Segment> segment(
            String input,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            Function<String, String> romajiToHiragana
    ) {
        return segment(input, userDict, serverDict, oracle, null, romajiToHiragana);
    }

    /**
     * Splits {@code input} into English/protected-literal and non-English (romaji / literal)
     * segments, preserving whitespace, non-ASCII characters, and Minecraft {@code §.}
     * formatting codes. Adjacent non-English segments are merged.
     */
    public static List<Segment> segment(
            String input,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            JapaneseWordOracle japaneseOracle,
            Function<String, String> romajiToHiragana
    ) {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(romajiToHiragana, "romajiToHiragana must not be null");

        if (input.isEmpty()) {
            return List.of();
        }

        EnglishWordOracle effectiveOracle = oracle != null ? oracle : EnglishWordOracle.EmptyOracle.INSTANCE;
        JapaneseWordOracle effectiveJpOracle = japaneseOracle != null ? japaneseOracle : JapaneseWordOracle.empty();
        DictOverlay dictOverlay = DictOverlay.from(userDict, serverDict);
        int maxWordLen = Math.max(effectiveOracle.maxWordLength(), dictOverlay.maxKeyLength());

        List<Segment> raw = new ArrayList<>();
        int i = 0;
        int len = input.length();
        while (i < len) {
            char c = input.charAt(i);

            // 1. Minecraft formatting code pairs (§.)
            if (c == '§' && i + 1 < len) {
                appendSegment(raw, false, input.substring(i, i + 2), false);
                i += 2;
                continue;
            }

            // 2. Backtick inline escape: `xyzzy` -> Segment(true, "xyzzy")
            if (c == '`') {
                int close = input.indexOf('`', i + 1);
                if (close > i + 1) {
                    appendSegment(raw, true, input.substring(i + 1, close), false);
                    i = close + 1;
                    continue;
                }
                appendSegment(raw, false, "`", false);
                i++;
                continue;
            }

            // 3. URLs: https?://\S+ or www\.\S+
            int urlEnd = matchUrlEnd(input, i);
            if (urlEnd > i) {
                appendSegment(raw, true, input.substring(i, urlEnd), false);
                i = urlEnd;
                continue;
            }

            // 4. Mentions: @[A-Za-z0-9_]{2,}
            int mentionEnd = matchMentionEnd(input, i);
            if (mentionEnd > i) {
                appendSegment(raw, true, input.substring(i, mentionEnd), false);
                i = mentionEnd;
                continue;
            }

            // 5. Version numbers: v?\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9.]+)?
            int versionEnd = matchVersionEnd(input, i);
            if (versionEnd > i) {
                appendSegment(raw, true, input.substring(i, versionEnd), false);
                i = versionEnd;
                continue;
            }

            // 6. Filenames and domains with protected extensions
            int fileEnd = matchFilenameOrDomainEnd(input, i);
            if (fileEnd > i) {
                appendSegment(raw, true, input.substring(i, fileEnd), false);
                i = fileEnd;
                continue;
            }

            // 7. snake_case identifiers
            int snakeEnd = matchSnakeCaseEnd(input, i);
            if (snakeEnd > i) {
                appendSegment(raw, true, input.substring(i, snakeEnd), false);
                i = snakeEnd;
                continue;
            }

            // 8. Contiguous ASCII letter tokens -> Viterbi lattice
            if (isAsciiLetter(c)) {
                int end = i + 1;
                while (end < len && isAsciiLetter(input.charAt(end))) {
                    end++;
                }
                String token = input.substring(i, end);
                segmentAsciiToken(token, dictOverlay, effectiveOracle, effectiveJpOracle, maxWordLen, romajiToHiragana, raw);
                i = end;
                continue;
            }

            // 9. Literal whitespace, punctuation, digits, or non-ASCII text
            appendSegment(raw, false, input.substring(i, i + 1), false);
            i++;
        }
        return List.copyOf(raw);
    }

    /**
     * Backward-compatible overload without an external {@link JapaneseWordOracle}.
     */
    public static String convertSegmented(
            String rawInput,
            String initialContext,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        return convertSegmented(
                rawInput,
                initialContext,
                userDict,
                serverDict,
                oracle,
                null,
                romajiToHiragana,
                hiraganaConverter
        );
    }

    /**
     * Segments {@code rawInput}, passes English/protected tokens verbatim while converting
     * romaji spans through {@code romajiToHiragana} and {@code hiraganaConverter}, and
     * preserves whitespace, non-ASCII characters, and Minecraft {@code §.} formatting codes.
     *
     * <p>Maintains a rolling context string seeded from {@code initialContext} so that English
     * words immediately preceding Japanese text are visible to {@code hiraganaConverter}.
     */
    public static String convertSegmented(
            String rawInput,
            String initialContext,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            JapaneseWordOracle japaneseOracle,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        Objects.requireNonNull(rawInput, "rawInput must not be null");
        Objects.requireNonNull(romajiToHiragana, "romajiToHiragana must not be null");
        Objects.requireNonNull(hiraganaConverter, "hiraganaConverter must not be null");

        List<Segment> segments = segment(rawInput, userDict, serverDict, oracle, japaneseOracle, romajiToHiragana);
        if (segments.isEmpty()) {
            return "";
        }

        StringBuilder out = new StringBuilder(rawInput.length());
        StringBuilder context = new StringBuilder(initialContext == null ? "" : initialContext);

        for (Segment seg : segments) {
            if (seg.isEnglish()) {
                out.append(seg.text());
                context.append(seg.text());
                continue;
            }
            convertNonEnglishSegment(seg.text(), out, context, romajiToHiragana, hiraganaConverter);
        }
        return out.toString();
    }

    private static void convertNonEnglishSegment(
            String text,
            StringBuilder out,
            StringBuilder context,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        int i = 0;
        int len = text.length();
        while (i < len) {
            char c = text.charAt(i);
            if (c == '§' && i + 1 < len) {
                out.append(text, i, i + 2);
                i += 2;
                continue;
            }
            if (isAsciiLetter(c)) {
                int end = i + 1;
                while (end < len && isAsciiLetter(text.charAt(end))) {
                    end++;
                }
                String romaji = text.substring(i, end);
                String hiragana = romajiToHiragana.apply(romaji);
                String converted = hiraganaConverter.apply(hiragana, context.toString());
                String safeConverted = converted != null ? converted : hiragana;
                out.append(safeConverted);
                context.append(safeConverted);
                i = end;
                continue;
            }
            int end = i + 1;
            while (end < len) {
                char next = text.charAt(end);
                if (isAsciiLetter(next) || (next == '§' && end + 1 < len)) {
                    break;
                }
                end++;
            }
            String literal = text.substring(i, end);
            out.append(literal);
            if (context.length() > 0 || !literal.isBlank()) {
                context.append(literal);
            }
            i = end;
        }
    }

    private static void segmentAsciiToken(
            String token,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            JapaneseWordOracle japaneseOracle,
            int maxWordLen,
            Function<String, String> romajiToHiragana,
            List<Segment> out
    ) {
        int n = token.length();
        double[] dpScore = new double[n + 1];
        int[] nextIdx = new int[n + 1];
        boolean[] isEnglishEdge = new boolean[n + 1];
        String[] chosenCanonical = new String[n + 1];
        for (int i = 0; i <= n; i++) {
            nextIdx[i] = -1;
        }

        int upperLimit = Math.min(n, Math.max(1, maxWordLen));
        int jpUpperLimit = Math.min(n, Math.max(MAX_JAPANESE_SCAN_CHARS, japaneseOracle.maxReadingLength() * 3));
        EnglishWordOracle defaultOracle = EnglishWordOracle.defaultMinecraftOracle();

        for (int i = n - 1; i >= 0; i--) {
            // Default baseline: consume 1 char as non-English
            dpScore[i] = dpScore[i + 1];
            nextIdx[i] = i + 1;
            isEnglishEdge[i] = false;

            // Evaluate Japanese reading edges in the Viterbi lattice
            boolean startsUpperMidToken = i > 0 && isUppercaseAscii(token.charAt(i));
            if (!startsUpperMidToken && isValidLeftBoundary(token, i, romajiToHiragana)) {
                int jpMaxEnd = Math.min(n, i + jpUpperLimit);
                for (int j = i + 2; j <= jpMaxEnd; j++) {
                    if (!isValidRightBoundary(token, j)) {
                        continue;
                    }
                    if (hasUppercaseInside(token, i + 1, j)) {
                        break;
                    }
                    String subLower = token.substring(i, j).toLowerCase(Locale.ROOT);
                    String hira = romajiToHiragana.apply(subLower);
                    if (hasOddRomaji(subLower, hira, romajiToHiragana)) {
                        continue;
                    }
                    if (hira.isEmpty()) {
                        continue;
                    }
                    double jpGain = scoreJapaneseReading(hira, japaneseOracle);
                    if (jpGain <= 0.0) {
                        continue;
                    }
                    double candidateScore = jpGain + dpScore[j];
                    if (candidateScore > dpScore[i] + 1e-9) {
                        dpScore[i] = candidateScore;
                        nextIdx[i] = j;
                        isEnglishEdge[i] = false;
                        chosenCanonical[i] = null;
                    }
                }
            }

            // Evaluate English oracle / dict / plural edges
            int maxEnd = Math.min(n, i + upperLimit);
            for (int j = maxEnd; j > i; j--) {
                int spanLen = j - i;
                boolean isWholeToken = (i == 0 && j == n);
                String word = token.substring(i, j);
                String lower = word.toLowerCase(Locale.ROOT);

                if (isLaughter(lower)) {
                    continue;
                }

                CandidateMatch match = lookupEnglishCandidate(word, lower, dictOverlay, oracle, defaultOracle);
                if (match != null) {
                    if (shouldAcceptOracleSpan(
                            token,
                            i,
                            j,
                            word,
                            lower,
                            match,
                            isWholeToken,
                            romajiToHiragana
                    )) {
                        String display = preserveShiftCasing(word, match.canonical, match.inUserOrServer);
                        double spanGain = spanLen
                                + 0.4 * Math.max(0, spanLen - 3)
                                - SPAN_COUNT_PENALTY
                                + (match.inUserOrServer ? USER_DICT_BONUS : 0.0)
                                + (match.inDefaultOracle ? DEFAULT_ORACLE_BONUS : 0.0)
                                + (Math.max(0.0, match.oracleScore) * 0.1);
                        double candidateScore = spanGain + dpScore[j];
                        if (candidateScore > dpScore[i] + 1e-9) {
                            dpScore[i] = candidateScore;
                            nextIdx[i] = j;
                            isEnglishEdge[i] = true;
                            chosenCanonical[i] = display;
                        }
                    }
                }
            }

            // Evaluate unregistered CamelCase / Shift-started English spans
            if (isUppercaseAscii(token.charAt(i))) {
                int maxCamelEnd = Math.min(n, i + upperLimit);
                for (int j = maxCamelEnd; j >= i + MIN_INLINE_ENGLISH_LEN; j--) {
                    String word = token.substring(i, j);
                    String lower = word.toLowerCase(Locale.ROOT);
                    if (isLaughter(lower)) {
                        continue;
                    }
                    if (!shouldAcceptUnregisteredCapitalizedSpan(
                            token, i, j, word, lower, dictOverlay, oracle, defaultOracle, romajiToHiragana)) {
                        continue;
                    }
                    boolean internalCamel = hasInternalCamelCase(word);
                    double spanGain = (j - i)
                            + 0.35 * Math.max(0, (j - i) - 3)
                            - SPAN_COUNT_PENALTY
                            + (internalCamel ? 1.2 : 0.2);
                    double candidateScore = spanGain + dpScore[j];
                    if (candidateScore > dpScore[i] + 1e-9) {
                        dpScore[i] = candidateScore;
                        nextIdx[i] = j;
                        isEnglishEdge[i] = true;
                        chosenCanonical[i] = word;
                    }
                }
            }
        }

        // Once a capitalized English prefix has been chosen, lowercase continuations belong to the
        // Japanese reading. Continue across internal CamelCase humps first (for example, CreateMod).
        int forcedJapaneseStart = -1;
        if (n > 0 && isUppercaseAscii(token.charAt(0)) && isEnglishEdge[0] && nextIdx[0] > 0) {
            int prefixEnd = nextIdx[0];
            while (prefixEnd < n && isUppercaseAscii(token.charAt(prefixEnd))
                    && isEnglishEdge[prefixEnd] && nextIdx[prefixEnd] > prefixEnd) {
                prefixEnd = nextIdx[prefixEnd];
            }
            if (prefixEnd < n && isLowercaseAscii(token.charAt(prefixEnd))) {
                forcedJapaneseStart = prefixEnd;
            }
        }
        // Sweet IME rule: ANY token starting with [A-Z] is unconditionally treated as English.
        // If the Viterbi DP split off an English prefix at index 0 (e.g. Googlehakensaku, CreateModtsukau,
        // Krapfentabetai), keep that split; otherwise keep the entire capitalized token as English.
        if (n > 0 && isUppercaseAscii(token.charAt(0)) && !(isEnglishEdge[0] && nextIdx[0] > 0)) {
            appendSegment(out, true, token, false);
            return;
        }

        int pos = 0;
        while (pos < n) {
            if (pos == forcedJapaneseStart) {
                appendSegment(out, false, token.substring(pos), false);
                break;
            }
            if (isEnglishEdge[pos] && nextIdx[pos] > pos) {
                appendSegment(out, true, chosenCanonical[pos], pos > 0);
                pos = nextIdx[pos];
            } else {
                int start = pos;
                while (pos < n && !isEnglishEdge[pos]) {
                    pos = Math.max(pos + 1, nextIdx[pos]);
                }
                appendSegment(out, false, token.substring(start, pos), false);
            }
        }
    }

    private static double scoreJapaneseReading(String hira, JapaneseWordOracle japaneseOracle) {
        if (hira.length() <= japaneseOracle.maxReadingLength() && japaneseOracle.containsReading(hira)) {
            return hira.length() * 1.1;
        }
        if (BUILTIN_JP_READINGS.contains(hira)) {
            return hira.length() == 1 ? 0.6 : hira.length() * 0.9;
        }
        return 0.0;
    }

    private static CandidateMatch lookupEnglishCandidate(
            String word,
            String lower,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            EnglishWordOracle defaultOracle
    ) {
        String exactDict = dictOverlay.lookupExact(word);
        if (exactDict != null) {
            return new CandidateMatch(exactDict, true, true, false, 1.0, false);
        }
        String ciDict = dictOverlay.lookupCaseInsensitive(lower);
        if (ciDict != null) {
            return new CandidateMatch(ciDict, true, false, false, 1.0, false);
        }
        Optional<String> oracleHit = oracle.lookupCanonical(lower);
        if (oracleHit.isPresent()) {
            boolean inDefault = defaultOracle.lookupCanonical(lower).isPresent();
            double score = oracle.englishVsJapaneseScore(lower);
            return new CandidateMatch(oracleHit.get(), false, false, inDefault, score, false);
        }

        // Plural -s / -es lookup against dict overlay and oracle
        if (lower.length() >= 4 && lower.endsWith("s")) {
            CandidateMatch singular = lookupSingular(lower, lower.length() - 1, "s", dictOverlay, oracle, defaultOracle);
            if (singular != null) {
                return singular;
            }
            if (lower.length() >= 5 && lower.endsWith("es")) {
                return lookupSingular(lower, lower.length() - 2, "es", dictOverlay, oracle, defaultOracle);
            }
        }
        return null;
    }

    private static CandidateMatch lookupSingular(
            String lower,
            int stemLen,
            String suffix,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            EnglishWordOracle defaultOracle
    ) {
        String stem = lower.substring(0, stemLen);
        if (stem.length() < MIN_INLINE_ENGLISH_LEN) {
            return null;
        }
        String ciDict = dictOverlay.lookupCaseInsensitive(stem);
        if (ciDict != null) {
            return new CandidateMatch(ciDict + suffix, true, false, false, 1.0, true);
        }
        Optional<String> oracleHit = oracle.lookupCanonical(stem);
        if (oracleHit.isEmpty()) {
            return null;
        }
        String baseCanonical = oracleHit.get();
        if (isAllUppercaseAscii(baseCanonical) && !ALLOWED_MINECRAFT_ACRONYMS.contains(stem)) {
            return null;
        }
        boolean inDefault = defaultOracle.lookupCanonical(stem).isPresent();
        double score = oracle.englishVsJapaneseScore(stem);
        return new CandidateMatch(baseCanonical + suffix, false, false, inDefault, score, true);
    }

    private static boolean shouldAcceptOracleSpan(
            String token,
            int i,
            int j,
            String word,
            String lower,
            CandidateMatch match,
            boolean isWholeToken,
            Function<String, String> romajiToHiragana
    ) {
        if (isWholeToken) {
            return match.inUserOrServer
                    || hasOddRomaji(lower, romajiToHiragana)
                    || (lower.length() >= MIN_INLINE_ENGLISH_LEN && match.oracleScore > MIN_WHOLE_TOKEN_ORACLE_SCORE);
        }

        // Reject open-vocab ALL-CAPS tokens (e.g. NEC, RAF, FORGED) inline when user typed lowercase
        if (!match.inUserOrServer && !hasUppercase(word)
                && isAllUppercaseAscii(match.canonical) && match.canonical.length() >= 2
                && !ALLOWED_MINECRAFT_ACRONYMS.contains(lower)) {
            return false;
        }

        int spanLen = j - i;
        if (spanLen < MIN_INLINE_ENGLISH_LEN) {
            return match.isExactDictMatch && hasUppercase(word) && isValidLeftBoundary(token, i, romajiToHiragana);
        }

        if (!isValidLeftBoundary(token, i, romajiToHiragana)) {
            return false;
        }

        // Shift-start uppercase or mid-token uppercase matching a known oracle/dict word
        if (isUppercaseAscii(token.charAt(i)) && isValidRightBoundary(token, j)) {
            return true;
        }

        // Odd chunk rule: leftover ASCII (internal/multi) or unattached l/x small kana
        String converted = romajiToHiragana.apply(lower);
        if (hasStrongOddChunk(lower, converted, romajiToHiragana)) {
            return true;
        }

        // Single trailing unconvertible consonant at a non-vowel, non-sokuon boundary
        if (hasSingleTrailingAscii(converted)) {
            if (j == token.length()) {
                return true;
            }
            char lastCh = Character.toLowerCase(lower.charAt(lower.length() - 1));
            char nextCh = Character.toLowerCase(token.charAt(j));
            if (!isVowelOrY(nextCh) && !isSokuonBoundary(lastCh, nextCh)) {
                return true;
            }
        }

        // English verb + Japanese suru conjugation suffix (e.g. sharesite, makesimasu, logindekinai)
        if (spanLen >= MIN_SURU_STEM_LEN && startsWithSuruSuffix(token, j)) {
            return true;
        }

        // Plural -s / -es when trailing boundary is clean (e.g. modswotameru, chunksgaderu)
        if (match.isPlural && isValidRightBoundary(token, j)) {
            if (j == token.length()) {
                return true;
            }
            char nextCh = Character.toLowerCase(token.charAt(j));
            if (!isVowelOrY(nextCh)) {
                return true;
            }
        }

        // Explicit user/server dict entry of sufficient length
        if (match.inUserOrServer && spanLen >= MIN_INLINE_DICT_LEN && isValidRightBoundary(token, j)) {
            return (match.isExactDictMatch && hasUppercase(word))
                    || hasOddRomaji(lower, romajiToHiragana)
                    || !isPureVowelEnding(lower);
        }

        return false;
    }

    private static boolean shouldAcceptUnregisteredCapitalizedSpan(
            String token,
            int i,
            int j,
            String word,
            String lower,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            EnglishWordOracle defaultOracle,
            Function<String, String> romajiToHiragana
    ) {
        if (!isValidLeftBoundary(token, i, romajiToHiragana) || !isValidRightBoundary(token, j)) {
            return false;
        }
        // Do not swallow an adjacent uppercase start in the middle of a CamelCase chain unless it's a valid hump
        if (j < token.length() && isLowercaseAscii(token.charAt(j - 1)) && isLowercaseAscii(token.charAt(j))) {
            // Only cut before lowercase tail if there is a clean odd-consonant boundary
            char lastCh = Character.toLowerCase(lower.charAt(lower.length() - 1));
            char nextCh = Character.toLowerCase(token.charAt(j));
            if (isVowel(lastCh) || (lastCh == 'n' && isVowelOrY(nextCh)) || isVowelOrY(nextCh)) {
                return false;
            }
        }

        boolean internalCamel = hasInternalCamelCase(word);
        if (lookupEnglishCandidate(word, lower, dictOverlay, oracle, defaultOracle) == null
                && hasKnownEnglishPrefix(token, i, j, dictOverlay, oracle, defaultOracle, romajiToHiragana)) {
            return false;
        }
        boolean odd = hasOddRomaji(lower, romajiToHiragana);

        // At token start: allow prefix splits (CamelCase or strong odd romaji) to compete in the DP.
        // Whole capitalized tokens without a prefix split (e.g. Konnichiwa, Mekanism, Xyzzy) are
        // unconditionally treated as English by the Sweet IME fallback in segmentAsciiToken.
        if (i == 0) {
            if (j < token.length()) {
                return internalCamel || (j - i >= 4
                        && hasStrongOddChunk(lower, romajiToHiragana.apply(lower), romajiToHiragana));
            }
            return false;
        }

        // Mid-token uppercase is a strong intentional English signal
        if (internalCamel || odd) {
            return true;
        }
        // Clean mid-token capitalized word ending at token end or before another uppercase hump
        return j == token.length() || isUppercaseAscii(token.charAt(j));
    }

    private static boolean hasKnownEnglishPrefix(
            String token,
            int spanStart,
            int spanEnd,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            EnglishWordOracle defaultOracle,
            Function<String, String> romajiToHiragana
    ) {
        for (int prefixEnd = spanStart + MIN_INLINE_ENGLISH_LEN; prefixEnd < spanEnd; prefixEnd++) {
            if (!isValidRightBoundary(token, prefixEnd)) {
                continue;
            }
            String word = token.substring(spanStart, prefixEnd);
            String lower = word.toLowerCase(Locale.ROOT);
            CandidateMatch match = lookupEnglishCandidate(word, lower, dictOverlay, oracle, defaultOracle);
            if (match != null
                    && (!isAllUppercaseAscii(match.canonical) || ALLOWED_MINECRAFT_ACRONYMS.contains(lower))
                    && shouldAcceptOracleSpan(
                    token, spanStart, prefixEnd, word, lower, match, false, romajiToHiragana)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Returns {@code true} if {@code lower} contains leftover unconvertible ASCII letters
     * OR unattached {@code l}/{@code x}-generated small kana.
     */
    static boolean hasOddRomaji(String lower, Function<String, String> romajiToHiragana) {
        return hasOddRomaji(lower, romajiToHiragana.apply(lower), romajiToHiragana);
    }

    private static boolean hasOddRomaji(
            String lower,
            String converted,
            Function<String, String> romajiToHiragana
    ) {
        for (int i = 0; i < converted.length(); i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                return true;
            }
        }
        return hasUnattachedSmallKana(converted) || hasOddLxSequence(lower, romajiToHiragana);
    }

    private static boolean hasStrongOddChunk(
            String lower,
            String converted,
            Function<String, String> romajiToHiragana
    ) {
        if (hasStrongUnconvertibleAscii(converted)) {
            return true;
        }
        return hasUnattachedSmallKana(converted) || hasOddLxSequence(lower, romajiToHiragana);
    }

    private static boolean hasUnattachedSmallKana(String hira) {
        for (int i = 0; i < hira.length(); i++) {
            char ch = hira.charAt(i);
            if (!isSmallKana(ch)) {
                continue;
            }
            char prev = i > 0 ? hira.charAt(i - 1) : 0;
            if (!isValidSmallKanaBase(prev, ch)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Detects standalone {@code l}/{@code x} small-kana romaji chunks directly on the ASCII
     * input so detection works even when {@code romajiToHiragana} uses a minimal table that
     * does not map {@code l}/{@code x} prefixes to small kana.
     */
    private static boolean hasOddLxSequence(String lower, Function<String, String> romajiToHiragana) {
        int len = lower.length();
        for (int i = 0; i < len - 1; i++) {
            char c = lower.charAt(i);
            if (c != 'l' && c != 'x') {
                continue;
            }
            char smallKana = matchLxSmallKana(lower, i + 1);
            if (smallKana == 0) {
                continue;
            }
            if (i == 0) {
                return true;
            }
            String prevHira = romajiToHiragana.apply(lower.substring(0, i));
            char prev = prevHira.isEmpty() ? 0 : prevHira.charAt(prevHira.length() - 1);
            if (!isValidSmallKanaBase(prev, smallKana)) {
                return true;
            }
        }
        return false;
    }

    private static char matchLxSmallKana(String s, int idx) {
        char next = s.charAt(idx);
        if (next == 'a') {
            return 'ぁ';
        }
        if (next == 'i') {
            return 'ぃ';
        }
        if (next == 'u') {
            return 'ぅ';
        }
        if (next == 'e') {
            return 'ぇ';
        }
        if (next == 'o') {
            return 'ぉ';
        }
        if (idx + 1 < s.length()) {
            char next2 = s.charAt(idx + 1);
            if (next == 'y') {
                if (next2 == 'a') {
                    return 'ゃ';
                }
                if (next2 == 'u') {
                    return 'ゅ';
                }
                if (next2 == 'o') {
                    return 'ょ';
                }
            } else if (next == 'w' && next2 == 'a') {
                return 'ゎ';
            }
        }
        return 0;
    }

    private static boolean isSmallKana(char ch) {
        return switch (ch) {
            case 'ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ', 'ゃ', 'ゅ', 'ょ', 'ゎ' -> true;
            default -> false;
        };
    }

    private static boolean isValidSmallKanaBase(char prev, char smallKana) {
        if (prev == 0) {
            return false;
        }
        if (prev == 'ー') {
            return true;
        }
        return switch (smallKana) {
            case 'ぁ' -> prev == 'あ' || isCommonSmallVowelBase(prev);
            case 'ぃ' -> prev == 'い' || isCommonSmallVowelBase(prev);
            case 'ぅ' -> prev == 'う' || isCommonSmallVowelBase(prev);
            case 'ぇ' -> prev == 'え' || isCommonSmallVowelBase(prev);
            case 'ぉ' -> prev == 'お' || isCommonSmallVowelBase(prev);
            case 'ゃ', 'ゅ', 'ょ' -> switch (prev) {
                case 'き', 'ぎ', 'し', 'じ', 'ち', 'ぢ', 'に', 'ひ', 'び', 'ぴ', 'み', 'り', 'て', 'で', 'ふ', 'ゔ' -> true;
                default -> false;
            };
            case 'ゎ' -> prev == 'く' || prev == 'ぐ';
            default -> false;
        };
    }

    private static boolean isCommonSmallVowelBase(char prev) {
        return switch (prev) {
            case 'て', 'で', 'ふ', 'う', 'ゔ', 'す', 'ず', 'つ', 'ち', 'し', 'じ', 'く', 'ぐ', 'と', 'ど' -> true;
            default -> false;
        };
    }

    private static boolean hasStrongUnconvertibleAscii(String converted) {
        int asciiCount = 0;
        for (int i = 0; i < converted.length(); i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                asciiCount++;
                if (asciiCount >= 2 || i < converted.length() - 1) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean hasSingleTrailingAscii(String converted) {
        if (converted.isEmpty()) {
            return false;
        }
        char last = converted.charAt(converted.length() - 1);
        if (!isAsciiLetter(last)) {
            return false;
        }
        for (int i = 0; i < converted.length() - 1; i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean startsWithSuruSuffix(String token, int j) {
        int remaining = token.length() - j;
        for (String suffix : SURU_SUFFIXES) {
            if (remaining >= suffix.length() && token.regionMatches(true, j, suffix, 0, suffix.length())) {
                return true;
            }
        }
        return false;
    }

    private static boolean isLaughter(String lower) {
        if (lower.isEmpty()) {
            return false;
        }
        boolean allW = true;
        for (int i = 0; i < lower.length(); i++) {
            if (lower.charAt(i) != 'w') {
                allW = false;
                break;
            }
        }
        if (allW) {
            return true;
        }
        if (lower.length() >= 4) {
            int start = lower.charAt(0) == 'a' ? 1 : 0;
            boolean ok = true;
            int count = 0;
            for (int i = start; i < lower.length(); i++) {
                char expected = ((i - start) % 2 == 0) ? 'h' : 'a';
                if (lower.charAt(i) != expected) {
                    ok = false;
                    break;
                }
                count++;
            }
            return ok && count >= 4;
        }
        return false;
    }

    private static String preserveShiftCasing(String word, String canonical, boolean inUserOrServer) {
        if (!inUserOrServer && isShiftCapitalized(word) && isAllLowercaseAscii(canonical)) {
            return Character.toUpperCase(canonical.charAt(0)) + canonical.substring(1);
        }
        return canonical;
    }

    private static boolean isShiftCapitalized(String word) {
        if (word.length() < 2 || !isUppercaseAscii(word.charAt(0))) {
            return false;
        }
        for (int i = 1; i < word.length(); i++) {
            if (!isLowercaseAscii(word.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasInternalCamelCase(String word) {
        boolean seenLower = false;
        for (int i = 1; i < word.length(); i++) {
            char c = word.charAt(i);
            if (isLowercaseAscii(c)) {
                seenLower = true;
            } else if (isUppercaseAscii(c) && seenLower) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasUppercaseInside(String token, int fromInclusive, int toExclusive) {
        for (int k = fromInclusive; k < toExclusive; k++) {
            if (isUppercaseAscii(token.charAt(k))) {
                return true;
            }
        }
        return false;
    }

    private static int matchUrlEnd(String input, int i) {
        if (!startsWithIgnoreCase(input, i, "https://")
                && !startsWithIgnoreCase(input, i, "http://")
                && !startsWithIgnoreCase(input, i, "www.")) {
            return i;
        }
        int end = i;
        int len = input.length();
        while (end < len && !Character.isWhitespace(input.charAt(end))) {
            end++;
        }
        return end;
    }

    private static int matchMentionEnd(String input, int i) {
        if (input.charAt(i) != '@') {
            return i;
        }
        if (i > 0 && isAsciiAlnumOrUnderscore(input.charAt(i - 1))) {
            return i;
        }
        int end = i + 1;
        int len = input.length();
        while (end < len && isAsciiAlnumOrUnderscore(input.charAt(end))) {
            end++;
        }
        return (end - (i + 1) >= 2) ? end : i;
    }

    private static int matchVersionEnd(String input, int i) {
        int len = input.length();
        char c = input.charAt(i);
        int pos = i;
        if (c == 'v' || c == 'V') {
            if (i > 0 && isAsciiAlnumOrUnderscore(input.charAt(i - 1))) {
                return i;
            }
            pos++;
            if (pos >= len || !isAsciiDigit(input.charAt(pos))) {
                return i;
            }
        } else if (isAsciiDigit(c)) {
            if (i > 0 && (isAsciiAlnumOrUnderscore(input.charAt(i - 1)) || input.charAt(i - 1) == '.')) {
                return i;
            }
        } else {
            return i;
        }

        // Major digits
        while (pos < len && isAsciiDigit(input.charAt(pos))) {
            pos++;
        }
        // Required .minor
        if (pos + 1 >= len || input.charAt(pos) != '.' || !isAsciiDigit(input.charAt(pos + 1))) {
            return i;
        }
        pos++;
        while (pos < len && isAsciiDigit(input.charAt(pos))) {
            pos++;
        }
        // Optional .patch
        if (pos + 1 < len && input.charAt(pos) == '.' && isAsciiDigit(input.charAt(pos + 1))) {
            pos++;
            while (pos < len && isAsciiDigit(input.charAt(pos))) {
                pos++;
            }
        }
        // Optional -prerelease
        if (pos + 1 < len && input.charAt(pos) == '-' && isVersionPreReleaseChar(input.charAt(pos + 1))) {
            pos++;
            while (pos < len && isVersionPreReleaseChar(input.charAt(pos))) {
                pos++;
            }
            while (pos > i && input.charAt(pos - 1) == '.') {
                pos--;
            }
        }
        return pos;
    }

    private static int matchFilenameOrDomainEnd(String input, int i) {
        char c = input.charAt(i);
        if (!isFilenameBodyChar(c)) {
            return i;
        }
        if (i > 0 && isAsciiAlnumOrUnderscore(input.charAt(i - 1))) {
            return i;
        }
        int len = input.length();
        int end = i;
        int lastValidEnd = i;
        while (end < len) {
            int labelStart = end;
            while (end < len && isFilenameBodyChar(input.charAt(end))) {
                end++;
            }
            if (end == labelStart) {
                break;
            }
            if (end < len && input.charAt(end) == '.') {
                int extStart = end + 1;
                int extEnd = extStart;
                while (extEnd < len && isAsciiAlnum(input.charAt(extEnd))) {
                    extEnd++;
                }
                if (extEnd > extStart) {
                    String ext = input.substring(extStart, extEnd).toLowerCase(Locale.ROOT);
                    boolean cleanTail = extEnd == len || !isAsciiAlnum(input.charAt(extEnd));
                    if (cleanTail && PROTECTED_EXTENSIONS.contains(ext)) {
                        lastValidEnd = extEnd;
                    }
                    end = extStart;
                    continue;
                }
            }
            break;
        }
        return lastValidEnd;
    }

    private static int matchSnakeCaseEnd(String input, int i) {
        if (!isAsciiLetter(input.charAt(i))) {
            return i;
        }
        if (i > 0 && isAsciiAlnumOrUnderscore(input.charAt(i - 1))) {
            return i;
        }
        int len = input.length();
        int pos = i + 1;
        while (pos < len && isAsciiAlnum(input.charAt(pos))) {
            pos++;
        }
        if (pos >= len || input.charAt(pos) != '_') {
            return i;
        }
        int afterUnderscore = pos + 1;
        if (afterUnderscore >= len || !isAsciiAlnumOrUnderscore(input.charAt(afterUnderscore))) {
            return i;
        }
        pos = afterUnderscore;
        while (pos < len && isAsciiAlnumOrUnderscore(input.charAt(pos))) {
            pos++;
        }
        return pos;
    }

    private static boolean startsWithIgnoreCase(String input, int offset, String prefix) {
        return input.regionMatches(true, offset, prefix, 0, prefix.length());
    }

    private static boolean isValidLeftBoundary(
            String token,
            int i,
            Function<String, String> romajiToHiragana
    ) {
        if (i == 0) {
            return true;
        }
        char prev = Character.toLowerCase(token.charAt(i - 1));
        char curr = Character.toLowerCase(token.charAt(i));
        if (isVowel(prev)) {
            return true;
        }
        if (prev == 'n') {
            return !isVowelOrY(curr);
        }
        String prefix = token.substring(0, i).toLowerCase(Locale.ROOT);
        String prefixHira = romajiToHiragana.apply(prefix);
        if (prefixHira.isEmpty() || !isAsciiLetter(prefixHira.charAt(prefixHira.length() - 1))) {
            return true;
        }
        if (prev == curr) {
            return false;
        }
        if ((prev == 't' && curr == 's')
                || (prev == 's' && curr == 'h')
                || (prev == 'c' && curr == 'h')
                || (prev == 't' && curr == 'c')) {
            return false;
        }
        return !(curr == 'y' && isYoonConsonant(prev));
    }

    private static boolean isValidRightBoundary(String token, int j) {
        if (j >= token.length()) {
            return true;
        }
        char prev = Character.toLowerCase(token.charAt(j - 1));
        char next = Character.toLowerCase(token.charAt(j));
        if (prev == 'n' && isVowelOrY(next)) {
            return false;
        }
        if (isSokuonBoundary(prev, next)) {
            return false;
        }
        if ((prev == 't' && next == 's')
                || (prev == 's' && next == 'h')
                || (prev == 'c' && next == 'h')
                || (prev == 't' && next == 'c')) {
            return false;
        }
        return !(next == 'y' && isYoonConsonant(prev));
    }

    private static boolean isSokuonBoundary(char last, char next) {
        return last == next && (last == 'k' || last == 's' || last == 't' || last == 'p' || last == 'c');
    }

    private static boolean isYoonConsonant(char c) {
        return switch (c) {
            case 'k', 's', 't', 'n', 'h', 'm', 'r', 'g', 'z', 'd', 'b', 'p', 'f', 'j' -> true;
            default -> false;
        };
    }

    private static boolean isPureVowelEnding(String lower) {
        return !lower.isEmpty() && isVowel(lower.charAt(lower.length() - 1));
    }

    private static boolean isVowel(char c) {
        char lc = Character.toLowerCase(c);
        return lc == 'a' || lc == 'i' || lc == 'u' || lc == 'e' || lc == 'o';
    }

    private static boolean isVowelOrY(char c) {
        char lc = Character.toLowerCase(c);
        return isVowel(lc) || lc == 'y';
    }

    private static boolean isAsciiLetter(char c) {
        return isLowercaseAscii(c) || isUppercaseAscii(c);
    }

    private static boolean isLowercaseAscii(char c) {
        return c >= 'a' && c <= 'z';
    }

    private static boolean isUppercaseAscii(char c) {
        return c >= 'A' && c <= 'Z';
    }

    private static boolean isAsciiDigit(char c) {
        return c >= '0' && c <= '9';
    }

    private static boolean isAsciiAlnum(char c) {
        return isAsciiLetter(c) || isAsciiDigit(c);
    }

    private static boolean isAsciiAlnumOrUnderscore(char c) {
        return isAsciiAlnum(c) || c == '_';
    }

    private static boolean isFilenameBodyChar(char c) {
        return isAsciiAlnumOrUnderscore(c) || c == '-';
    }

    private static boolean isVersionPreReleaseChar(char c) {
        return isAsciiAlnum(c) || c == '.';
    }

    private static boolean isAllAsciiLetters(String s) {
        if (s == null || s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            if (!isAsciiLetter(s.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasUppercase(String s) {
        for (int i = 0; i < s.length(); i++) {
            if (isUppercaseAscii(s.charAt(i))) {
                return true;
            }
        }
        return false;
    }

    private static boolean isAllUppercaseAscii(String s) {
        if (s == null || s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            if (!isUppercaseAscii(s.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean isAllLowercaseAscii(String s) {
        if (s == null || s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            if (!isLowercaseAscii(s.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static void appendSegment(
            List<Segment> out,
            boolean isEnglish,
            String text,
            boolean mergeCamelCase
    ) {
        if (text.isEmpty()) {
            return;
        }
        if (!out.isEmpty()) {
            Segment last = out.get(out.size() - 1);
            if (!isEnglish && !last.isEnglish()) {
                out.set(out.size() - 1, new Segment(false, last.text() + text));
                return;
            }
            if (mergeCamelCase && isEnglish && last.isEnglish()
                    && isUppercaseAscii(text.charAt(0))
                    && isAllAsciiLetters(last.text())
                    && isAllAsciiLetters(text)) {
                out.set(out.size() - 1, new Segment(true, last.text() + text));
                return;
            }
        }
        out.add(new Segment(isEnglish, text));
    }

    private record CandidateMatch(
            String canonical,
            boolean inUserOrServer,
            boolean isExactDictMatch,
            boolean inDefaultOracle,
            double oracleScore,
            boolean isPlural
    ) {
    }

    private static final class DictOverlay {
        private static final DictOverlay EMPTY = new DictOverlay(Map.of(), Map.of(), 0);

        private final Map<String, String> exact;
        private final Map<String, String> caseInsensitive;
        private final int maxKeyLen;

        private DictOverlay(Map<String, String> exact, Map<String, String> caseInsensitive, int maxKeyLen) {
            this.exact = exact;
            this.caseInsensitive = caseInsensitive;
            this.maxKeyLen = maxKeyLen;
        }

        static DictOverlay from(Map<String, String> userDict, Map<String, String> serverDict) {
            boolean emptyUser = userDict == null || userDict.isEmpty();
            boolean emptyServer = serverDict == null || serverDict.isEmpty();
            if (emptyUser && emptyServer) {
                return EMPTY;
            }
            Map<String, String> exact = new HashMap<>();
            Map<String, String> ci = new HashMap<>();
            int maxLen = 0;
            if (!emptyServer) {
                maxLen = ingest(serverDict, exact, ci, maxLen);
            }
            if (!emptyUser) {
                maxLen = ingest(userDict, exact, ci, maxLen);
            }
            if (exact.isEmpty()) {
                return EMPTY;
            }
            return new DictOverlay(exact, ci, maxLen);
        }

        private static int ingest(
                Map<String, String> source,
                Map<String, String> exact,
                Map<String, String> ci,
                int maxLen
        ) {
            for (Map.Entry<String, String> entry : source.entrySet()) {
                String key = entry.getKey();
                String value = entry.getValue();
                if (value == null || value.isEmpty() || !isAllAsciiLetters(key)) {
                    continue;
                }
                exact.put(key, value);
                ci.put(key.toLowerCase(Locale.ROOT), value);
                maxLen = Math.max(maxLen, key.length());
            }
            return maxLen;
        }

        String lookupExact(String word) {
            return exact.get(word);
        }

        String lookupCaseInsensitive(String lower) {
            return caseInsensitive.get(lower);
        }

        int maxKeyLength() {
            return maxKeyLen;
        }
    }
}
