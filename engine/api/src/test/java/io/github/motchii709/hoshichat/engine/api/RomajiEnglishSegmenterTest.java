package io.github.motchii709.hoshichat.engine.api;

import io.github.motchii709.hoshichat.engine.api.RomajiEnglishSegmenter.Segment;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RomajiEnglishSegmenterTest {
    private static final Map<String, String> ROMAJI_TABLE = buildRomajiTable();
    private static final EnglishWordOracle ORACLE = EnglishWordOracle.defaultMinecraftOracle();

    @Test
    void segmentsMixedMinecraftChatInputs() {
        assertEquals(
                List.of(new Segment(true, "Minecraft"), new Segment(false, "hatanosii")),
                segment("minecrafthatanosii")
        );
        assertEquals(
                List.of(
                        new Segment(true, "Forge"),
                        new Segment(false, "de"),
                        new Segment(true, "Mod"),
                        new Segment(false, "woireru")
                ),
                segment("forgedemodwoireru")
        );
        assertEquals(
                List.of(
                        new Segment(true, "GitHub"),
                        new Segment(false, "ni"),
                        new Segment(true, "push"),
                        new Segment(false, "suru")
                ),
                segment("githubnipushsuru")
        );
        assertEquals(
                List.of(new Segment(true, "Discord"), new Segment(false, "dehanasou")),
                segment("discorddehanasou")
        );
        assertEquals(
                List.of(new Segment(true, "Minecraft"), new Segment(false, "deasobu")),
                segment("minecraftdeasobu")
        );
    }

    @Test
    void keepsPureJapaneseRomajiIntact() {
        List<String> pureJapanese = List.of(
                "modoru",
                "modosu",
                "modotta",
                "konnichiha",
                "kyouhaiitenkidesune",
                "arigatou",
                "ashita",
                "tanosii",
                "mitsume",
                "mitsumedekonbatto",
                "settei",
                "itchatta"
        );
        for (String input : pureJapanese) {
            assertEquals(
                    List.of(new Segment(false, input)),
                    segment(input),
                    "Unexpected split for pure Japanese input: " + input
            );
        }
    }

    @Test
    void preservesMinecraftFormattingCodes() {
        assertEquals(
                List.of(
                        new Segment(false, "§a "),
                        new Segment(true, "Minecraft"),
                        new Segment(false, "hatanosii")
                ),
                segment("§a minecrafthatanosii")
        );
        assertEquals(
                List.of(
                        new Segment(false, "§a"),
                        new Segment(true, "Minecraft"),
                        new Segment(false, "hatanosii")
                ),
                segment("§aminecrafthatanosii")
        );
    }

    @Test
    void convertSegmentedPassesRollingContextAndPreservesFormatting() {
        List<String> seenPairs = new ArrayList<>();
        String result = RomajiEnglishSegmenter.convertSegmented(
                "minecrafthatanosii",
                "",
                Map.of(),
                Map.of(),
                ORACLE,
                RomajiEnglishSegmenterTest::romajiToHiragana,
                (hira, ctx) -> {
                    seenPairs.add(hira + "|" + ctx);
                    if ("はたのしい".equals(hira) && "Minecraft".equals(ctx)) {
                        return "は楽しい";
                    }
                    return hira;
                }
        );
        assertEquals("Minecraftは楽しい", result);
        assertEquals(List.of("はたのしい|Minecraft"), seenPairs);

        String formattedResult = RomajiEnglishSegmenter.convertSegmented(
                "§a minecrafthatanosii",
                "",
                Map.of(),
                Map.of(),
                ORACLE,
                RomajiEnglishSegmenterTest::romajiToHiragana,
                (hira, ctx) -> "はたのしい".equals(hira) && "Minecraft".equals(ctx) ? "は楽しい" : hira
        );
        assertEquals("§a Minecraftは楽しい", formattedResult);

        String multiWord = RomajiEnglishSegmenter.convertSegmented(
                "forgedemodwoireru",
                "",
                Map.of(),
                Map.of(),
                ORACLE,
                RomajiEnglishSegmenterTest::romajiToHiragana,
                (hira, ctx) -> switch (hira) {
                    case "で" -> "で";
                    case "をいれる" -> "Mod".equals(ctx) || ctx.endsWith("Mod") ? "を入れる" : hira;
                    default -> hira;
                }
        );
        assertEquals("ForgeでModを入れる", multiWord);
    }

    @Test
    void prefersLongestMatchAndSupportsDictionariesAndCompositeOracles() {
        assertEquals(List.of(new Segment(true, "NeoForge")), segment("neoforge"));
        assertEquals(List.of(new Segment(true, "modpack")), segment("modpack"));
        assertEquals(List.of(new Segment(true, "Enderman")), segment("enderman"));
        assertEquals(List.of(new Segment(true, "crafting")), segment("crafting"));

        // mitsume must stay excluded from default oracle
        assertTrue(ORACLE.lookupCanonical("mitsume").isEmpty());
        assertTrue(ORACLE.lookupCanonical("minecraft").isPresent());
        assertEquals("Minecraft", ORACLE.lookupCanonical("minecraft").get());
        assertTrue(ORACLE.englishVsJapaneseScore("minecraft") > 0.15);

        // userDict takes precedence over serverDict
        List<Segment> custom = RomajiEnglishSegmenter.segment(
                "HoshiChatdeasobu",
                Map.of("HoshiChat", "HoshiChat"),
                Map.of("hoshichat", "hoshichat"),
                ORACLE,
                RomajiEnglishSegmenterTest::romajiToHiragana
        );
        assertEquals(
                List.of(new Segment(true, "HoshiChat"), new Segment(false, "deasobu")),
                custom
        );

        EnglishWordOracle priority = new EnglishWordOracle() {
            @Override
            public Optional<String> lookupCanonical(String lowerWord) {
                return "customword".equals(lowerWord) ? Optional.of("CustomWord") : Optional.empty();
            }

            @Override
            public double englishVsJapaneseScore(String lowerWord) {
                return "customword".equals(lowerWord) ? 0.9 : 0.0;
            }
        };
        EnglishWordOracle composite = EnglishWordOracle.composite(null, priority, ORACLE);
        assertEquals(Optional.of("CustomWord"), composite.lookupCanonical("customword"));
        assertEquals(Optional.of("Forge"), composite.lookupCanonical("forge"));
        assertFalse(composite.lookupCanonical("mitsume").isPresent());
        assertTrue(RomajiEnglishSegmenter.segment("", Map.of(), Map.of(), composite, RomajiEnglishSegmenterTest::romajiToHiragana).isEmpty());
    }

    @Test
    void standaloneEnglishTokensWorkWithAndWithoutUnconvertibleAscii() {
        assertEquals(List.of(new Segment(true, "Java")), segment("java"));
        assertEquals(List.of(new Segment(true, "Mod")), segment("mod"));
        assertEquals(List.of(new Segment(true, "Minecraft")), segment("minecraft"));
    }

    @Test
    void rejectsShortOpenVocabAcronymsAndPrefersLongerEnglishWord() {
        Map<String, String> noisyDict = Map.of(
                "minecraft", "Minecraft",
                "nec", "NEC",
                "raf", "RAF",
                "that", "that"
        );
        EnglishWordOracle noisyOracle = new EnglishWordOracle() {
            @Override
            public Optional<String> lookupCanonical(String lowerWord) {
                return Optional.ofNullable(noisyDict.get(lowerWord));
            }

            @Override
            public double englishVsJapaneseScore(String lowerWord) {
                return noisyDict.containsKey(lowerWord) ? 1.0 : 0.0;
            }
        };
        List<Segment> segs = RomajiEnglishSegmenter.segment(
                "minecrafthatanosii",
                Map.of(),
                Map.of(),
                noisyOracle,
                RomajiEnglishSegmenterTest::romajiToHiragana
        );
        assertEquals(
                List.of(new Segment(true, "Minecraft"), new Segment(false, "hatanosii")),
                segs
        );
    }

    @Test
    void rejectsLongAllCapsAndPrefersCuratedForgeOverForged() {
        Map<String, String> noisyDict = Map.of(
                "forge", "Forge",
                "forged", "FORGED",
                "mod", "Mod"
        );
        EnglishWordOracle noisyOracle = new EnglishWordOracle() {
            @Override
            public Optional<String> lookupCanonical(String lowerWord) {
                return Optional.ofNullable(noisyDict.get(lowerWord));
            }

            @Override
            public double englishVsJapaneseScore(String lowerWord) {
                return noisyDict.containsKey(lowerWord) ? 1.0 : 0.0;
            }
        };
        List<Segment> segs = RomajiEnglishSegmenter.segment(
                "forgedemodwoireru",
                Map.of(),
                Map.of(),
                noisyOracle,
                RomajiEnglishSegmenterTest::romajiToHiragana
        );
        assertEquals(
                List.of(
                        new Segment(true, "Forge"),
                        new Segment(false, "de"),
                        new Segment(true, "Mod"),
                        new Segment(false, "woireru")
                ),
                segs
        );
    }

    @Test
    void detectsOddSmallKanaChunksFromLAndX() {
        assertEquals(
                List.of(new Segment(true, "login"), new Segment(false, "dekinai")),
                segment("logindekinai")
        );
        assertEquals(
                List.of(new Segment(true, "lava"), new Segment(false, "niotita")),
                segment("lavaniotita")
        );
        assertEquals(
                List.of(new Segment(true, "Linux"), new Segment(false, "deugoku")),
                segment("linuxdeugoku")
        );
        assertEquals(
                List.of(new Segment(true, "block"), new Segment(false, "wooku")),
                segment("blockwooku")
        );
        assertTrue(RomajiEnglishSegmenter.hasOddRomaji("login", RomajiEnglishSegmenterTest::romajiToHiragana));
        assertTrue(RomajiEnglishSegmenter.hasOddRomaji("lava", RomajiEnglishSegmenterTest::romajiToHiragana));
        assertTrue(RomajiEnglishSegmenter.hasOddRomaji("loop", RomajiEnglishSegmenterTest::romajiToHiragana));
        assertTrue(RomajiEnglishSegmenter.hasOddRomaji("local", RomajiEnglishSegmenterTest::romajiToHiragana));
        // Valid attached small-kana romaji (te + xi = てぃ, de + li = でぃ) must NOT be flagged
        assertFalse(RomajiEnglishSegmenter.hasOddRomaji("texi", RomajiEnglishSegmenterTest::romajiToHiragana));
        assertFalse(RomajiEnglishSegmenter.hasOddRomaji("deli", RomajiEnglishSegmenterTest::romajiToHiragana));
    }

    @Test
    void handlesShiftCapitalizationAndCamelCaseUnconditionally() {
        assertEquals(
                List.of(new Segment(true, "Google"), new Segment(false, "hakensaku")),
                segment("Googlehakensaku")
        );
        assertEquals(
                List.of(new Segment(true, "CreateMod"), new Segment(false, "tsukau")),
                segment("CreateModtsukau")
        );
        assertEquals(
                List.of(new Segment(true, "Krapfen"), new Segment(false, "tabetai")),
                segment("Krapfentabetai")
        );
        assertEquals(
                List.of(
                        new Segment(false, "kyouha"),
                        new Segment(true, "GitHub"),
                        new Segment(false, "de")
                ),
                segment("kyouhaGitHubde")
        );
        // Sweet IME rule: ANY token starting with [A-Z] without an English+Japanese split stays English
        assertEquals(List.of(new Segment(true, "Konnichiwa")), segment("Konnichiwa"));
        assertEquals(List.of(new Segment(false, "konnichiwa")), segment("konnichiwa"));
        assertEquals(List.of(new Segment(true, "Arigatou")), segment("Arigatou"));
        assertEquals(List.of(new Segment(true, "Mekanism")), segment("Mekanism"));
        assertEquals(List.of(new Segment(true, "Xyzzy")), segment("Xyzzy"));
        assertEquals(List.of(new Segment(true, "Kyouhaiitenkidesune")), segment("Kyouhaiitenkidesune"));
    }

    @Test
    void handlesSuruConjugationsPluralsAndLaughterGuard() {
        assertEquals(
                List.of(new Segment(true, "share"), new Segment(false, "site")),
                segment("sharesite")
        );
        assertEquals(
                List.of(new Segment(true, "push"), new Segment(false, "sita")),
                segment("pushsita")
        );
        assertEquals(
                List.of(new Segment(true, "make"), new Segment(false, "simasu")),
                segment("makesimasu")
        );
        assertEquals(
                List.of(new Segment(true, "Mods"), new Segment(false, "wotameru")),
                segment("modswotameru")
        );
        // Plural derived dynamically from singular-only oracle
        EnglishWordOracle singularOnly = new EnglishWordOracle() {
            @Override
            public Optional<String> lookupCanonical(String lowerWord) {
                return "chunk".equals(lowerWord) ? Optional.of("chunk") : Optional.empty();
            }

            @Override
            public double englishVsJapaneseScore(String lowerWord) {
                return "chunk".equals(lowerWord) ? 0.8 : 0.0;
            }
        };
        assertEquals(
                List.of(new Segment(true, "chunks"), new Segment(false, "ga")),
                RomajiEnglishSegmenter.segment("chunksga", Map.of(), Map.of(), singularOnly, RomajiEnglishSegmenterTest::romajiToHiragana)
        );
        // Laughter guard
        assertEquals(List.of(new Segment(false, "wwww")), segment("wwww"));
        assertEquals(List.of(new Segment(false, "www")), segment("www"));
        assertEquals(List.of(new Segment(false, "hahaha")), segment("hahaha"));
    }

    @Test
    void protectsUrlsFilenamesVersionsMentionsSnakeCaseAndBackticks() {
        assertEquals(
                List.of(
                        new Segment(true, "https://github.com/motchii709/hoshichat"),
                        new Segment(false, " womite")
                ),
                segment("https://github.com/motchii709/hoshichat womite")
        );
        assertEquals(
                List.of(
                        new Segment(true, "config.toml"),
                        new Segment(false, " no "),
                        new Segment(true, "v1.20.1"),
                        new Segment(false, " de "),
                        new Segment(true, "@motchii709"),
                        new Segment(false, " ga "),
                        new Segment(true, "server_dictionary"),
                        new Segment(false, " wo miru")
                ),
                segment("config.toml no v1.20.1 de @motchii709 ga server_dictionary wo miru")
        );
        assertEquals(
                List.of(
                        new Segment(true, "xyzzy"),
                        new Segment(false, " wotsukau")
                ),
                segment("`xyzzy` wotsukau")
        );
    }

    @Test
    void supportsFromModNamesOracleAndJapaneseWordOracleViterbi() {
        EnglishWordOracle modOracle = EnglishWordOracle.fromModNames(List.of(
                "Mekanism",
                "Botania",
                "GregTech",
                "Applied Energistics 2",
                "Ars Nouveau",
                "mitsume",
                "better",
                "core"
        ));
        assertEquals(Optional.of("Mekanism"), modOracle.lookupCanonical("mekanism"));
        assertEquals(Optional.of("Botania"), modOracle.lookupCanonical("botania"));
        assertEquals(Optional.of("GregTech"), modOracle.lookupCanonical("gregtech"));
        assertEquals(Optional.of("AppliedEnergistics"), modOracle.lookupCanonical("appliedenergistics"));
        assertEquals(Optional.of("ArsNouveau"), modOracle.lookupCanonical("arsnouveau"));
        assertTrue(modOracle.lookupCanonical("mitsume").isEmpty());
        assertTrue(modOracle.lookupCanonical("better").isEmpty());
        assertTrue(modOracle.lookupCanonical("core").isEmpty());
        assertTrue(modOracle.englishVsJapaneseScore("mekanism") > 0.5);

        assertEquals(
                List.of(new Segment(true, "Mekanism"), new Segment(false, "nohatsudennki")),
                RomajiEnglishSegmenter.segment(
                        "mekanismnohatsudennki",
                        Map.of(),
                        Map.of(),
                        modOracle,
                        RomajiEnglishSegmenterTest::romajiToHiragana
                )
        );

        // External JapaneseWordOracle keeps valid Japanese words intact in Viterbi lattice
        JapaneseWordOracle jpOracle = reading -> Set.of("もどる", "せってい", "は", "たのしい").contains(reading);
        assertEquals(
                List.of(new Segment(false, "modoru")),
                RomajiEnglishSegmenter.segment("modoru", Map.of(), Map.of(), ORACLE, jpOracle, RomajiEnglishSegmenterTest::romajiToHiragana)
        );
        assertEquals(
                List.of(new Segment(true, "Minecraft"), new Segment(false, "hatanosii")),
                RomajiEnglishSegmenter.segment("minecrafthatanosii", Map.of(), Map.of(), ORACLE, jpOracle, RomajiEnglishSegmenterTest::romajiToHiragana)
        );
        assertFalse(JapaneseWordOracle.empty().containsReading("もどる"));
    }

    @Test
    void convertsEachJapaneseLatticeCandidateOnce() {
        int[] kaConversions = {0};
        List<Segment> segments = RomajiEnglishSegmenter.segment(
                "kana",
                Map.of(),
                Map.of(),
                ORACLE,
                input -> {
                    if (input.equals("ka")) {
                        kaConversions[0]++;
                    }
                    return romajiToHiragana(input);
                }
        );

        assertEquals(List.of(new Segment(false, "kana")), segments);
        assertEquals(1, kaConversions[0]);
    }

    private static List<Segment> segment(String input) {
        return RomajiEnglishSegmenter.segment(
                input,
                Map.of(),
                Map.of(),
                ORACLE,
                RomajiEnglishSegmenterTest::romajiToHiragana
        );
    }

    private static String romajiToHiragana(String input) {
        String s = input.toLowerCase(Locale.ROOT);
        StringBuilder out = new StringBuilder();
        int i = 0;
        while (i < s.length()) {
            // Double consonant (sokuon)
            if (i + 1 < s.length()) {
                char c1 = s.charAt(i);
                char c2 = s.charAt(i + 1);
                if (c1 == c2 && isSokuon(c1)) {
                    out.append('っ');
                    i++;
                    continue;
                }
                if (c1 == 't' && c2 == 'c' && i + 2 < s.length() && s.charAt(i + 2) == 'h') {
                    out.append('っ');
                    i++;
                    continue;
                }
                if (c1 == 'n' && c2 == 'n' && i + 2 < s.length() && isVowelOrY(s.charAt(i + 2))) {
                    out.append('ん');
                    i++;
                    continue;
                }
            }
            boolean matched = false;
            for (int len = 3; len >= 1; len--) {
                if (i + len > s.length()) {
                    continue;
                }
                String sub = s.substring(i, i + len);
                String kana = ROMAJI_TABLE.get(sub);
                if (kana != null) {
                    out.append(kana);
                    i += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                char c = s.charAt(i);
                if (c == 'n' && (i + 1 == s.length() || !isVowelOrY(s.charAt(i + 1)))) {
                    out.append('ん');
                } else {
                    out.append(c);
                }
                i++;
            }
        }
        return out.toString();
    }

    private static boolean isSokuon(char c) {
        return c == 'k' || c == 's' || c == 't' || c == 'p' || c == 'c';
    }

    private static boolean isVowelOrY(char c) {
        return c == 'a' || c == 'i' || c == 'u' || c == 'e' || c == 'o' || c == 'y';
    }

    private static Map<String, String> buildRomajiTable() {
        Map<String, String> m = new LinkedHashMap<>();
        // Vowels
        m.put("a", "あ"); m.put("i", "い"); m.put("u", "う"); m.put("e", "え"); m.put("o", "お");
        // K
        m.put("ka", "か"); m.put("ki", "き"); m.put("ku", "く"); m.put("ke", "け"); m.put("ko", "こ");
        m.put("kya", "きゃ"); m.put("kyu", "きゅ"); m.put("kyo", "きょ");
        // S
        m.put("sa", "さ"); m.put("si", "し"); m.put("shi", "し"); m.put("su", "す"); m.put("se", "せ"); m.put("so", "そ");
        m.put("sha", "しゃ"); m.put("shu", "しゅ"); m.put("sho", "しょ");
        m.put("sya", "しゃ"); m.put("syu", "しゅ"); m.put("syo", "しょ");
        // T
        m.put("ta", "た"); m.put("ti", "ち"); m.put("chi", "ち"); m.put("tu", "つ"); m.put("tsu", "つ"); m.put("te", "て"); m.put("to", "と");
        m.put("cha", "ちゃ"); m.put("chu", "ちゅ"); m.put("cho", "ちょ");
        m.put("tya", "ちゃ"); m.put("tyu", "ちゅ"); m.put("tyo", "ちょ");
        // N
        m.put("na", "な"); m.put("ni", "に"); m.put("nu", "ぬ"); m.put("ne", "ね"); m.put("no", "の");
        m.put("nya", "にゃ"); m.put("nyu", "にゅ"); m.put("nyo", "にょ");
        m.put("nn", "ん"); m.put("n'", "ん");
        // H
        m.put("ha", "は"); m.put("hi", "ひ"); m.put("hu", "ふ"); m.put("fu", "ふ"); m.put("he", "へ"); m.put("ho", "ほ");
        m.put("hya", "ひゃ"); m.put("hyu", "ひゅ"); m.put("hyo", "ひょ");
        // M
        m.put("ma", "ま"); m.put("mi", "み"); m.put("mu", "む"); m.put("me", "め"); m.put("mo", "も");
        m.put("mya", "みゃ"); m.put("myu", "みゅ"); m.put("myo", "みょ");
        // Y
        m.put("ya", "や"); m.put("yu", "ゆ"); m.put("yo", "よ");
        // R
        m.put("ra", "ら"); m.put("ri", "り"); m.put("ru", "る"); m.put("re", "れ"); m.put("ro", "ろ");
        m.put("rya", "りゃ"); m.put("ryu", "りゅ"); m.put("ryo", "りょ");
        // W
        m.put("wa", "わ"); m.put("wo", "を");
        // G
        m.put("ga", "が"); m.put("gi", "ぎ"); m.put("gu", "ぐ"); m.put("ge", "げ"); m.put("go", "ご");
        m.put("gya", "ぎゃ"); m.put("gyu", "ぎゅ"); m.put("gyo", "ぎょ");
        // Z / J
        m.put("za", "ざ"); m.put("zi", "じ"); m.put("ji", "じ"); m.put("zu", "ず"); m.put("ze", "ぜ"); m.put("zo", "ぞ");
        m.put("ja", "じゃ"); m.put("ju", "じゅ"); m.put("jo", "じょ");
        m.put("jya", "じゃ"); m.put("jyu", "じゅ"); m.put("jyo", "じょ");
        m.put("zya", "じゃ"); m.put("zyu", "じゅ"); m.put("zyo", "じょ");
        // D
        m.put("da", "だ"); m.put("di", "ぢ"); m.put("du", "づ"); m.put("de", "で"); m.put("do", "ど");
        m.put("dya", "ぢゃ"); m.put("dyu", "ぢゅ"); m.put("dyo", "ぢょ");
        // B
        m.put("ba", "ば"); m.put("bi", "び"); m.put("bu", "ぶ"); m.put("be", "べ"); m.put("bo", "ぼ");
        m.put("bya", "びゃ"); m.put("byu", "びゅ"); m.put("byo", "びょ");
        // P
        m.put("pa", "ぱ"); m.put("pi", "ぴ"); m.put("pu", "ぷ"); m.put("pe", "ぺ"); m.put("po", "ぽ");
        m.put("pya", "ぴゃ"); m.put("pyu", "ぴゅ"); m.put("pyo", "ぴょ");
        // Small kana (l/x prefixes, matching tsuki-chat romaji_to_hiragana.txt)
        m.put("la", "ぁ"); m.put("li", "ぃ"); m.put("lu", "ぅ"); m.put("le", "ぇ"); m.put("lo", "ぉ");
        m.put("xa", "ぁ"); m.put("xi", "ぃ"); m.put("xu", "ぅ"); m.put("xe", "ぇ"); m.put("xo", "ぉ");
        m.put("lya", "ゃ"); m.put("lyu", "ゅ"); m.put("lyo", "ょ");
        m.put("xya", "ゃ"); m.put("xyu", "ゅ"); m.put("xyo", "ょ");
        m.put("lwa", "ゎ"); m.put("xwa", "ゎ");
        return m;
    }
}
