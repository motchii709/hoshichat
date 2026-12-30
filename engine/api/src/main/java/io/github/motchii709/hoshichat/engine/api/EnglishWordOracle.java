package io.github.motchii709.hoshichat.engine.api;

import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * Provides canonical English word lookup and disambiguation scores for mixed
 * English/romaji chat segmentation.
 */
public interface EnglishWordOracle {
    int DEFAULT_MAX_WORD_LENGTH = 24;

    /**
     * Returns the canonical casing for a lowercase English word if known.
     */
    Optional<String> lookupCanonical(String lowerWord);

    /**
     * Returns a heuristic score representing how strongly {@code lowerWord}
     * favors English over Japanese romaji (positive favors English).
     */
    default double englishVsJapaneseScore(String lowerWord) {
        return 0.0;
    }

    /**
     * Maximum word length to probe against this oracle.
     */
    default int maxWordLength() {
        return DEFAULT_MAX_WORD_LENGTH;
    }

    /**
     * Returns the built-in curated Minecraft / modding / dev / gaming oracle.
     * Deliberately excludes words that collide with common Japanese words
     * (such as {@code mitsume}).
     */
    static EnglishWordOracle defaultMinecraftOracle() {
        return DefaultMinecraftOracle.INSTANCE;
    }

    /**
     * Builds an oracle from installed Minecraft mod display names and mod IDs.
     * Extracts ASCII English tokens (length &gt;= 3), preserves canonical display casing,
     * skips generic stop words and known Japanese collision words, and registers
     * spaceless compounds for two-word display names (e.g. {@code "Ars Nouveau"} -&gt;
     * {@code arsnouveau -&gt; ArsNouveau}).
     */
    static EnglishWordOracle fromModNames(Collection<String> modDisplayNamesAndIds) {
        if (modDisplayNamesAndIds == null || modDisplayNamesAndIds.isEmpty()) {
            return EmptyOracle.INSTANCE;
        }
        Map<String, String> words = new LinkedHashMap<>();
        int maxLen = 0;
        for (String raw : modDisplayNamesAndIds) {
            if (raw == null || raw.isBlank()) {
                continue;
            }
            String[] parts = raw.split("[\\s_\\-./:()\\[\\]+]+");
            List<String> kept = new ArrayList<>(parts.length);
            for (String part : parts) {
                if (part.length() < 3 || !ModNamesOracle.isAllAsciiLetters(part)) {
                    continue;
                }
                String lower = part.toLowerCase(Locale.ROOT);
                if (ModNamesOracle.isExcluded(lower)) {
                    continue;
                }
                kept.add(part);
                maxLen = Math.max(maxLen, ModNamesOracle.putPreferringCased(words, lower, part));
            }
            if (kept.size() == 2) {
                String compoundDisplay = kept.get(0) + kept.get(1);
                String compoundLower = compoundDisplay.toLowerCase(Locale.ROOT);
                if (compoundLower.length() <= ModNamesOracle.MAX_COMPOUND_LENGTH
                        && !ModNamesOracle.JAPANESE_COLLISIONS.contains(compoundLower)) {
                    maxLen = Math.max(maxLen, ModNamesOracle.putPreferringCased(words, compoundLower, compoundDisplay));
                }
            }
        }
        if (words.isEmpty()) {
            return EmptyOracle.INSTANCE;
        }
        return new ModNamesOracle(Map.copyOf(words), Math.max(maxLen, DEFAULT_MAX_WORD_LENGTH));
    }

    /**
     * Composes multiple oracles in priority order. Null entries are ignored.
     */
    static EnglishWordOracle composite(EnglishWordOracle... oracles) {
        if (oracles == null || oracles.length == 0) {
            return EmptyOracle.INSTANCE;
        }
        List<EnglishWordOracle> active = new ArrayList<>(oracles.length);
        for (EnglishWordOracle oracle : oracles) {
            if (oracle != null) {
                active.add(oracle);
            }
        }
        if (active.isEmpty()) {
            return EmptyOracle.INSTANCE;
        }
        if (active.size() == 1) {
            return active.get(0);
        }
        return new CompositeOracle(List.copyOf(active));
    }

    final class EmptyOracle implements EnglishWordOracle {
        static final EmptyOracle INSTANCE = new EmptyOracle();

        private EmptyOracle() {
        }

        @Override
        public Optional<String> lookupCanonical(String lowerWord) {
            return Optional.empty();
        }
    }

    final class CompositeOracle implements EnglishWordOracle {
        private final List<EnglishWordOracle> oracles;
        private final int maxLen;

        CompositeOracle(List<EnglishWordOracle> oracles) {
            this.oracles = oracles;
            int max = 0;
            for (EnglishWordOracle oracle : oracles) {
                max = Math.max(max, oracle.maxWordLength());
            }
            this.maxLen = max > 0 ? max : DEFAULT_MAX_WORD_LENGTH;
        }

        @Override
        public Optional<String> lookupCanonical(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return Optional.empty();
            }
            for (EnglishWordOracle oracle : oracles) {
                Optional<String> found = oracle.lookupCanonical(lowerWord);
                if (found.isPresent()) {
                    return found;
                }
            }
            return Optional.empty();
        }

        @Override
        public double englishVsJapaneseScore(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return 0.0;
            }
            for (EnglishWordOracle oracle : oracles) {
                double score = oracle.englishVsJapaneseScore(lowerWord);
                if (score != 0.0) {
                    return score;
                }
            }
            return 0.0;
        }

        @Override
        public int maxWordLength() {
            return maxLen;
        }
    }

    final class DefaultMinecraftOracle implements EnglishWordOracle {
        static final DefaultMinecraftOracle INSTANCE = new DefaultMinecraftOracle();

        private static final Map<String, String> WORDS = Map.ofEntries(
                // Minecraft & loaders / HoshiChat
                Map.entry("minecraft", "Minecraft"),
                Map.entry("forge", "Forge"),
                Map.entry("neoforge", "NeoForge"),
                Map.entry("fabric", "Fabric"),
                Map.entry("hoshichat", "HoshiChat"),
                Map.entry("tsukichat", "TsukiChat"),
                Map.entry("optifine", "OptiFine"),
                Map.entry("sodium", "Sodium"),
                Map.entry("iris", "Iris"),
                Map.entry("lithium", "Lithium"),
                Map.entry("mixin", "Mixin"),
                Map.entry("vanilla", "vanilla"),
                Map.entry("survival", "survival"),
                Map.entry("creative", "creative"),
                Map.entry("hardcore", "hardcore"),
                Map.entry("spectator", "spectator"),
                Map.entry("multiplayer", "multiplayer"),
                Map.entry("singleplayer", "singleplayer"),
                // Platforms & tech brands
                Map.entry("github", "GitHub"),
                Map.entry("gitlab", "GitLab"),
                Map.entry("discord", "Discord"),
                Map.entry("youtube", "YouTube"),
                Map.entry("twitch", "Twitch"),
                Map.entry("twitter", "Twitter"),
                Map.entry("reddit", "Reddit"),
                Map.entry("steam", "Steam"),
                Map.entry("google", "Google"),
                Map.entry("java", "Java"),
                Map.entry("python", "Python"),
                Map.entry("kotlin", "Kotlin"),
                Map.entry("rust", "Rust"),
                Map.entry("typescript", "TypeScript"),
                Map.entry("javascript", "JavaScript"),
                Map.entry("windows", "Windows"),
                Map.entry("linux", "Linux"),
                Map.entry("macos", "macOS"),
                Map.entry("docker", "Docker"),
                Map.entry("gradle", "Gradle"),
                Map.entry("gradlew", "gradlew"),
                Map.entry("maven", "Maven"),
                // Modding & server
                Map.entry("mod", "Mod"),
                Map.entry("mods", "Mods"),
                Map.entry("modpack", "modpack"),
                Map.entry("plugin", "plugin"),
                Map.entry("plugins", "plugins"),
                Map.entry("datapack", "datapack"),
                Map.entry("resourcepack", "resourcepack"),
                Map.entry("texture", "texture"),
                Map.entry("texturepack", "texturepack"),
                Map.entry("shader", "shader"),
                Map.entry("shaders", "shaders"),
                Map.entry("server", "server"),
                Map.entry("client", "client"),
                Map.entry("world", "world"),
                Map.entry("overworld", "Overworld"),
                Map.entry("chunk", "chunk"),
                Map.entry("spawn", "spawn"),
                Map.entry("respawn", "respawn"),
                Map.entry("spawner", "spawner"),
                Map.entry("nether", "Nether"),
                Map.entry("netherite", "Netherite"),
                Map.entry("ender", "Ender"),
                Map.entry("enderman", "Enderman"),
                Map.entry("creeper", "Creeper"),
                Map.entry("redstone", "Redstone"),
                Map.entry("diamond", "diamond"),
                Map.entry("emerald", "emerald"),
                Map.entry("obsidian", "obsidian"),
                Map.entry("bedrock", "bedrock"),
                Map.entry("copper", "copper"),
                Map.entry("gold", "gold"),
                // Gameplay
                Map.entry("craft", "craft"),
                Map.entry("crafting", "crafting"),
                Map.entry("item", "item"),
                Map.entry("block", "block"),
                Map.entry("chest", "chest"),
                Map.entry("furnace", "furnace"),
                Map.entry("hopper", "hopper"),
                Map.entry("piston", "piston"),
                Map.entry("observer", "observer"),
                Map.entry("portal", "portal"),
                Map.entry("enchant", "enchant"),
                Map.entry("enchantment", "enchantment"),
                Map.entry("potion", "potion"),
                Map.entry("boss", "boss"),
                Map.entry("quest", "quest"),
                Map.entry("party", "party"),
                Map.entry("guild", "guild"),
                Map.entry("event", "event"),
                Map.entry("seed", "seed"),
                Map.entry("biome", "biome"),
                Map.entry("village", "village"),
                Map.entry("villager", "villager"),
                Map.entry("stronghold", "stronghold"),
                Map.entry("elytra", "elytra"),
                Map.entry("trident", "trident"),
                Map.entry("beacon", "beacon"),
                Map.entry("zombie", "zombie"),
                Map.entry("skeleton", "skeleton"),
                Map.entry("warden", "Warden"),
                Map.entry("wither", "Wither"),
                Map.entry("dragon", "Dragon"),
                Map.entry("shulker", "shulker"),
                Map.entry("ghast", "ghast"),
                Map.entry("blaze", "blaze"),
                Map.entry("slime", "slime"),
                Map.entry("piglin", "piglin"),
                Map.entry("phantom", "phantom"),
                Map.entry("axolotl", "axolotl"),
                // Dev / Git / Operations
                Map.entry("build", "build"),
                Map.entry("push", "push"),
                Map.entry("pull", "pull"),
                Map.entry("commit", "commit"),
                Map.entry("merge", "merge"),
                Map.entry("branch", "branch"),
                Map.entry("clone", "clone"),
                Map.entry("fetch", "fetch"),
                Map.entry("rebase", "rebase"),
                Map.entry("stash", "stash"),
                Map.entry("deploy", "deploy"),
                Map.entry("release", "release"),
                Map.entry("snapshot", "snapshot"),
                Map.entry("patch", "patch"),
                Map.entry("hotfix", "hotfix"),
                Map.entry("config", "config"),
                Map.entry("command", "command"),
                Map.entry("update", "update"),
                Map.entry("download", "download"),
                Map.entry("install", "install"),
                Map.entry("login", "login"),
                Map.entry("logout", "logout"),
                Map.entry("restart", "restart"),
                Map.entry("reboot", "reboot"),
                Map.entry("reload", "reload"),
                Map.entry("whitelist", "whitelist"),
                Map.entry("blacklist", "blacklist"),
                Map.entry("player", "player"),
                Map.entry("admin", "admin"),
                Map.entry("debug", "debug"),
                Map.entry("error", "error"),
                Map.entry("crash", "crash"),
                Map.entry("lag", "lag"),
                Map.entry("fps", "FPS"),
                Map.entry("tps", "TPS"),
                Map.entry("ping", "ping"),
                Map.entry("chat", "chat"),
                Map.entry("voice", "voice"),
                Map.entry("stream", "stream"),
                Map.entry("clip", "clip"),
                Map.entry("screenshot", "screenshot"),
                Map.entry("backup", "backup"),
                Map.entry("pvp", "PvP"),
                Map.entry("pve", "PvE"),
                Map.entry("npc", "NPC"),
                Map.entry("gui", "GUI"),
                Map.entry("hud", "HUD"),
                Map.entry("api", "API"),
                Map.entry("sdk", "SDK"),
                Map.entry("jdk", "JDK"),
                Map.entry("jvm", "JVM"),
                Map.entry("git", "git"),
                Map.entry("json", "JSON"),
                Map.entry("toml", "TOML"),
                Map.entry("yaml", "YAML"),
                Map.entry("wiki", "Wiki"),
                // Added for IME-grade odd-chunk / suru-verb / gameplay coverage
                Map.entry("lava", "lava"),
                Map.entry("loop", "loop"),
                Map.entry("local", "local"),
                Map.entry("share", "share"),
                Map.entry("make", "make"),
                Map.entry("save", "save"),
                Map.entry("load", "load"),
                Map.entry("copy", "copy"),
                Map.entry("paste", "paste"),
                Map.entry("reset", "reset"),
                Map.entry("test", "test"),
                Map.entry("check", "check"),
                Map.entry("sync", "sync"),
                Map.entry("fork", "fork"),
                Map.entry("create", "create")
        );

        private static final int MAX_LEN = computeMaxLength();

        private DefaultMinecraftOracle() {
        }

        @Override
        public Optional<String> lookupCanonical(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return Optional.empty();
            }
            return Optional.ofNullable(WORDS.get(lowerWord.toLowerCase(Locale.ROOT)));
        }

        @Override
        public double englishVsJapaneseScore(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return 0.0;
            }
            String normalized = lowerWord.toLowerCase(Locale.ROOT);
            if (!WORDS.containsKey(normalized)) {
                return 0.0;
            }
            if (normalized.length() >= 4) {
                return 0.85;
            }
            return 0.6;
        }

        @Override
        public int maxWordLength() {
            return MAX_LEN;
        }

        private static int computeMaxLength() {
            int max = 0;
            for (String key : WORDS.keySet()) {
                max = Math.max(max, key.length());
            }
            return Math.max(max, DEFAULT_MAX_WORD_LENGTH);
        }
    }

    final class ModNamesOracle implements EnglishWordOracle {
        private static final double MOD_WORD_SCORE = 0.8;
        private static final int MAX_COMPOUND_LENGTH = 32;

        private static final Set<String> STOP_WORDS = Set.of(
                "the", "and", "for", "lib", "api", "core", "common", "data",
                "base", "plus", "more", "better", "simple", "extra", "just",
                "not", "all", "new", "old", "fix", "add", "one", "two",
                "pro", "neo", "mc"
        );

        private static final Set<String> JAPANESE_COLLISIONS = Set.of(
                "mitsume", "tsuki", "hoshi", "kaze", "hana", "kumo", "sora",
                "mori", "yama", "kawa", "umi", "ame", "yuki", "hikari",
                "akari", "kanade", "yomi", "tsumugi", "modoru", "sore",
                "kore", "are", "nani", "hito", "mono", "koto", "toki",
                "naka", "ue", "shita", "mae", "ato", "ima", "desu",
                "masu", "suru"
        );

        private final Map<String, String> words;
        private final int maxLen;

        ModNamesOracle(Map<String, String> words, int maxLen) {
            this.words = words;
            this.maxLen = maxLen;
        }

        @Override
        public Optional<String> lookupCanonical(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return Optional.empty();
            }
            return Optional.ofNullable(words.get(lowerWord.toLowerCase(Locale.ROOT)));
        }

        @Override
        public double englishVsJapaneseScore(String lowerWord) {
            if (lowerWord == null || lowerWord.isEmpty()) {
                return 0.0;
            }
            return words.containsKey(lowerWord.toLowerCase(Locale.ROOT)) ? MOD_WORD_SCORE : 0.0;
        }

        @Override
        public int maxWordLength() {
            return maxLen;
        }

        private static boolean isExcluded(String lower) {
            return STOP_WORDS.contains(lower) || JAPANESE_COLLISIONS.contains(lower);
        }

        private static int putPreferringCased(Map<String, String> words, String lower, String display) {
            String existing = words.get(lower);
            if (existing == null || (!hasUppercase(existing) && hasUppercase(display))) {
                words.put(lower, display);
            }
            return lower.length();
        }

        private static boolean isAllAsciiLetters(String s) {
            if (s.isEmpty()) {
                return false;
            }
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
                    return false;
                }
            }
            return true;
        }

        private static boolean hasUppercase(String s) {
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                if (c >= 'A' && c <= 'Z') {
                    return true;
                }
            }
            return false;
        }
    }
}
