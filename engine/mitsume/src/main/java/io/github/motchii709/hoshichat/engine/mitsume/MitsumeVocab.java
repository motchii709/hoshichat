package io.github.motchii709.hoshichat.engine.mitsume;

import com.google.gson.Gson;
import com.google.gson.JsonParseException;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Character/token vocabulary loaded from {@code vocab.json} (a JSON array of tokens).
 *
 * <p>Real {@code mitsume-v1} {@code vocab.json} files list frequency-ordered characters (7,459
 * entries). Special tokens such as {@code BOS}, {@code EOS}, {@code PAD}, and {@code UNK} are
 * detected automatically when present in the array, while {@code rev_bos} (e.g. id {@code 7459}
 * on xsmall/small) can be supplied from {@link MitsumeConfig} via {@link #withRevBos(int)}.
 */
public final class MitsumeVocab {
    public static final int NO_TOKEN = -1;
    public static final String REV_BOS_LABEL = "<rev_bos>";

    private static final Gson GSON = new Gson();

    private final String[] idToToken;
    private final Map<String, Integer> tokenToId;
    private final int bosId;
    private final int eosId;
    private final int padId;
    private final int unkId;
    private final int revBosId;

    private MitsumeVocab(
            String[] idToToken,
            Map<String, Integer> tokenToId,
            int bosId,
            int eosId,
            int padId,
            int unkId,
            int revBosId) {
        this.idToToken = idToToken;
        this.tokenToId = tokenToId;
        this.bosId = bosId;
        this.eosId = eosId;
        this.padId = padId;
        this.unkId = unkId;
        this.revBosId = revBosId;
    }

    /** Loads {@code vocab.json} from disk. */
    public static MitsumeVocab open(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        return parse(Files.readString(path, StandardCharsets.UTF_8));
    }

    /** Parses {@code vocab.json} content from a JSON array string. */
    public static MitsumeVocab parse(String json) throws IOException {
        Objects.requireNonNull(json, "json");
        String[] tokens;
        try {
            tokens = GSON.fromJson(json, String[].class);
        } catch (JsonParseException e) {
            throw new IOException("Failed to parse mitsume vocab.json", e);
        }
        if (tokens == null) {
            throw new IOException("Empty mitsume vocab.json");
        }
        Map<String, Integer> map = new HashMap<>(tokens.length * 2);
        for (int i = 0; i < tokens.length; i++) {
            String token = tokens[i];
            if (token == null) {
                throw new IOException("mitsume vocab.json contains null entry at index " + i);
            }
            map.putIfAbsent(token, i);
        }
        Map<String, Integer> immutableMap = Collections.unmodifiableMap(map);
        int bos = findSpecial(immutableMap, "<bos>", "[BOS]", "BOS", "<s>");
        int eos = findSpecial(immutableMap, "<eos>", "[EOS]", "EOS", "</s>");
        int pad = findSpecial(immutableMap, "<pad>", "[PAD]", "PAD");
        int unk = findSpecial(immutableMap, "<unk>", "[UNK]", "UNK");
        int revBos = findSpecial(immutableMap, "<rev_bos>", "[REV_BOS]", "REV_BOS");
        return new MitsumeVocab(tokens.clone(), immutableMap, bos, eos, pad, unk, revBos);
    }

    /** Returns a view with an explicit {@code rev_bos} token ID (e.g. from {@code config.json}). */
    public MitsumeVocab withRevBos(int revBosId) {
        if (revBosId < 0) {
            throw new IllegalArgumentException("revBosId must be non-negative: " + revBosId);
        }
        return new MitsumeVocab(idToToken, tokenToId, bosId, eosId, padId, unkId, revBosId);
    }

    /** Applies {@code rev_bos} from {@link MitsumeConfig} if defined on its shared LM section. */
    public MitsumeVocab applyConfig(MitsumeConfig config) {
        if (config != null && config.lm() != null && config.lm().shared() != null) {
            Integer revBos = config.lm().shared().revBos();
            if (revBos != null) {
                return withRevBos(revBos);
            }
        }
        return this;
    }

    /** Number of tokens listed directly in {@code vocab.json}. */
    public int size() {
        return idToToken.length;
    }

    /** Effective vocab size including an out-of-array {@code rev_bos} ID if configured. */
    public int effectiveSize() {
        return revBosId >= 0 ? Math.max(idToToken.length, revBosId + 1) : idToToken.length;
    }

    public int bosId() {
        return bosId;
    }

    public int eosId() {
        return eosId;
    }

    public int padId() {
        return padId;
    }

    public int unkId() {
        return unkId;
    }

    public int revBosId() {
        return revBosId;
    }

    public boolean isRevBos(int id) {
        return revBosId >= 0 && id == revBosId;
    }

    public boolean isSpecial(int id) {
        return (bosId >= 0 && id == bosId)
                || (eosId >= 0 && id == eosId)
                || (padId >= 0 && id == padId)
                || (unkId >= 0 && id == unkId)
                || (revBosId >= 0 && id == revBosId);
    }

    /** Returns the token string for {@code id}, {@link #REV_BOS_LABEL} for {@code rev_bos}, or {@code null}. */
    public String tokenOf(int id) {
        if (id >= 0 && id < idToToken.length) {
            return idToToken[id];
        }
        if (revBosId >= 0 && id == revBosId) {
            return REV_BOS_LABEL;
        }
        return null;
    }

    /** Returns the ID for {@code token}, or {@link #unkId()} (which is {@link #NO_TOKEN} if absent). */
    public int idOf(String token) {
        Objects.requireNonNull(token, "token");
        Integer id = tokenToId.get(token);
        return id != null ? id : unkId;
    }

    /** Returns the ID for {@code token}, or {@code defaultId} if absent. */
    public int idOfOrDefault(String token, int defaultId) {
        Objects.requireNonNull(token, "token");
        Integer id = tokenToId.get(token);
        return id != null ? id : defaultId;
    }

    /** Encodes a string into token IDs character by character (by Unicode code point). */
    public int[] encode(String text) {
        Objects.requireNonNull(text, "text");
        int count = text.codePointCount(0, text.length());
        int[] ids = new int[count];
        int pos = 0;
        for (int i = 0; i < count; i++) {
            int cp = text.codePointAt(pos);
            pos += Character.charCount(cp);
            ids[i] = idOf(new String(Character.toChars(cp)));
        }
        return ids;
    }

    /** Decodes token IDs back to text, skipping {@code BOS}, {@code EOS}, {@code PAD}, and {@code rev_bos}. */
    public String decode(int[] ids) {
        Objects.requireNonNull(ids, "ids");
        StringBuilder sb = new StringBuilder(ids.length);
        for (int id : ids) {
            if ((bosId >= 0 && id == bosId)
                    || (eosId >= 0 && id == eosId)
                    || (padId >= 0 && id == padId)
                    || (revBosId >= 0 && id == revBosId)) {
                continue;
            }
            String token = tokenOf(id);
            if (token != null) {
                sb.append(token);
            }
        }
        return sb.toString();
    }

    private static int findSpecial(Map<String, Integer> map, String... candidates) {
        for (String candidate : candidates) {
            Integer id = map.get(candidate);
            if (id != null) {
                return id;
            }
        }
        return NO_TOKEN;
    }
}
