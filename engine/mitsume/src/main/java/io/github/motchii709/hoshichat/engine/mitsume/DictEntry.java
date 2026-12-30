package io.github.motchii709.hoshichat.engine.mitsume;

import java.util.Objects;

/**
 * A dictionary entry resolved from {@code lexicon.dict} (MTSMDICT), an extra {@code .mdict} file,
 * or a dynamic overlay dictionary.
 *
 * <p>Note: the MTSMDICT binary format stores only {@code (surface_id: u32 LE, cost: i32 LE)} per
 * 8-byte entry; {@code lid} and {@code rid} are not stored on disk and default to {@code 0}.
 * Source provenance (Mozc vs Sudachi vs overlay) is encoded in {@link #flags()}.
 */
public record DictEntry(String surface, int cost, int lid, int rid, int flags) {
    /** Entry originated from the Mozc section of an MTSMDICT file. */
    public static final int FLAG_MOZC = 0;
    /** Entry originated from the Sudachi section of an MTSMDICT file. */
    public static final int FLAG_SUDACHI = 1;
    /** Entry originated from a dynamic {@code userDict} overlay. */
    public static final int FLAG_USER_DICT = 1 << 1;
    /** Entry originated from a dynamic {@code serverDict} overlay. */
    public static final int FLAG_SERVER_DICT = 1 << 2;
    /** Entry originated from an additional {@code .mdict} overlay file. */
    public static final int FLAG_EXTRA_MDICT = 1 << 3;

    public DictEntry {
        Objects.requireNonNull(surface, "surface");
    }

    /** Creates an entry originating from an MTSMDICT binary record. */
    public static DictEntry ofMtsm(String surface, int cost, int flags) {
        return new DictEntry(surface, cost, 0, 0, flags);
    }

    /** Creates an entry originating from a dynamic user dictionary. */
    public static DictEntry ofUser(String surface, int cost) {
        return new DictEntry(surface, cost, 0, 0, FLAG_USER_DICT);
    }

    /** Creates an entry originating from a dynamic server dictionary. */
    public static DictEntry ofServer(String surface, int cost) {
        return new DictEntry(surface, cost, 0, 0, FLAG_SERVER_DICT);
    }

    /** Creates an entry originating from an additional {@code .mdict} file. */
    public static DictEntry ofExtraMdict(String surface, int cost, int sourceFlags) {
        return new DictEntry(surface, cost, 0, 0, sourceFlags | FLAG_EXTRA_MDICT);
    }

    public boolean isSudachi() {
        return (flags & FLAG_SUDACHI) != 0;
    }

    public boolean isUserDict() {
        return (flags & FLAG_USER_DICT) != 0;
    }

    public boolean isServerDict() {
        return (flags & FLAG_SERVER_DICT) != 0;
    }

    public boolean isExtraMdict() {
        return (flags & FLAG_EXTRA_MDICT) != 0;
    }
}
