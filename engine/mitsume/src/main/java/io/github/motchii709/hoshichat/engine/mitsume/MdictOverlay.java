package io.github.motchii709.hoshichat.engine.mitsume;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Combines a base {@link MtsmDictReader} with optional extra {@code .mdict} readers and dynamic
 * {@code userDict} / {@code serverDict} maps for lattice lookup.
 *
 * <p>Precedence order on lookup (deduplicated by surface string):
 * <ol>
 *   <li>Per-request {@code userDict} and configured {@code userDict}</li>
 *   <li>Per-request {@code serverDict} and configured {@code serverDict}</li>
 *   <li>Extra {@code .mdict} files (in registration order)</li>
 *   <li>Base {@code lexicon.dict} (Mozc followed by Sudachi)</li>
 * </ol>
 */
public final class MdictOverlay implements AutoCloseable {
    /** Default cost assigned to dynamic userDict/serverDict overlay entries (rank-0 priority). */
    public static final int DEFAULT_OVERLAY_COST = 0;

    private final MtsmDictReader base;
    private final List<MtsmDictReader> extraDicts;
    private final List<MtsmDictReader> ownedExtraDicts;
    private final Map<String, String> userDict;
    private final Map<String, String> serverDict;
    private final int overlayCost;

    public MdictOverlay(MtsmDictReader base) {
        this(base, List.of(), List.of(), Map.of(), Map.of(), DEFAULT_OVERLAY_COST);
    }

    public MdictOverlay(
            MtsmDictReader base,
            List<MtsmDictReader> extraDicts,
            Map<String, String> userDict,
            Map<String, String> serverDict) {
        this(base, extraDicts, List.of(), userDict, serverDict, DEFAULT_OVERLAY_COST);
    }

    public MdictOverlay(
            MtsmDictReader base,
            List<MtsmDictReader> extraDicts,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            int overlayCost) {
        this(base, extraDicts, List.of(), userDict, serverDict, overlayCost);
    }

    private MdictOverlay(
            MtsmDictReader base,
            List<MtsmDictReader> extraDicts,
            List<MtsmDictReader> ownedExtraDicts,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            int overlayCost) {
        this.base = base;
        this.extraDicts = extraDicts == null ? List.of() : List.copyOf(extraDicts);
        this.ownedExtraDicts = ownedExtraDicts == null ? List.of() : List.copyOf(ownedExtraDicts);
        this.userDict = userDict == null ? Map.of() : Collections.unmodifiableMap(new LinkedHashMap<>(userDict));
        this.serverDict = serverDict == null ? Map.of() : Collections.unmodifiableMap(new LinkedHashMap<>(serverDict));
        this.overlayCost = overlayCost;
    }

    /**
     * Opens one or more extra {@code .mdict} files (same MTSMDICT format) and creates an overlay
     * that owns and closes those extra readers when {@link #close()} is called.
     * The caller retains ownership of {@code base}.
     */
    public static MdictOverlay openWithMdicts(
            MtsmDictReader base,
            List<Path> mdictPaths,
            Map<String, String> userDict,
            Map<String, String> serverDict) throws IOException {
        List<MtsmDictReader> opened = new ArrayList<>();
        try {
            if (mdictPaths != null) {
                for (Path path : mdictPaths) {
                    opened.add(MtsmDictReader.open(path));
                }
            }
            return new MdictOverlay(base, opened, opened, userDict, serverDict, DEFAULT_OVERLAY_COST);
        } catch (IOException e) {
            for (MtsmDictReader reader : opened) {
                reader.close();
            }
            throw e;
        }
    }

    /** Looks up merged, deduplicated entries using configured overlays and base dictionary. */
    public List<DictEntry> lookup(String reading) {
        return lookup(reading, null, null);
    }

    /**
     * Looks up merged, deduplicated entries with optional per-request {@code userDict} and
     * {@code serverDict} overlaid on top of configured dictionaries.
     */
    public List<DictEntry> lookup(
            String reading,
            Map<String, String> requestUserDict,
            Map<String, String> requestServerDict) {
        Objects.requireNonNull(reading, "reading");
        List<DictEntry> results = new ArrayList<>();
        Set<String> seen = new LinkedHashSet<>();

        addDynamic(requestUserDict, reading, true, seen, results);
        addDynamic(userDict, reading, true, seen, results);
        addDynamic(requestServerDict, reading, false, seen, results);
        addDynamic(serverDict, reading, false, seen, results);

        for (MtsmDictReader extra : extraDicts) {
            for (DictEntry entry : extra.lookup(reading)) {
                if (seen.add(entry.surface())) {
                    results.add(DictEntry.ofExtraMdict(entry.surface(), entry.cost(), entry.flags()));
                }
            }
        }

        if (base != null) {
            for (DictEntry entry : base.lookup(reading)) {
                if (seen.add(entry.surface())) {
                    results.add(entry);
                }
            }
        }

        return results;
    }

    /** Maximum reading span in characters across the base and extra {@code .mdict} dictionaries. */
    public int maxSpan() {
        int span = base != null ? base.maxSpan() : 0;
        for (MtsmDictReader extra : extraDicts) {
            span = Math.max(span, extra.maxSpan());
        }
        return span;
    }

    public int extraDictCount() {
        return extraDicts.size();
    }

    private void addDynamic(
            Map<String, String> dict,
            String reading,
            boolean isUser,
            Set<String> seen,
            List<DictEntry> out) {
        if (dict == null || dict.isEmpty()) {
            return;
        }
        String surface = dict.get(reading);
        if (surface != null && !surface.isEmpty() && seen.add(surface)) {
            out.add(isUser ? DictEntry.ofUser(surface, overlayCost) : DictEntry.ofServer(surface, overlayCost));
        }
    }

    /** Closes only extra {@code .mdict} readers opened via {@link #openWithMdicts}. */
    @Override
    public void close() {
        for (MtsmDictReader reader : ownedExtraDicts) {
            reader.close();
        }
    }
}
