package io.github.motchii709.hoshichat.engine.mitsume.lattice;

import io.github.motchii709.hoshichat.engine.mitsume.DictEntry;
import io.github.motchii709.hoshichat.engine.mitsume.EnglishDatReader;
import io.github.motchii709.hoshichat.engine.mitsume.MdictOverlay;
import io.github.motchii709.hoshichat.engine.mitsume.MtsmDictReader;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Builds a connected candidate lattice over a hiragana (or mixed kana) reading using
 * {@link MtsmDictReader}, {@link MdictOverlay} (injecting {@code userDict} / {@code serverDict}
 * and extra {@code .mdict} entries), optional {@link EnglishDatReader}, rendaku compound lookup,
 * rule-generated Latin/numeric entries, single-character passthrough/katakana fallbacks, and
 * upstream {@code PRIORITY[960]} edge capping.
 */
public final class LatticeBuilder {
    private static final int PROTECTED_FLAGS = MitsumeConstants.KIND_PASS
            | MitsumeConstants.KIND_NUM
            | MitsumeConstants.KIND_LATIN
            | MitsumeConstants.FLAG_OVERLAY_USER
            | MitsumeConstants.FLAG_OVERLAY_SERVER;

    private final MtsmDictReader dictionary;
    private final MdictOverlay overlay;
    private final EnglishDatReader english;
    private final int maxSpan;
    private final int maxEdgesPerPosition;
    private final int topN;
    private final int topNSudachi;

    public LatticeBuilder(MtsmDictReader dictionary) {
        this(dictionary, null, null, MitsumeConstants.MAX_SPAN,
                MitsumeConstants.MAX_EDGES_PER_POSITION,
                MitsumeConstants.DEFAULT_TOP_N, MitsumeConstants.DEFAULT_TOP_N_SUDACHI);
    }

    public LatticeBuilder(MtsmDictReader dictionary, MdictOverlay overlay, EnglishDatReader english) {
        this(dictionary, overlay, english, MitsumeConstants.MAX_SPAN,
                MitsumeConstants.MAX_EDGES_PER_POSITION,
                MitsumeConstants.DEFAULT_TOP_N, MitsumeConstants.DEFAULT_TOP_N_SUDACHI);
    }

    public LatticeBuilder(
            MtsmDictReader dictionary,
            MdictOverlay overlay,
            EnglishDatReader english,
            int maxSpan,
            int maxEdgesPerPosition,
            int topN,
            int topNSudachi) {
        this.dictionary = dictionary;
        this.overlay = overlay;
        this.english = english;
        this.maxSpan = Math.max(1, maxSpan);
        this.maxEdgesPerPosition = Math.max(0, maxEdgesPerPosition);
        this.topN = Math.max(0, topN);
        this.topNSudachi = Math.max(0, topNSudachi);
    }

    /** Normalized reading and connected edge lattice produced by {@link #build}. */
    public record LatticeBuildResult(String reading, LatticeEdge[] edges) {
    }

    /** Builds a connected lattice without per-request dynamic dictionaries. */
    public LatticeBuildResult build(String source) {
        return build(source, null, null);
    }

    /**
     * Builds a connected lattice with optional per-request {@code userDict} and {@code serverDict}
     * injected directly into the lattice.
     */
    public LatticeBuildResult build(
            String source,
            Map<String, String> userDict,
            Map<String, String> serverDict) {
        Objects.requireNonNull(source, "source");
        if (source.isEmpty()) {
            return new LatticeBuildResult("", new LatticeEdge[0]);
        }

        // Normalize per Unicode code point (katakana -> hiragana)
        int[] srcCp = source.codePoints().toArray();
        int length = srcCp.length;
        int[] hiraCp = new int[length];
        StringBuilder readingBuilder = new StringBuilder(source.length());
        for (int i = 0; i < length; i++) {
            int cp = srcCp[i];
            int hira = (cp <= 0xFFFF) ? MitsumeConstants.kataToHira((char) cp) : cp;
            hiraCp[i] = hira;
            readingBuilder.appendCodePoint(hira);
        }
        String reading = readingBuilder.toString();

        // Precompute code-point -> UTF-16 char offsets for fast substring slicing
        int[] charOff = new int[length + 1];
        for (int i = 0; i < length; i++) {
            charOff[i + 1] = charOff[i] + Character.charCount(hiraCp[i]);
        }

        int searchSpan = maxSpan;
        if (overlay != null) {
            searchSpan = Math.max(searchSpan, Math.min(overlay.maxSpan(), MitsumeConstants.MAX_EXTRA_READING_CHARS));
        }

        List<Candidate> ordered = new ArrayList<>();
        for (int start = 0; start < length; start++) {
            int firstStart = ordered.size();
            int endLimit = Math.min(length, start + searchSpan);
            int sysEndLimit = Math.min(length, start + maxSpan);
            String suffix = reading.substring(charOff[start]);
            int firstHiraCp = hiraCp[start];
            char firstHiraChar = (firstHiraCp <= 0xFFFF) ? (char) firstHiraCp : 0;

            List<MitsumeConstants.Rule> rules = (firstHiraChar != 0)
                    ? MitsumeConstants.rulesStartingWith(firstHiraChar, suffix)
                    : List.of();

            for (int end = start + 1; end <= endLimit; end++) {
                int spanLen = end - start;
                int firstEdge = ordered.size();
                String subReading = reading.substring(charOff[start], charOff[end]);

                // 1. Base dictionary lookup (Mozc + Sudachi)
                if (dictionary != null && end <= sysEndLimit) {
                    int dictIdx = dictionary.lookupIndex(subReading);
                    if (dictIdx >= 0) {
                        appendDictEntries(ordered, start, end, dictionary.lookupMozc(subReading),
                                MitsumeConstants.KIND_DICT, topN, 0, 0, false);
                        appendDictEntries(ordered, start, end, dictionary.lookupSudachi(subReading),
                                MitsumeConstants.KIND_SUDACHI, topNSudachi, 0, 0, false);
                    }
                }

                // 2. Overlay entries (userDict, serverDict, extra .mdict)
                if (overlay != null) {
                    List<DictEntry> overlayEntries = overlay.lookup(subReading, userDict, serverDict);
                    int extraTake = spanLen <= 2 ? 4 : MitsumeConstants.EXTRA_LATTICE_PER_READING;
                    int extraCount = 0;
                    for (DictEntry entry : overlayEntries) {
                        if (entry.isUserDict()) {
                            ordered.add(Candidate.overlay(start, end, entry.surface(),
                                    MitsumeConstants.KIND_DICT, MitsumeConstants.FLAG_OVERLAY_USER, entry.cost()));
                        } else if (entry.isServerDict()) {
                            ordered.add(Candidate.overlay(start, end, entry.surface(),
                                    MitsumeConstants.KIND_DICT, MitsumeConstants.FLAG_OVERLAY_SERVER, entry.cost()));
                        } else if (entry.isExtraMdict() && extraCount < extraTake) {
                            int r = Math.min(extraCount + MitsumeConstants.RENDAKU_RANK_OFFSET,
                                    MitsumeConstants.NO_RANK - 1);
                            int safeCost = Math.max(entry.cost(), MitsumeConstants.EXTRA_SAFE_COST_FLOOR);
                            ordered.add(Candidate.extra(start, end, entry.surface(), r, safeCost));
                            extraCount++;
                        }
                    }
                } else {
                    // Direct per-request userDict / serverDict injection when no MdictOverlay is configured
                    addDirectOverlay(ordered, start, end, subReading, userDict, MitsumeConstants.FLAG_OVERLAY_USER);
                    addDirectOverlay(ordered, start, end, subReading, serverDict, MitsumeConstants.FLAG_OVERLAY_SERVER);
                }

                // 3. Rendaku compound lookup (start > 0, spanLen >= 2, kanji-bearing surfaces only)
                if (dictionary != null && start > 0 && spanLen >= 2 && end <= sysEndLimit && firstHiraChar != 0) {
                    char unvoiced = MitsumeConstants.unvoice(firstHiraChar);
                    if (unvoiced != 0) {
                        String plain = unvoiced + subReading.substring(1);
                        if (dictionary.lookupIndex(plain) >= 0) {
                            appendRendakuEntries(ordered, start, end, dictionary.lookupMozc(plain),
                                    MitsumeConstants.KIND_DICT, topN);
                            appendRendakuEntries(ordered, start, end, dictionary.lookupSudachi(plain),
                                    MitsumeConstants.KIND_SUDACHI, topNSudachi);
                        }
                    }
                }

                // 4. Rule-generated Latin letter names, symbols, and dates
                for (MitsumeConstants.Rule rule : rules) {
                    if (rule.length() == spanLen && rule.length() <= maxSpan && subReading.equals(rule.reading())) {
                        for (String surf : rule.surfaces()) {
                            ordered.add(Candidate.rule(start, end, surf, rule.kind()));
                        }
                    }
                }

                // 5. Optional exact-match English word fallback when the reading slice is ASCII letters
                if (english != null && spanLen >= 2 && isAsciiWord(subReading)) {
                    var wordOpt = english.lookup(subReading);
                    if (wordOpt.isPresent()) {
                        for (String surf : wordOpt.get().surfaces()) {
                            ordered.add(Candidate.rule(start, end, surf, MitsumeConstants.KIND_LATIN));
                        }
                    }
                }

                // 6. Single-character passthrough / katakana / width-variant fallback (ensures 0 -> N connectivity)
                if (spanLen == 1) {
                    String hiraCharStr = new String(Character.toChars(firstHiraCp));
                    ordered.add(Candidate.passthrough(start, end, hiraCharStr));
                    if (srcCp[start] != firstHiraCp) {
                        ordered.add(Candidate.passthrough(start, end, new String(Character.toChars(srcCp[start]))));
                    } else if (firstHiraCp <= 0xFFFF) {
                        char wv = MitsumeConstants.widthVariant((char) firstHiraCp);
                        if (wv != 0) {
                            ordered.add(Candidate.passthrough(start, end, String.valueOf(wv)));
                        }
                    }
                }

                mergeSpan(ordered, firstEdge);
            }

            if (maxEdgesPerPosition > 0 && ordered.size() - firstStart > maxEdgesPerPosition) {
                capStart(ordered, firstStart, maxEdgesPerPosition);
            }
        }

        if (maxEdgesPerPosition > 0 && !ordered.isEmpty()) {
            capEnds(ordered, maxEdgesPerPosition, length + 1);
        }

        LatticeEdge[] result = new LatticeEdge[ordered.size()];
        for (int i = 0; i < ordered.size(); i++) {
            result[i] = ordered.get(i).toLatticeEdge();
        }
        return new LatticeBuildResult(reading, result);
    }

    private static void appendDictEntries(
            List<Candidate> out,
            int start,
            int end,
            List<DictEntry> entries,
            int kind,
            int limit,
            int rankOffset,
            int costPenalty,
            boolean rendaku) {
        int count = (limit > 0) ? Math.min(entries.size(), limit) : entries.size();
        for (int rank = 0; rank < count; rank++) {
            DictEntry e = entries.get(rank);
            int r = Math.min(rank + rankOffset, MitsumeConstants.NO_RANK - 1);
            int c = saturatingAdd(e.cost(), costPenalty);
            int flags = kind | (rendaku ? MitsumeConstants.FLAG_RENDAKU : 0);
            out.add(Candidate.dict(start, end, e.surface(), kind, flags, r, c));
        }
    }

    private static void appendRendakuEntries(
            List<Candidate> out,
            int start,
            int end,
            List<DictEntry> entries,
            int kind,
            int limit) {
        int count = (limit > 0) ? Math.min(entries.size(), limit) : entries.size();
        for (int rank = 0; rank < count; rank++) {
            DictEntry e = entries.get(rank);
            if (!MitsumeConstants.containsKanji(e.surface())) {
                continue;
            }
            int r = Math.min(rank + MitsumeConstants.RENDAKU_RANK_OFFSET, MitsumeConstants.NO_RANK - 1);
            int c = saturatingAdd(e.cost(), MitsumeConstants.RENDAKU_COST_PENALTY);
            out.add(Candidate.dict(start, end, e.surface(), kind,
                    kind | MitsumeConstants.FLAG_RENDAKU, r, c));
        }
    }

    private static void addDirectOverlay(
            List<Candidate> out,
            int start,
            int end,
            String reading,
            Map<String, String> dict,
            int provFlag) {
        if (dict == null || dict.isEmpty()) {
            return;
        }
        String surface = dict.get(reading);
        if (surface != null && !surface.isEmpty()) {
            out.add(Candidate.overlay(start, end, surface,
                    MitsumeConstants.KIND_DICT, provFlag, MdictOverlay.DEFAULT_OVERLAY_COST));
        }
    }

    private static boolean isAsciiWord(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
                return false;
            }
        }
        return true;
    }

    private static int saturatingAdd(int a, int b) {
        long sum = (long) a + (long) b;
        if (sum > Integer.MAX_VALUE) {
            return Integer.MAX_VALUE;
        }
        if (sum < Integer.MIN_VALUE) {
            return Integer.MIN_VALUE;
        }
        return (int) sum;
    }

    private static void mergeSpan(List<Candidate> edges, int startIdx) {
        int size = edges.size();
        if (size - startIdx <= 1) {
            return;
        }
        List<Candidate> sub = edges.subList(startIdx, size);
        sub.sort(Comparator.comparing(c -> c.surface));
        int kept = 0;
        for (int i = 0; i < sub.size(); i++) {
            Candidate cur = sub.get(i);
            if (kept > 0 && sub.get(kept - 1).surface.equals(cur.surface)) {
                sub.get(kept - 1).merge(cur);
            } else {
                sub.set(kept, cur);
                kept++;
            }
        }
        if (kept < sub.size()) {
            sub.subList(kept, sub.size()).clear();
        }
    }

    private static void capStart(List<Candidate> edges, int firstStart, int limit) {
        int count = edges.size() - firstStart;
        if (count <= limit) {
            return;
        }
        int[] rankHist = new int[MitsumeConstants.CELLS + 3];
        int protectedCount = 0;
        for (int i = firstStart; i < edges.size(); i++) {
            Candidate c = edges.get(i);
            if (c.isProtected()) {
                protectedCount++;
            } else {
                rankHist[c.priority()]++;
            }
        }
        int remaining = Math.max(0, limit - protectedCount);
        int cutoff = 0;
        while (cutoff < rankHist.length - 1 && remaining >= rankHist[cutoff]) {
            remaining -= rankHist[cutoff];
            cutoff++;
        }
        int kept = firstStart;
        for (int i = firstStart; i < edges.size(); i++) {
            Candidate c = edges.get(i);
            boolean keep;
            if (c.isProtected()) {
                keep = true;
            } else {
                int p = c.priority();
                if (p > cutoff || (p == cutoff && remaining == 0)) {
                    keep = false;
                } else {
                    if (p == cutoff) {
                        remaining--;
                    }
                    keep = true;
                }
            }
            if (keep) {
                edges.set(kept++, c);
            }
        }
        if (kept < edges.size()) {
            edges.subList(kept, edges.size()).clear();
        }
    }

    private static void capEnds(List<Candidate> edges, int limit, int positions) {
        int[] counts = new int[positions];
        for (Candidate c : edges) {
            counts[c.end]++;
        }
        boolean anyOver = false;
        for (int cnt : counts) {
            if (cnt > limit) {
                anyOver = true;
                break;
            }
        }
        if (!anyOver) {
            return;
        }

        List<Integer> droppable = new ArrayList<>();
        for (int i = 0; i < edges.size(); i++) {
            Candidate c = edges.get(i);
            if (counts[c.end] > limit && !c.isProtected()) {
                droppable.add(i);
            }
        }
        droppable.sort((a, b) -> {
            int cmp = Integer.compare(edges.get(a).priority(), edges.get(b).priority());
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });
        boolean[] drop = new boolean[edges.size()];
        for (int i = droppable.size() - 1; i >= 0; i--) {
            int idx = droppable.get(i);
            int end = edges.get(idx).end;
            if (counts[end] > limit) {
                drop[idx] = true;
                counts[end]--;
            }
        }
        int kept = 0;
        for (int i = 0; i < edges.size(); i++) {
            if (!drop[i]) {
                edges.set(kept++, edges.get(i));
            }
        }
        if (kept < edges.size()) {
            edges.subList(kept, edges.size()).clear();
        }
    }

    private static final class Candidate {
        final int start;
        final int end;
        final String surface;
        int flags;
        int mozcRank = MitsumeConstants.NO_RANK;
        int mozcCost = -1;
        int sudachiRank = MitsumeConstants.NO_RANK;
        int sudachiCost = -1;
        boolean fromExtra;

        private Candidate(int start, int end, String surface, int flags) {
            this.start = start;
            this.end = end;
            this.surface = surface;
            this.flags = flags;
        }

        static Candidate dict(int start, int end, String surface, int kind, int flags, int rank, int cost) {
            Candidate c = new Candidate(start, end, surface, flags);
            if (rank < MitsumeConstants.NO_RANK) {
                if (kind == MitsumeConstants.KIND_DICT) {
                    c.mozcRank = rank;
                    c.mozcCost = cost;
                } else if (kind == MitsumeConstants.KIND_SUDACHI) {
                    c.sudachiRank = rank;
                    c.sudachiCost = cost;
                }
            }
            return c;
        }

        static Candidate overlay(int start, int end, String surface, int kind, int provFlag, int cost) {
            Candidate c = new Candidate(start, end, surface, kind | provFlag);
            c.mozcRank = 0;
            c.mozcCost = cost;
            return c;
        }

        static Candidate extra(int start, int end, String surface, int rank, int cost) {
            Candidate c = new Candidate(start, end, surface,
                    MitsumeConstants.KIND_DICT | MitsumeConstants.FLAG_OVERLAY_EXTRA);
            c.mozcRank = rank;
            c.mozcCost = cost;
            c.fromExtra = true;
            return c;
        }

        static Candidate rule(int start, int end, String surface, int kind) {
            return new Candidate(start, end, surface, kind);
        }

        static Candidate passthrough(int start, int end, String surface) {
            return new Candidate(start, end, surface, MitsumeConstants.KIND_PASS);
        }

        boolean isProtected() {
            return (flags & PROTECTED_FLAGS) != 0;
        }

        int priority() {
            return MitsumeConstants.capPriority(
                    mozcRank, sudachiRank, end - start,
                    surface.codePointCount(0, surface.length()), fromExtra);
        }

        void merge(Candidate other) {
            boolean selfIsUserOrServer = (flags & (MitsumeConstants.FLAG_OVERLAY_USER
                    | MitsumeConstants.FLAG_OVERLAY_SERVER)) != 0;
            boolean otherIsUserOrServer = (other.flags & (MitsumeConstants.FLAG_OVERLAY_USER
                    | MitsumeConstants.FLAG_OVERLAY_SERVER)) != 0;

            if (otherIsUserOrServer && !selfIsUserOrServer) {
                this.flags |= (other.flags & (MitsumeConstants.FLAG_OVERLAY_USER
                        | MitsumeConstants.FLAG_OVERLAY_SERVER | MitsumeConstants.KIND_MASK));
                this.mozcRank = 0;
                this.mozcCost = other.mozcCost;
                this.fromExtra = false;
                return;
            }
            if (selfIsUserOrServer && !otherIsUserOrServer) {
                this.flags |= (other.flags & MitsumeConstants.KIND_MASK);
                return;
            }
            if (!this.fromExtra && other.fromExtra) {
                return;
            }
            if (this.fromExtra && !other.fromExtra) {
                this.flags = other.flags;
                this.mozcRank = other.mozcRank;
                this.mozcCost = other.mozcCost;
                this.sudachiRank = other.sudachiRank;
                this.sudachiCost = other.sudachiCost;
                this.fromExtra = false;
                return;
            }
            this.flags |= other.flags;
            if (other.mozcRank < this.mozcRank) {
                this.mozcRank = other.mozcRank;
                this.mozcCost = other.mozcCost;
            }
            if (other.sudachiRank < this.sudachiRank) {
                this.sudachiRank = other.sudachiRank;
                this.sudachiCost = other.sudachiCost;
            }
        }

        LatticeEdge toLatticeEdge() {
            int primaryCost = (mozcRank < MitsumeConstants.NO_RANK) ? mozcCost : sudachiCost;
            int secondaryCost = (mozcRank < MitsumeConstants.NO_RANK) ? sudachiCost : -1;
            int packedRanks = MitsumeConstants.packRanks(mozcRank, sudachiRank);
            return new LatticeEdge(start, end, surface, primaryCost, packedRanks, secondaryCost, flags, 0.0f);
        }
    }
}
