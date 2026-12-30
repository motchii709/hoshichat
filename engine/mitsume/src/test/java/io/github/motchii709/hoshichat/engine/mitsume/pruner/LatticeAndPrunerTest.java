package io.github.motchii709.hoshichat.engine.mitsume.pruner;

import io.github.motchii709.hoshichat.engine.mitsume.MdictOverlay;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeConfig;
import io.github.motchii709.hoshichat.engine.mitsume.MitsumeVocab;
import io.github.motchii709.hoshichat.engine.mitsume.MtsmDictReader;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.LatticeBuilder;
import io.github.motchii709.hoshichat.engine.mitsume.lattice.MitsumeConstants;
import io.github.motchii709.hoshichat.engine.mitsume.model.LatticeEdge;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunedDag;
import io.github.motchii709.hoshichat.engine.mitsume.model.PrunerScores;
import io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LatticeAndPrunerTest {

    @TempDir
    Path tempDir;

    @Test
    void latticeBuilderInjectsUserDictRendakuAndKatakanaFallback() throws IOException {
        Path dictPath = tempDir.resolve("lex.dict");
        Files.write(dictPath, buildSyntheticDict(Map.of(
                "よ", List.of(new Pair("夜", 1000)),
                "がけ", List.of(new Pair("崖", 1000)),
                "かけ", List.of(new Pair("駆け", 1500))
        )));

        try (MtsmDictReader dict = MtsmDictReader.open(dictPath);
             MdictOverlay overlay = new MdictOverlay(dict)) {
            LatticeBuilder builder = new LatticeBuilder(dict, overlay, null);
            LatticeBuilder.LatticeBuildResult res = builder.build(
                    "ヨがけ",
                    Map.of("よがけ", "夜翔"),
                    Map.of());

            assertEquals("よがけ", res.reading());
            LatticeEdge[] edges = res.edges();
            assertTrue(edges.length > 0);

            boolean hasUser = Arrays.stream(edges)
                    .anyMatch(e -> e.start() == 0 && e.end() == 3 && e.surface().equals("夜翔")
                            && (e.flags() & MitsumeConstants.FLAG_OVERLAY_USER) != 0);
            boolean hasRendaku = Arrays.stream(edges)
                    .anyMatch(e -> e.start() == 1 && e.end() == 3 && e.surface().equals("駆け")
                            && (e.flags() & MitsumeConstants.FLAG_RENDAKU) != 0
                            && e.cost() == 3000);
            boolean hasKataFallback = Arrays.stream(edges)
                    .anyMatch(e -> e.start() == 0 && e.end() == 1 && e.surface().equals("ヨ")
                            && (e.flags() & MitsumeConstants.KIND_PASS) != 0);

            assertTrue(hasUser, "userDict overlay must be injected directly into lattice");
            assertTrue(hasRendaku, "rendaku unvoicing should add kanji entry with +1500 cost");
            assertTrue(hasKataFallback, "single-char katakana fallback must be preserved");
        }
    }

    @Test
    void endToEndLatticePrunerAndDagPrunerProduceConnectedDag() throws IOException {
        Path dictPath = tempDir.resolve("e2e.dict");
        Files.write(dictPath, buildSyntheticDict(Map.of(
                "みつめ", List.of(new Pair("三つ目", 2000), new Pair("見つめ", 2500)),
                "み", List.of(new Pair("見", 1200)),
                "つめ", List.of(new Pair("爪", 1400))
        )));

        String configJson = """
                {
                  "model": "synthetic-tiny",
                  "pruner": {
                    "layers": 2,
                    "heads": 2,
                    "d_model": 8,
                    "rank": 4,
                    "max_tokens": 32,
                    "bos": [0.1, -0.1, 0.2, 0.0],
                    "eos": [0.0, 0.2, -0.1, 0.1],
                    "inter_layer": 1,
                    "self_cond": true,
                    "inter_bos": [0.0, 0.1, -0.1, 0.0],
                    "inter_eos": [0.1, 0.0, 0.0, -0.1],
                    "surface_buckets": 7,
                    "surface_dim": 4,
                    "word_hash": [
                      [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41],
                      [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
                    ],
                    "word_emb": "int8",
                    "head": { "type": "edge_stack", "layers": 1, "heads": 2, "ffn": 16, "per_char": 3.0, "min_keep": 8 }
                  }
                }
                """;
        MitsumeConfig config = MitsumeConfig.parse(configJson);
        MitsumeVocab vocab = MitsumeVocab.parse("[\"み\",\"つ\",\"め\",\"三\",\"見\",\"爪\",\"目\"]");

        Path stPath = tempDir.resolve("model.safetensors");
        Files.write(stPath, buildSyntheticPrunerSafeTensors(8, 4, 2, 1, 7, 4, 16, 12, 32, true));

        try (MtsmDictReader dict = MtsmDictReader.open(dictPath);
             SafeTensorsFile st = SafeTensorsFile.open(stPath)) {
            LatticeBuilder builder = new LatticeBuilder(dict);
            LatticeBuilder.LatticeBuildResult lattice = builder.build("みつめ", Map.of("みつめ", "Mitsume"), Map.of());

            MitsumePruner pruner = MitsumePruner.load(st, config);
            assertTrue(pruner.estimatedWeightMemoryBytes() > 0L, "weight memory bytes must be positive");
            PrunerScores scores = pruner.score(vocab, "み", lattice.reading(), lattice.edges());

            // Verify single-threaded vs multi-threaded batched GEMM consistency
            PrunerInputBuilder.PrunerInputs inputs = PrunerInputBuilder.build(
                    vocab, config.pruner(), "み", lattice.reading(), lattice.edges());
            PrunerScores s1 = pruner.score(inputs, 1);
            PrunerScores s4 = pruner.score(inputs, 4);
            for (int i = 0; i < s1.phi().length; i++) {
                assertEquals(s1.phi()[i], s4.phi()[i], 1e-6f, "1T vs 4T phi mismatch at " + i);
            }

            assertEquals(lattice.edges().length, scores.phi().length);
            assertEquals(lattice.edges().length * 4, scores.leftFactor().length);
            assertEquals(lattice.edges().length * 4, scores.rightFactor().length);
            for (float v : scores.phi()) {
                assertTrue(Float.isFinite(v), "pruner phi must be finite");
            }

            PrunedDag dag = DagPruner.prune(lattice.reading(), 3, lattice.edges(), scores);
            assertEquals("みつめ", dag.reading());
            assertEquals(3, dag.readingLength());
            assertTrue(dag.edges().length > 0);
            assertEquals(dag.edges().length, dag.pruneMarginals().length);
            assertEquals(dag.edges().length, dag.attnMarginals().length);

            boolean hasUser = Arrays.stream(dag.edges()).anyMatch(e -> e.surface().equals("Mitsume"));
            assertTrue(hasUser, "userDict entry must survive DAG pruning");

            // Check 0 -> 3 reachability
            boolean[] fwd = new boolean[4];
            fwd[0] = true;
            for (int p = 0; p < 3; p++) {
                if (fwd[p]) {
                    for (LatticeEdge e : dag.edges()) {
                        if (e.start() == p) {
                            fwd[e.end()] = true;
                        }
                    }
                }
            }
            assertTrue(fwd[3], "PrunedDag must stay connected from 0 to readingLength");
        }
    }

    @Test
    void loadsTwoBandNanoStyleCharEmbedding() throws IOException {
        String configJson = """
                {
                  "model": "synthetic-nano",
                  "pruner": {
                    "layers": 1,
                    "heads": 2,
                    "d_model": 8,
                    "rank": 4,
                    "max_tokens": 16,
                    "bos": [0.0, 0.0, 0.0, 0.0],
                    "eos": [0.0, 0.0, 0.0, 0.0],
                    "inter_layer": 0,
                    "self_cond": false,
                    "surface_buckets": 0,
                    "head": { "type": "edge_stack", "layers": 1, "heads": 2, "ffn": 16, "per_char": 3.0, "min_keep": 8 }
                  }
                }
                """;
        MitsumeConfig config = MitsumeConfig.parse(configJson);
        MitsumeVocab vocab = MitsumeVocab.parse("[\"あ\",\"い\",\"う\",\"え\",\"お\",\"か\",\"き\",\"く\",\"け\",\"こ\"]");
        Path stPath = tempDir.resolve("nano.safetensors");
        Files.write(stPath, buildSyntheticPrunerSafeTensors(8, 4, 1, 1, 0, 0, 16, 15, 16, false));

        try (SafeTensorsFile st = SafeTensorsFile.open(stPath)) {
            MitsumePruner pruner = MitsumePruner.load(st, config);
            assertTrue(pruner.estimatedWeightMemoryBytes() > 0L);
            LatticeEdge[] edges = {new LatticeEdge(0, 1, "あ", 0, 0, -1, MitsumeConstants.KIND_PASS, 0.0f)};
            PrunerScores scores = pruner.score(vocab, "", "あ", edges);
            assertEquals(1, scores.phi().length);
            assertTrue(Float.isFinite(scores.phi()[0]));
        }
    }

    @Test
    void q8QuantizationReducesWeightMemoryVersusFp32() throws IOException {
        int d = 64;
        int rank = 16;
        int encLayers = 2;
        int stackLayers = 1;
        int ffn = 128;
        int vocabTotal = 128;
        int maxTokens = 32;
        String configJson = """
                {
                  "model": "synthetic-q8-mem",
                  "pruner": {
                    "layers": 2,
                    "heads": 4,
                    "d_model": 64,
                    "rank": 16,
                    "max_tokens": 32,
                    "bos": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    "eos": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    "inter_layer": 1,
                    "self_cond": true,
                    "inter_bos": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    "inter_eos": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    "surface_buckets": 0,
                    "head": { "type": "edge_stack", "layers": 1, "heads": 2, "ffn": 128, "per_char": 3.0, "min_keep": 8 }
                  }
                }
                """;
        MitsumeConfig config = MitsumeConfig.parse(configJson);
        byte[] raw = buildSyntheticPrunerSafeTensors(d, rank, encLayers, stackLayers, 0, 0, ffn, vocabTotal, maxTokens, true);
        Path stPath = tempDir.resolve("q8mem.safetensors");
        Files.write(stPath, raw);

        try (SafeTensorsFile st = SafeTensorsFile.open(stPath)) {
            MitsumePruner pruner = MitsumePruner.load(st, config);
            long q8Bytes = pruner.estimatedWeightMemoryBytes();
            assertTrue(q8Bytes > 0L);
            // Total FP32 safetensors payload is >2x larger than retained Q8-quantized pruner weights.
            assertTrue(q8Bytes * 2L < raw.length,
                    "expected Q8 weight footprint (" + q8Bytes + ") to be < 50% of FP32 file (" + raw.length + ")");
        }
    }

    private static byte[] buildSyntheticPrunerSafeTensors(
            int d, int rank, int encLayers, int stackLayers,
            int wordBuckets, int wordDim, int ffn, int vocabTotal, int maxTokens, boolean withSelfCond) {
        int heads = 2;
        int seed = 17;
        LinkedHashMap<String, TensorSpec> tensors = new LinkedHashMap<>();

        if (withSelfCond) {
            tensors.put("pruner.char_emb.weight", f32(new long[]{vocabTotal, d}, seed++));
        } else {
            int nHead = 8;
            int nTail = vocabTotal - nHead;
            int rTail = 4;
            tensors.put("pruner.char_emb_head.weight", f32(new long[]{nHead, d}, seed++));
            tensors.put("pruner.char_emb_tail.weight", f32(new long[]{nTail, rTail}, seed++));
            tensors.put("pruner.char_emb_tail_proj.weight", f32(new long[]{d, rTail}, seed++));
        }
        tensors.put("pruner.seg_emb.weight", f32(new long[]{2, d}, seed++));
        tensors.put("pruner.pos_emb.weight", f32(new long[]{maxTokens, d}, seed++));
        tensors.put("pruner.surf_len_emb.weight", f32(new long[]{13, d}, seed++));
        tensors.put("pruner.kind_emb.weight", f32(new long[]{32, d}, seed++));
        tensors.put("pruner.rank_emb.weight", f32(new long[]{8, d}, seed++));
        tensors.put("pruner.mcost_emb.weight", f32(new long[]{16, d}, seed++));
        tensors.put("pruner.scost_emb.weight", f32(new long[]{16, d}, seed++));
        tensors.put("pruner.len_emb.weight", f32(new long[]{17, d}, seed++));

        if (wordBuckets > 0) {
            tensors.put("pruner.word_emb.int8", i8(new long[]{wordBuckets, wordDim}, seed++));
            tensors.put("pruner.word_emb.scale", f32(new long[]{wordBuckets}, seed++));
            tensors.put("pruner.word_proj.weight", f32(new long[]{d, wordDim}, seed++));
        }

        addLinear(tensors, "pruner.surf_proj", d, d, seed += 2);
        addLinear(tensors, "pruner.span_proj", d, 3 * d, seed += 2);
        addLayerNorm(tensors, "pruner.enc_norm", d);
        addLayerNorm(tensors, "pruner.edge_norm", d);
        addScoreHead(tensors, "pruner.", d, rank, seed += 10);

        if (withSelfCond) {
            addLayerNorm(tensors, "pruner.inter_norm", d);
            addLayerNorm(tensors, "pruner.inter_edge_norm", d);
            addLinear(tensors, "pruner.inter_span_proj", d, 3 * d, seed += 2);
            addLinear(tensors, "pruner.cond_proj", d, d, seed += 2);
            addScoreHead(tensors, "pruner.inter_", d, rank, seed += 10);
        }

        for (int i = 0; i < encLayers; i++) {
            String lp = "pruner.encoder.layers." + i + ".";
            addLayerNorm(tensors, lp + "norm1", d);
            tensors.put(lp + "self_attn.in_proj_weight", f32(new long[]{3 * d, d}, seed++));
            tensors.put(lp + "self_attn.in_proj_bias", f32Zero(new long[]{3 * d}));
            addLinear(tensors, lp + "self_attn.out_proj", d, d, seed += 2);
            addLayerNorm(tensors, lp + "norm2", d);
            addLinear(tensors, lp + "linear1", ffn, d, seed += 2);
            addLinear(tensors, lp + "linear2", d, ffn, seed += 2);
        }

        addLayerNorm(tensors, "pruner.stack.memory_norm", d);
        for (int i = 0; i < stackLayers; i++) {
            String sp = "pruner.stack.layers." + i + ".";
            addLayerNorm(tensors, sp + "norm1", d);
            tensors.put(sp + "self_attn.in_proj_weight", f32(new long[]{3 * d, d}, seed++));
            tensors.put(sp + "self_attn.in_proj_bias", f32Zero(new long[]{3 * d}));
            addLinear(tensors, sp + "self_attn.out_proj", d, d, seed += 2);
            addLayerNorm(tensors, sp + "norm2", d);
            tensors.put(sp + "cross_attn.in_proj_weight", f32(new long[]{3 * d, d}, seed++));
            tensors.put(sp + "cross_attn.in_proj_bias", f32Zero(new long[]{3 * d}));
            addLinear(tensors, sp + "cross_attn.out_proj", d, d, seed += 2);
            addLayerNorm(tensors, sp + "norm3", d);
            addLinear(tensors, sp + "linear1", ffn, d, seed += 2);
            addLinear(tensors, sp + "linear2", d, ffn, seed += 2);
            tensors.put(sp + "rel_emb", f32(new long[]{heads, 6}, seed++));
            tensors.put(sp + "marg_scale", f32(new long[]{heads}, seed++));
        }

        return serializeSafeTensors(tensors);
    }

    private static void addLayerNorm(Map<String, TensorSpec> map, String pfx, int d) {
        float[] ones = new float[d];
        Arrays.fill(ones, 1.0f);
        map.put(pfx + ".weight", f32Data(new long[]{d}, ones));
        map.put(pfx + ".bias", f32Zero(new long[]{d}));
    }

    private static void addLinear(Map<String, TensorSpec> map, String pfx, int outD, int inD, int seed) {
        map.put(pfx + ".weight", f32(new long[]{outD, inD}, seed));
        map.put(pfx + ".bias", f32Zero(new long[]{outD}));
    }

    private static void addScoreHead(Map<String, TensorSpec> map, String pfx, int d, int rank, int seed) {
        addLayerNorm(map, pfx + "unary.0", d);
        addLinear(map, pfx + "unary.1", d, d, seed);
        addLinear(map, pfx + "unary.3", 1, d, seed + 2);
        addLayerNorm(map, pfx + "out_norm", d);
        addLinear(map, pfx + "left", rank, d, seed + 4);
        addLinear(map, pfx + "right", rank, d, seed + 6);
    }

    private static TensorSpec f32(long[] shape, int seed) {
        int count = 1;
        for (long s : shape) {
            count *= (int) s;
        }
        float[] data = new float[count];
        for (int i = 0; i < count; i++) {
            data[i] = (float) Math.sin((seed * 31 + i) * 0.37) * 0.05f;
        }
        return f32Data(shape, data);
    }

    private static TensorSpec f32Zero(long[] shape) {
        int count = 1;
        for (long s : shape) {
            count *= (int) s;
        }
        return f32Data(shape, new float[count]);
    }

    private static TensorSpec f32Data(long[] shape, float[] data) {
        ByteBuffer buf = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : data) {
            buf.putFloat(v);
        }
        return new TensorSpec("F32", shape, buf.array());
    }

    private static TensorSpec i8(long[] shape, int seed) {
        int count = 1;
        for (long s : shape) {
            count *= (int) s;
        }
        byte[] data = new byte[count];
        for (int i = 0; i < count; i++) {
            data[i] = (byte) ((seed + i * 7) % 15 - 7);
        }
        return new TensorSpec("I8", shape, data);
    }

    private static byte[] serializeSafeTensors(Map<String, TensorSpec> tensors) {
        StringBuilder json = new StringBuilder("{");
        ByteArrayOutputStream dataOut = new ByteArrayOutputStream();
        long offset = 0;
        boolean first = true;
        for (Map.Entry<String, TensorSpec> entry : tensors.entrySet()) {
            if (!first) {
                json.append(',');
            }
            first = false;
            TensorSpec spec = entry.getValue();
            long end = offset + spec.bytes.length;
            json.append('"').append(entry.getKey()).append("\":{\"dtype\":\"").append(spec.dtype)
                    .append("\",\"shape\":").append(Arrays.toString(spec.shape))
                    .append(",\"data_offsets\":[").append(offset).append(',').append(end).append("]}");
            dataOut.writeBytes(spec.bytes);
            offset = end;
        }
        json.append('}');
        byte[] headerBytes = json.toString().getBytes(StandardCharsets.UTF_8);
        byte[] dataBytes = dataOut.toByteArray();
        ByteBuffer out = ByteBuffer.allocate(8 + headerBytes.length + dataBytes.length).order(ByteOrder.LITTLE_ENDIAN);
        out.putLong(headerBytes.length);
        out.put(headerBytes);
        out.put(dataBytes);
        return out.array();
    }

    private record TensorSpec(String dtype, long[] shape, byte[] bytes) {
    }

    private record Pair(String surface, int cost) {
    }

    private static byte[] buildSyntheticDict(Map<String, List<Pair>> mozcEntries) {
        Comparator<String> utf8Order = (a, b) -> {
            byte[] ba = a.getBytes(StandardCharsets.UTF_8);
            byte[] bb = b.getBytes(StandardCharsets.UTF_8);
            int min = Math.min(ba.length, bb.length);
            for (int i = 0; i < min; i++) {
                int cmp = Byte.compareUnsigned(ba[i], bb[i]);
                if (cmp != 0) {
                    return cmp;
                }
            }
            return Integer.compare(ba.length, bb.length);
        };
        TreeMap<String, List<Pair>> sorted = new TreeMap<>(utf8Order);
        sorted.putAll(mozcEntries);
        List<String> readings = new ArrayList<>(sorted.keySet());
        Map<String, Integer> surfIds = new LinkedHashMap<>();
        List<String> surfaces = new ArrayList<>();
        ByteArrayOutputStream rBlob = new ByteArrayOutputStream();
        List<Integer> rOff = new ArrayList<>();
        List<Integer> eStarts = new ArrayList<>();
        List<Integer> sStarts = new ArrayList<>();
        List<int[]> entries = new ArrayList<>();

        for (String r : readings) {
            rOff.add(rBlob.size());
            rBlob.writeBytes(r.getBytes(StandardCharsets.UTF_8));
            eStarts.add(entries.size());
            for (Pair p : sorted.get(r)) {
                int sid = surfIds.computeIfAbsent(p.surface, k -> {
                    surfaces.add(k);
                    return surfaces.size() - 1;
                });
                entries.add(new int[]{sid, p.cost});
            }
            sStarts.add(entries.size());
        }
        rOff.add(rBlob.size());
        eStarts.add(entries.size());

        ByteArrayOutputStream sBlob = new ByteArrayOutputStream();
        List<Integer> sOff = new ArrayList<>();
        for (String s : surfaces) {
            sOff.add(sBlob.size());
            sBlob.writeBytes(s.getBytes(StandardCharsets.UTF_8));
        }
        sOff.add(sBlob.size());

        int rPad = (rBlob.size() + 3) & ~3;
        int total = MtsmDictReader.HEADER_LEN
                + 4 * rOff.size() + 4 * eStarts.size() + 4 * sStarts.size()
                + 8 * entries.size() + 4 * sOff.size() + rPad + sBlob.size();
        ByteBuffer buf = ByteBuffer.allocate(total).order(ByteOrder.LITTLE_ENDIAN);
        buf.put(MtsmDictReader.MAGIC);
        buf.putInt(2);
        buf.putInt(60);
        buf.putInt(16);
        buf.putInt(readings.size());
        buf.putInt(surfaces.size());
        buf.putInt(entries.size());
        buf.putInt(rBlob.size());
        buf.putInt(sBlob.size());
        buf.putInt(0);
        buf.putInt(0);
        buf.putInt(0);
        buf.position(MtsmDictReader.HEADER_LEN);
        for (int v : rOff) buf.putInt(v);
        for (int v : eStarts) buf.putInt(v);
        for (int v : sStarts) buf.putInt(v);
        for (int[] e : entries) { buf.putInt(e[0]); buf.putInt(e[1]); }
        for (int v : sOff) buf.putInt(v);
        buf.put(rBlob.toByteArray());
        for (int i = rBlob.size(); i < rPad; i++) buf.put((byte) 0);
        buf.put(sBlob.toByteArray());
        return buf.array();
    }
}
