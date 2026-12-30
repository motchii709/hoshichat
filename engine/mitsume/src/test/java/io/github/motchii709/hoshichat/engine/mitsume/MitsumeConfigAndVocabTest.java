package io.github.motchii709.hoshichat.engine.mitsume;

import org.junit.jupiter.api.Test;

import java.io.IOException;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MitsumeConfigAndVocabTest {

    private static final String NANO_CONFIG_JSON = """
            {
              "model": "mitsume-v1-nano",
              "pruner": {
                "layers": 2,
                "heads": 4,
                "d_model": 96,
                "rank": 32,
                "max_tokens": 256,
                "bos": [0.1, -0.2],
                "eos": [0.3, -0.4],
                "top_n": 60,
                "lattice": { "top_n": 60, "top_n_sudachi": 30 },
                "inter_layer": 1,
                "self_cond": true,
                "surface_buckets": 16381,
                "surface_dim": 12,
                "word_hash": [[893506945, 669184490], [964686327, 807428902]],
                "word_emb": "int8",
                "head": { "type": "edge_stack", "layers": 2, "heads": 4, "ffn": 192, "per_char": 3.0, "min_keep": 8 },
                "style": { "scale": 10.0, "axes": 4 },
                "history": { "scale": 10.0 }
              },
              "lm": {
                "shared": {
                  "name": "lm.shared",
                  "arch": "apex_v7_decoupled_fwd",
                  "d_model": 512,
                  "layers": 6,
                  "heads": 8,
                  "kv_heads": 2,
                  "ffn": 640,
                  "attn_map": [0, 1, 0, 1, 0, 1],
                  "ffn_map": [0, 1, 2, 3, 4, 5],
                  "unique_ffn_dims": [640, 640, 576, 640, 640, 640],
                  "emb_cutoff": 3072,
                  "tail_dim": 64,
                  "vocab_size": 7459,
                  "shared_bidir": false,
                  "max_context": 120,
                  "crf_weight": 0.45,
                  "exact_pruner_weight": 0.45
                }
              }
            }
            """;

    private static final String XSMALL_CONFIG_JSON = """
            {
              "model": "mitsume-v1-xsmall",
              "pruner": {
                "layers": 2,
                "heads": 4,
                "d_model": 160,
                "rank": 32,
                "max_tokens": 256,
                "bos": [0.0],
                "eos": [0.0],
                "inter_layer": 1,
                "self_cond": true,
                "surface_buckets": 131071,
                "surface_dim": 16,
                "word_emb": "int8",
                "head": { "type": "edge_stack", "layers": 2, "heads": 4, "ffn": 320, "per_char": 3.0, "min_keep": 8 }
              },
              "lm": {
                "shared": {
                  "name": "lm.shared",
                  "step": 24000,
                  "d_model": 512,
                  "layers": 6,
                  "heads": 8,
                  "ffn": 2048,
                  "vocab_size": 7460,
                  "rev_bos": 7459,
                  "max_context": 120,
                  "rev_max_context": 32,
                  "weight": 0.25,
                  "rev_ctx_weight": 0.85,
                  "gate": 2.5,
                  "crf_weight": 0.75
                }
              }
            }
            """;

    private static final String MEDIUM_CONFIG_JSON = """
            {
              "model": "mitsume-v1-medium",
              "pruner": {
                "layers": 3,
                "heads": 4,
                "d_model": 256,
                "rank": 32,
                "max_tokens": 256,
                "bos": [0.0],
                "eos": [0.0],
                "inter_layer": 2,
                "self_cond": true,
                "surface_buckets": 1000003,
                "surface_dim": 64,
                "word_emb": "int8",
                "head": { "type": "edge_stack", "layers": 2, "heads": 4, "ffn": 512, "per_char": 3.0, "min_keep": 8 }
              },
              "lm": {
                "fwd": {
                  "name": "lm.fwd",
                  "d_model": 768,
                  "layers": 12,
                  "heads": 12,
                  "ffn": 3072,
                  "vocab_size": 7459,
                  "max_context": 120,
                  "weight": 0.7,
                  "gate": 2.0
                },
                "rev": {
                  "name": "lm.rev",
                  "d_model": 768,
                  "layers": 12,
                  "heads": 12,
                  "ffn": 3072,
                  "vocab_size": 7459,
                  "max_context": 32,
                  "weight": 0.5,
                  "gate": 2.0,
                  "reverse": true
                }
              }
            }
            """;

    @Test
    void parsesNanoConfigAndPruneDefaults() throws IOException {
        MitsumeConfig cfg = MitsumeConfig.parse(NANO_CONFIG_JSON);
        assertEquals("mitsume-v1-nano", cfg.model());
        assertEquals(2, cfg.pruner().layers());
        assertEquals(96, cfg.pruner().dModel());
        assertEquals(16381, cfg.pruner().surfaceBuckets());
        assertTrue(cfg.pruner().selfCond());
        assertEquals("edge_stack", cfg.pruner().head().type());
        assertEquals(192, cfg.pruner().head().ffn());
        assertEquals(893506945L, cfg.pruner().wordHash()[0][0]);

        assertTrue(cfg.lm().isShared());
        assertFalse(cfg.lm().isSplitFwdRev());
        MitsumeConfig.CharLmConfig shared = cfg.lm().shared();
        assertTrue(shared.isDecoupledApexFwd());
        assertTrue(shared.isTwoBandEmbedding());
        assertEquals(3072, shared.embCutoff());
        assertEquals(64, shared.tailDim());
        assertEquals(2, shared.kvHeads());
        assertArrayEquals(new int[]{0, 1, 0, 1, 0, 1}, shared.attnMap());
        assertFalse(shared.effectiveSharedBidir());
        assertNull(shared.revBos());
        assertEquals(0.45f, shared.exactPrunerWeight(), 1e-6f);

        MitsumeConfig.PruneConfig prune = cfg.defaultPruneConfig();
        assertEquals(1.35f, prune.temp(), 1e-6f);
        assertEquals(1e-5f, prune.minHomM(), 1e-9f);
        assertEquals(0.002f, prune.tau(), 1e-6f);
        assertEquals(7.5f, prune.maxRegret(), 1e-6f);
        assertEquals(6, prune.kHom());
        assertEquals(2.25f, prune.maxEpc(), 1e-6f);
    }

    @Test
    void parsesXsmallConfigWithInferredSharedBidir() throws IOException {
        MitsumeConfig cfg = MitsumeConfig.parse(XSMALL_CONFIG_JSON);
        assertEquals("mitsume-v1-xsmall", cfg.model());
        assertEquals(160, cfg.pruner().dModel());
        assertTrue(cfg.lm().isShared());
        assertFalse(cfg.lm().isSplitFwdRev());

        MitsumeConfig.CharLmConfig shared = cfg.lm().shared();
        assertFalse(shared.isDecoupledApexFwd());
        assertFalse(shared.isTwoBandEmbedding());
        assertNull(shared.sharedBidir());
        assertTrue(shared.effectiveSharedBidir());
        assertEquals(7459, shared.revBos());
        assertEquals(7460, shared.vocabSize());
        assertEquals(32, shared.revMaxContext());
        assertEquals(0.25f, shared.weight(), 1e-6f);
        assertEquals(0.85f, shared.revCtxWeight(), 1e-6f);
        assertEquals(2.5f, shared.gate(), 1e-6f);
        assertEquals(0.75f, shared.crfWeight(), 1e-6f);
    }

    @Test
    void parsesMediumConfigWithSplitFwdRev() throws IOException {
        MitsumeConfig cfg = MitsumeConfig.parse(MEDIUM_CONFIG_JSON);
        assertEquals("mitsume-v1-medium", cfg.model());
        assertEquals(3, cfg.pruner().layers());
        assertEquals(256, cfg.pruner().dModel());
        assertFalse(cfg.lm().isShared());
        assertTrue(cfg.lm().isSplitFwdRev());
        assertNotNull(cfg.lm().fwd());
        assertNotNull(cfg.lm().rev());
        assertFalse(cfg.lm().fwd().isReverse());
        assertTrue(cfg.lm().rev().isReverse());
        assertEquals(12, cfg.lm().fwd().layers());
        assertEquals(768, cfg.lm().rev().dModel());
        assertEquals(0.7f, cfg.lm().fwd().weight(), 1e-6f);
        assertEquals(0.5f, cfg.lm().rev().weight(), 1e-6f);
    }

    @Test
    void rejectsMalformedOrIncompleteConfig() {
        assertThrows(IOException.class, () -> MitsumeConfig.parse(""));
        assertThrows(IOException.class, () -> MitsumeConfig.parse("{}"));
        assertThrows(IOException.class, () -> MitsumeConfig.parse("{\"model\":\"x\"}"));
        assertThrows(IOException.class, () -> MitsumeConfig.parse("not json"));
    }

    @Test
    void parsesVocabAndHandlesSpecialTokensAndRevBos() throws IOException {
        MitsumeVocab plain = MitsumeVocab.parse("[\"ー\",\"ン\",\"い\",\"し\",\"ん\",\"み\",\"つ\",\"め\"]");
        assertEquals(8, plain.size());
        assertEquals(8, plain.effectiveSize());
        assertEquals(MitsumeVocab.NO_TOKEN, plain.bosId());
        assertEquals(MitsumeVocab.NO_TOKEN, plain.eosId());
        assertEquals(MitsumeVocab.NO_TOKEN, plain.padId());
        assertEquals(MitsumeVocab.NO_TOKEN, plain.unkId());
        assertEquals(MitsumeVocab.NO_TOKEN, plain.revBosId());

        int[] encoded = plain.encode("みつめ");
        assertArrayEquals(new int[]{5, 6, 7}, encoded);
        assertEquals("みつめ", plain.decode(encoded));
        assertEquals(MitsumeVocab.NO_TOKEN, plain.idOf("漢字"));

        MitsumeConfig xsmallCfg = MitsumeConfig.parse(XSMALL_CONFIG_JSON);
        MitsumeVocab withRev = plain.applyConfig(xsmallCfg);
        assertEquals(7459, withRev.revBosId());
        assertTrue(withRev.isRevBos(7459));
        assertTrue(withRev.isSpecial(7459));
        assertEquals(MitsumeVocab.REV_BOS_LABEL, withRev.tokenOf(7459));
        assertEquals(7460, withRev.effectiveSize());
        assertEquals("みつめ", withRev.decode(new int[]{7459, 5, 6, 7}));

        MitsumeVocab specials = MitsumeVocab.parse("[\"<pad>\",\"<unk>\",\"<bos>\",\"<eos>\",\"あ\",\"い\"]");
        assertEquals(0, specials.padId());
        assertEquals(1, specials.unkId());
        assertEquals(2, specials.bosId());
        assertEquals(3, specials.eosId());
        assertEquals(1, specials.idOf("未知"));
        assertArrayEquals(new int[]{4, 1, 5}, specials.encode("あ漢い"));
        assertEquals("あ<unk>い", specials.decode(new int[]{2, 4, 1, 5, 3, 0}));
    }

    @Test
    void rejectsInvalidVocabJson() {
        assertThrows(IOException.class, () -> MitsumeVocab.parse(""));
        assertThrows(IOException.class, () -> MitsumeVocab.parse("{}"));
        assertThrows(IOException.class, () -> MitsumeVocab.parse("[\"ok\", null]"));
    }
}
