package io.github.motchii709.hoshichat.engine.zenz;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ZenzConfigTest {
    private static final String XSMALL_CONFIG_JSON = """
            {
              "architectures": ["ZenzHCForCausalLM"],
              "auto_map": {
                "AutoConfig": "modeling_zenz_hc.ZenzHCConfig",
                "AutoModelForCausalLM": "modeling_zenz_hc.ZenzHCForCausalLM"
              },
              "bos_token_id": 2,
              "eos_token_id": 3,
              "pad_token_id": 1,
              "dtype": "bfloat16",
              "engram_bucket_scale": 0,
              "engram_scales_by_order": [4, 16, 16],
              "head_dim": 32,
              "hidden_size": 256,
              "intermediate_size": 512,
              "max_position_embeddings": 256,
              "model_type": "zenz_hc4",
              "moe_layers": [3, 5, 7],
              "num_attention_heads": 8,
              "num_experts_per_tok": 1,
              "num_hidden_layers": 8,
              "num_key_value_heads": 2,
              "num_local_experts": 8,
              "num_streams": 4,
              "tie_word_embeddings": false,
              "transformers_version": "4.57.6",
              "use_cache": false,
              "vocab_size": 6000
            }
            """;

    @Test
    void parsesExactZenzV35XSmallConfig() {
        ZenzConfig config = ZenzConfig.fromJson(XSMALL_CONFIG_JSON);

        assertEquals("zenz_hc4", config.modelType());
        assertEquals(6000, config.vocabSize());
        assertEquals(256, config.hiddenSize());
        assertEquals(512, config.intermediateSize());
        assertEquals(8, config.numHiddenLayers());
        assertEquals(8, config.numAttentionHeads());
        assertEquals(2, config.numKeyValueHeads());
        assertEquals(32, config.headDim());
        assertEquals(64, config.kvHiddenSize());
        assertEquals(4, config.numStreams());
        assertEquals(256, config.maxPositionEmbeddings());
        assertEquals(List.of(3, 5, 7), config.moeLayers());
        assertEquals(8, config.numLocalExperts());
        assertEquals(1, config.numExpertsPerTok());
        assertEquals(List.of(4, 16, 16), config.engramScalesByOrder());
        assertEquals(0, config.engramBucketScale());
        assertEquals(131072, config.engramTableRows(0));
        assertEquals(524288, config.engramTableRows(1));
        assertEquals(262144, config.engramTableRows(2));
        assertEquals(2, config.bosTokenId());
        assertEquals(3, config.eosTokenId());
        assertEquals(1, config.padTokenId());
        assertEquals("bfloat16", config.dtype());
        assertFalse(config.tieWordEmbeddings());
        assertFalse(config.useCache());

        assertFalse(config.isMoeLayer(0));
        assertFalse(config.isMoeLayer(1));
        assertFalse(config.isMoeLayer(2));
        assertTrue(config.isMoeLayer(3));
        assertFalse(config.isMoeLayer(4));
        assertTrue(config.isMoeLayer(5));
        assertFalse(config.isMoeLayer(6));
        assertTrue(config.isMoeLayer(7));
    }

    @Test
    void loadsFromFilePath(@TempDir Path tempDir) throws IOException {
        Path configFile = tempDir.resolve("config.json");
        Files.writeString(configFile, XSMALL_CONFIG_JSON, StandardCharsets.UTF_8);

        ZenzConfig config = ZenzConfig.fromPath(configFile);
        assertEquals("zenz_hc4", config.modelType());
        assertEquals(6000, config.vocabSize());
    }

    @Test
    void rejectsUnknownModelType() {
        String gpt2Json = XSMALL_CONFIG_JSON.replace("\"zenz_hc4\"", "\"gpt2\"");
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson(gpt2Json));
    }

    @Test
    void rejectsMissingOrNullModelType() {
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson("{\"vocab_size\": 6000}"));
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson("{\"model_type\": null}"));
    }

    @Test
    void rejectsInvalidDimensionsAndScales() {
        String badHeadDim = XSMALL_CONFIG_JSON.replace("\"head_dim\": 32", "\"head_dim\": 16");
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson(badHeadDim));

        String badMoeLayer = XSMALL_CONFIG_JSON.replace("[3, 5, 7]", "[3, 5, 8]");
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson(badMoeLayer));

        String nonPow2Scale = XSMALL_CONFIG_JSON.replace("[4, 16, 16]", "[3, 16, 16]");
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson(nonPow2Scale));

        String badJson = "{not valid json";
        assertThrows(IllegalArgumentException.class, () -> ZenzConfig.fromJson(badJson));
    }
}
