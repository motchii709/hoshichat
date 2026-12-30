package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SafeTensorsSmokeTest {
    @Test
    void moduleIdMatches() {
        assertEquals("engine-safetensors", SafeTensorsInfo.MODULE_ID);
    }
}
