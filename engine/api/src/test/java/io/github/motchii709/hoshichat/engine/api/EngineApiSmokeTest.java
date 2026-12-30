package io.github.motchii709.hoshichat.engine.api;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class EngineApiSmokeTest {
    @Test
    void moduleIdMatches() {
        assertEquals("engine-api", EngineApiInfo.MODULE_ID);
    }
}
