package io.github.motchii709.hoshichat.config;

import io.github.motchii709.hoshichat.mdk.config.ConfigEntries;
import io.github.motchii709.hoshichat.mdk.config.ConfigEntryBuilder;

public class ServerConfig {
    private static final ConfigEntryBuilder BUILDER = new ConfigEntryBuilder();

    public static final ConfigEntries ENTRIES = BUILDER.build();
}
