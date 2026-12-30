package io.github.motchii709.hoshichat.mdk.config;

interface ConfigElement {
    void bindTo(ConfigVisitor visitor);
}
