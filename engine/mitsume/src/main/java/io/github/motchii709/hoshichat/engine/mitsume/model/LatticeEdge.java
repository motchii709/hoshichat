package io.github.motchii709.hoshichat.engine.mitsume.model;

public record LatticeEdge(
    int start,
    int end,
    String surface,
    int cost,
    int lid,
    int rid,
    int flags,
    float prunerPhi
) {}
