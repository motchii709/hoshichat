package io.github.motchii709.hoshichat.engine.mitsume.model;

public record PrunerScores(
    float[] phi,
    float[] leftFactor,
    float[] rightFactor,
    int rank,
    float[] bos,
    float[] eos
) {}
