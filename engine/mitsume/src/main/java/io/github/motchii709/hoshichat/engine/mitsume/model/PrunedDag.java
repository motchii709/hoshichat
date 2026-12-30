package io.github.motchii709.hoshichat.engine.mitsume.model;

public record PrunedDag(
    String reading,
    int readingLength,
    LatticeEdge[] edges,
    float[] pruneMarginals,
    float[] attnMarginals,
    float[] phi,
    float[] leftFactor,
    float[] rightFactor,
    int rank,
    float[] bos,
    float[] eos
) {}
