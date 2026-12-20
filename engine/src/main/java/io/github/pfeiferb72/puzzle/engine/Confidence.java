package io.github.pfeiferb72.puzzle.engine;

import java.util.List;

/** Übersetzt Bewertungen in eine grobe Trefferwahrscheinlichkeit. */
final class Confidence {

    static double sharpness = 25;

    private Confidence() {
    }

    static double[] shares(List<PieceLocator.Candidate> candidates) {
        double[] share = new double[candidates.size()];
        double sum = 0;
        for (int i = 0; i < share.length; i++) {
            share[i] = Math.exp(sharpness * (candidates.get(i).score - candidates.get(0).score));
            sum += share[i];
        }
        for (int i = 0; i < share.length; i++) {
            share[i] /= sum;
        }
        return share;
    }
}
