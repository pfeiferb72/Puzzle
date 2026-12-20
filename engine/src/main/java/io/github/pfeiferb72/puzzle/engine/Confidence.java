package io.github.pfeiferb72.puzzle.engine;

import java.util.List;

/**
 * Schätzt, wie wahrscheinlich ein Vorschlag stimmt.
 *
 * <p>Logistische Kurve, angepasst an 320 simulierte Teilefotos aus zehn Bildern (500 und 1000
 * Teile). Entscheidend ist der Vorsprung des besten Platzes vor dem zweitbesten.
 */
final class Confidence {

    private static final double OFFSET = -9.2;
    private static final double LEAD_WEIGHT = 75;
    private static final double SCORE_WEIGHT = 8.7;
    private static final double MAX_LEAD = 0.2;

    private Confidence() {
    }

    /** Werte für alle Vorschläge, absteigend sortiert; den Rest teilen sich die Alternativen. */
    static double[] estimate(List<PieceLocator.Candidate> candidates) {
        double[] result = new double[candidates.size()];
        if (result.length == 0) {
            return result;
        }
        double best = candidates.get(0).score;
        double lead = result.length == 1 ? MAX_LEAD
                : Math.min(MAX_LEAD, best - candidates.get(1).score);
        double first = 1 / (1 + Math.exp(-(OFFSET + LEAD_WEIGHT * lead + SCORE_WEIGHT * best)));
        result[0] = first;
        for (int i = 1; i < result.length; i++) {
            result[i] = Math.min(first, (1 - first) / (result.length - 1));
        }
        return result;
    }
}
