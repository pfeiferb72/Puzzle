package io.github.pfeiferb72.puzzle.engine;

import java.util.List;

/**
 * Schätzt, wie wahrscheinlich ein Vorschlag stimmt.
 *
 * <p>Logistische Kurve, angepasst an 428 simulierte Teilefotos aus zehn Bildern (500 und 1000
 * Teile, davon 108 Rand- und Eckteile). Entscheidend ist der Vorsprung vor dem zweitbesten
 * Platz oder der zweitbesten Drehung am selben Platz.
 */
final class Confidence {

    private static final double OFFSET = -7.1;
    private static final double LEAD_WEIGHT = 44;
    private static final double SCORE_WEIGHT = 7.7;
    private static final double MAX_LEAD = 0.2;

    private Confidence() {
    }

    /** Werte für alle Vorschläge, absteigend sortiert; den Rest teilen sich die Alternativen. */
    static double[] estimate(List<PieceLocator.Candidate> candidates, double rival) {
        double[] result = new double[candidates.size()];
        if (result.length == 0) {
            return result;
        }
        double best = candidates.get(0).score;
        double second = result.length == 1 ? rival
                : Math.max(rival, candidates.get(1).score);
        double lead = Math.min(MAX_LEAD, best - second);
        double first = 1 / (1 + Math.exp(-(OFFSET + LEAD_WEIGHT * lead + SCORE_WEIGHT * best)));
        result[0] = first;
        for (int i = 1; i < result.length; i++) {
            result[i] = Math.min(first, (1 - first) / (result.length - 1));
        }
        return result;
    }
}
