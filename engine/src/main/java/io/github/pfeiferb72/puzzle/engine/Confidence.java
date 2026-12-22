package io.github.pfeiferb72.puzzle.engine;

import java.util.List;

/**
 * Schätzt, wie wahrscheinlich ein Vorschlag stimmt.
 *
 * <p>Logistische Kurve, angepasst an 428 simulierte Teilefotos aus zehn Bildern (500 und 1000
 * Teile, davon 108 Rand- und Eckteile). Entscheidend ist der Vorsprung vor dem zweitbesten
 * Platz oder der zweitbesten Drehung am selben Platz. Mit dem Foto des bisherigen Puzzles gilt eine
 * eigene Kurve, angepasst an 215 Teilefotos und geprüft an 215 weiteren.
 */
final class Confidence {

    /** Grundwert, Gewicht des Vorsprungs, Gewicht der Punkte. */
    private static final double[] PICTURE_ONLY = {-7.1, 44, 7.7};
    private static final double[] WITH_PROGRESS = {-5.73, 40, 4.86};
    private static final double MAX_LEAD = 0.2;

    private Confidence() {
    }

    /** Werte für alle Vorschläge, absteigend sortiert; den Rest teilen sich die Alternativen. */
    static double[] estimate(List<PieceLocator.Candidate> candidates, double rival,
            boolean withProgress) {
        double[] w = withProgress ? WITH_PROGRESS : PICTURE_ONLY;
        double[] result = new double[candidates.size()];
        if (result.length == 0) {
            return result;
        }
        double best = candidates.get(0).score;
        double second = result.length == 1 ? rival
                : Math.max(rival, candidates.get(1).score);
        double lead = Math.min(MAX_LEAD, best - second);
        double first = 1 / (1 + Math.exp(-(w[0] + w[1] * lead + w[2] * best)));
        result[0] = first;
        for (int i = 1; i < result.length; i++) {
            result[i] = Math.min(first, (1 - first) / (result.length - 1));
        }
        return result;
    }
}
