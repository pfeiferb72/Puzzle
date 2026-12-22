package io.github.pfeiferb72.puzzle.engine;

/**
 * Wo ein Teil in einer bestimmten Drehung liegen darf.
 *
 * <p>Zeigt eine gerade Seite nach oben, gehört das Teil in die oberste Reihe. Eine Seite mit Nase
 * oder Loch liegt nie am Rand. Beides kostet nur Punkte statt zu verbieten, falls die Form
 * einmal falsch erkannt wurde.
 */
final class BorderRule {

    static final double FORBIDDEN = 9;
    /**
     * Gerade Seite nicht am Rand. Nur ein hoher Abzug statt Verbot: Liegt das Teil auf einem
     * Untergrund ähnlicher Farbe, schneidet die Freistellung manchmal gerade durch das Teil.
     */
    static final double MISPLACED_FLAT = 0.4;
    static final double WRONG_SIDE_PENALTY = 0.3;

    /** Richtungen wie {@link PieceShape#facing}: 0 rechts, 1 unten, 2 links, 3 oben (Bildkoordinaten). */
    private final boolean[] flat = new boolean[4];
    private final boolean active;
    private final double cellWidth;
    private final double cellHeight;
    private final double width;
    private final double height;

    BorderRule(PieceShape shape, double angle, Reference reference) {
        active = shape.kind != PieceShape.Kind.UNKNOWN;
        for (double normal : shape.flatNormals) {
            flat[PieceShape.facing(normal, angle)] = true;
        }
        cellWidth = (double) reference.width / reference.columns;
        cellHeight = (double) reference.height / reference.rows;
        width = reference.width;
        height = reference.height;
    }

    /** Abzug für ein Teil mit Mitte (x, y) in Vorlagenpixeln. */
    double penalty(double x, double y) {
        if (!active) {
            return 0;
        }
        return side(flat[0], width - x < cellWidth)
                + side(flat[1], height - y < cellHeight)
                + side(flat[2], x < cellWidth)
                + side(flat[3], y < cellHeight);
    }

    private static double side(boolean flat, boolean atBorder) {
        if (flat) {
            return atBorder ? 0 : MISPLACED_FLAT;
        }
        return atBorder ? WRONG_SIDE_PENALTY : 0;
    }
}
