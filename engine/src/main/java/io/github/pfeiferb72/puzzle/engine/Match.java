package io.github.pfeiferb72.puzzle.engine;

/** Ein möglicher Platz für ein Teil. */
public final class Match {

    /** Mittelpunkt im Vorlagenbild, jeweils 0 bis 1. */
    public final double x;
    public final double y;

    /** So weit muss das fotografierte Teil im Uhrzeigersinn gedreht werden, 0 bis 360 Grad. */
    public final double rotation;

    /** Pixel im Vorlagenbild je Pixel im Teilebild. */
    public final double scale;

    /** Ähnlichkeit; nur innerhalb einer Suche vergleichbar. */
    public final double score;

    /** Geschätzte Wahrscheinlichkeit, dass dieser Vorschlag stimmt, 0 bis 1. */
    public final double confidence;

    /** Vorsprung vor dem nächstbesten Platz oder der nächstbesten Drehung; nur beim ersten. */
    final double lead;

    /** Geschätzte Spalte und Reihe, ab 1 gezählt, von links oben. */
    public final int column;
    public final int row;

    /** Seiten, an denen Nase oder Loch zu schon gelegten Nachbarn passt, 0 bis 4. */
    public final int fittingSides;

    Match(double x, double y, double rotation, double scale, double score, double confidence,
            int column, int row, double lead, int fittingSides) {
        this.fittingSides = fittingSides;
        this.lead = lead;
        this.x = x;
        this.y = y;
        this.rotation = rotation;
        this.scale = scale;
        this.score = score;
        this.confidence = confidence;
        this.column = column;
        this.row = row;
    }

    /** Überträgt einen Punkt des Teilebilds ins Vorlagenbild (Pixel). */
    public double[] toReference(Piece piece, Reference reference, double px, double py) {
        double dx = (px - piece.center().x) * scale;
        double dy = (py - piece.center().y) * scale;
        double a = Math.toRadians(rotation);
        return new double[]{
                x * reference.width + dx * Math.cos(a) - dy * Math.sin(a),
                y * reference.height + dx * Math.sin(a) + dy * Math.cos(a)};
    }
}
