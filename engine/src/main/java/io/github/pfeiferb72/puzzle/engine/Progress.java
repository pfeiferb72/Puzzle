package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Mat;

/** Das bisher gelegte Puzzle, auf die Vorlage ausgerichtet. */
public final class Progress {

    /** Größe des Fotos, auf die sich {@link #toPhoto} bezieht. */
    public final int photoWidth;
    public final int photoHeight;

    /** Anteil der schon gelegten Fläche, 0 bis 1. */
    public final double filledShare;

    /** Vorlage in grober Auflösung: 1 = dort liegt schon etwas, 0 = frei oder unbekannt. */
    final Mat filled;
    private final float[] values;
    private final int columns;
    private final int rows;

    /** Bildet Vorlagenpixel auf Fotopixel ab, zeilenweise 3×3. */
    private final double[] toPhoto;

    /** Feine Karte für Nasen und Löcher; {@code null}, wenn das Foto zu grob ist. */
    final GapMap gaps;

    Progress(int photoWidth, int photoHeight, Mat filled, double filledShare, double[] toPhoto,
            GapMap gaps) {
        this.gaps = gaps;
        this.photoWidth = photoWidth;
        this.photoHeight = photoHeight;
        this.filled = filled;
        this.columns = filled.cols();
        this.rows = filled.rows();
        this.values = new float[columns * rows];
        filled.get(0, 0, values);
        this.filledShare = filledShare;
        this.toPhoto = toPhoto;
    }

    /** Überträgt einen Punkt der Vorlage (Pixel) ins Foto des bisherigen Puzzles. */
    public double[] toPhoto(double x, double y) {
        double w = toPhoto[6] * x + toPhoto[7] * y + toPhoto[8];
        return new double[]{
                (toPhoto[0] * x + toPhoto[1] * y + toPhoto[2]) / w,
                (toPhoto[3] * x + toPhoto[4] * y + toPhoto[5]) / w};
    }

    /** Belegung an einer Stelle der Vorlage; Koordinaten 0 bis 1. */
    double filledAt(double x, double y) {
        int col = Math.max(0, Math.min(columns - 1, (int) (x * columns)));
        int row = Math.max(0, Math.min(rows - 1, (int) (y * rows)));
        return values[row * columns + col];
    }

    public void release() {
        filled.release();
    }
}
