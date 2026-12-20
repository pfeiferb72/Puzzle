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

    /** Bildet Vorlagenpixel auf Fotopixel ab, zeilenweise 3×3. */
    private final double[] toPhoto;

    Progress(int photoWidth, int photoHeight, Mat filled, double filledShare, double[] toPhoto) {
        this.photoWidth = photoWidth;
        this.photoHeight = photoHeight;
        this.filled = filled;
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
        int col = Math.max(0, Math.min(filled.cols() - 1, (int) (x * filled.cols())));
        int row = Math.max(0, Math.min(filled.rows() - 1, (int) (y * filled.rows())));
        return filled.get(row, col)[0];
    }

    public void release() {
        filled.release();
    }
}
