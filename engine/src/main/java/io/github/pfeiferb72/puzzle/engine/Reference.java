package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/**
 * Das Bild des fertigen Puzzles, aufbereitet für die Suche.
 *
 * <p>Aus Teilezahl und Bildgröße folgt, wie groß ein Teil im Bild sein muss. Alle Suchstufen sind
 * deshalb in „Pixel pro Teilseite“ angegeben und nicht in Bildpixeln.
 */
public final class Reference {

    /** Feiner als so viele Pixel pro Teilseite wird nie gesucht. */
    private static final int MAX_DETAIL = 64;

    /** Begrenzt den Speicherbedarf bei sehr großen Puzzles. */
    private static final double MAX_LEVEL_PIXELS = 4.5e6;

    /** Gewicht der Farbkanäle gegenüber der Helligkeit. */
    static final double COLOR_WEIGHT = 1.5;

    final Mat bgr;
    public final int width;
    public final int height;
    public final int pieces;
    public final int columns;
    public final int rows;

    /** Seitenlänge eines mittleren Teils in Pixeln des Vorlagenbilds. */
    public final double pieceSide;

    /** Pixel pro Teilseite in den Suchstufen, grob bis fein. */
    final int[] detail;

    private final Level[] levels;

    public Reference(Mat bgr, int pieces) {
        if (bgr.empty() || pieces < 2) {
            throw new IllegalArgumentException("Vorlage leer oder Teilezahl zu klein");
        }
        this.bgr = bgr.clone();
        this.width = bgr.cols();
        this.height = bgr.rows();
        this.pieces = pieces;
        this.pieceSide = Math.sqrt((double) width * height / pieces);
        int[] grid = estimateGrid(width, height, pieces);
        this.columns = grid[0];
        this.rows = grid[1];
        this.detail = searchLevels(pieceSide, pieces);
        this.levels = new Level[this.detail.length];
    }

    private static int[] searchLevels(double pieceSide, int pieces) {
        int limit = (int) Math.sqrt(MAX_LEVEL_PIXELS / pieces);
        int middle = Math.max(16, Math.min(32, limit));
        int fine = Math.min(Math.min(MAX_DETAIL, limit), (int) Math.round(pieceSide));
        return fine >= 40 ? new int[]{16, middle, fine} : new int[]{16, middle};
    }

    /** Raster, das zur Teilezahl passt und möglichst quadratische Teile ergibt. */
    static int[] estimateGrid(double width, double height, int pieces) {
        int[] best = {pieces, 1};
        double bestCost = Double.MAX_VALUE;
        for (int r = 1; r <= pieces; r++) {
            int c = Math.max(1, (int) Math.round((double) pieces / r));
            double aspect = (width / c) / (height / r);
            double cost = Math.abs(Math.log(aspect))
                    + 6.0 * Math.abs((double) c * r - pieces) / pieces;
            if (cost < bestCost) {
                bestCost = cost;
                best = new int[]{c, r};
            }
        }
        return best;
    }

    synchronized Level level(int index) {
        if (levels[index] == null) {
            levels[index] = new Level(bgr, detail[index], detail[index] / pieceSide);
        }
        return levels[index];
    }

    /** Rechnet die Suchstufen schon vor dem ersten Teil aus. */
    public void prepare() {
        for (int i = 0; i < detail.length; i++) {
            level(i);
        }
    }

    /** Vorlage in einer Auflösung, mit lokalen Mittelwerten und Kontrasten. */
    static final class Level {
        /** Rand, damit Teile an der Puzzlekante auch bei kleinen Maßfehlern noch passen. */
        final int pad;
        final int side;
        final double scale;
        final Mat lab;
        final Mat mean;
        final Mat variance;

        Level(Mat bgr, int side, double scale) {
            this.side = side;
            this.scale = scale;
            this.pad = side / 3;
            Mat resized = Images.scale(bgr, scale);
            Mat labFloat = Images.toLabFloat(resized);
            weightColors(labFloat);
            lab = new Mat();
            Core.copyMakeBorder(labFloat, lab, pad, pad, pad, pad, Core.BORDER_REPLICATE);

            Size box = new Size(side | 1, side | 1);
            mean = new Mat();
            Imgproc.blur(lab, mean, box);
            Mat square = new Mat();
            Core.multiply(lab, lab, square);
            Imgproc.blur(square, square, box);
            Mat meanSquare = new Mat();
            Core.multiply(mean, mean, meanSquare);
            Core.subtract(square, meanSquare, square);
            variance = Images.sumChannels(square);
            Core.max(variance, new Scalar(0), variance);
            PieceLocator.release(resized, labFloat, square, meanSquare);
        }

        static void weightColors(Mat lab) {
            Core.multiply(lab, new Scalar(1, COLOR_WEIGHT, COLOR_WEIGHT), lab);
        }
    }
}
