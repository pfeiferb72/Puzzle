package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Point;

import java.util.ArrayList;
import java.util.List;

/**
 * Lage und Art eines Teils, nur aus dem Umriss.
 *
 * <p>Ein Puzzleteil ist im Kern ein Viereck. Seine Kanten geben die Achsen vor; eingebaut wird
 * es nur so, dass diese Achsen parallel zum Bildrand liegen. Eine Seite ohne Nase und ohne
 * Loch ist gerade: Dann ist es ein Randteil, bei zwei benachbarten geraden Seiten ein Eckteil.
 */
public final class PieceShape {

    public enum Kind { INNER, EDGE, CORNER, UNKNOWN }

    /** Gerade Seiten weichen höchstens so weit von einer Linie ab, als Anteil der Teilseite. */
    private static final double FLAT_TOLERANCE = 0.04;
    private static final int BINS = 40;

    /** Richtung einer Kante im Foto, 0 bis 90 Grad, Bildkoordinaten (y nach unten). */
    public final double axis;

    /** Außennormalen der geraden Seiten im Foto, in Grad wie {@link #axis}. */
    final double[] flatNormals;

    public final Kind kind;

    private PieceShape(double axis, double[] flatNormals, Kind kind) {
        this.axis = axis;
        this.flatNormals = flatNormals;
        this.kind = kind;
    }

    static PieceShape of(List<Point> outline, double area) {
        double side = Math.sqrt(area);
        double axis = dominantAxis(outline);
        List<Double> flats = new ArrayList<>();
        boolean[] flat = new boolean[4];
        for (int j = 0; j < 4; j++) {
            double[] test = sideTest(outline, axis + 90 * j, side);
            if (test[0] <= FLAT_TOLERANCE) {
                flat[j] = true;
                flats.add(test[1]);
            }
        }
        Kind kind;
        int count = flats.size();
        if (count == 0) {
            kind = Kind.INNER;
        } else if (count == 1) {
            kind = Kind.EDGE;
        } else if (count == 2 && flat[0] != flat[2]) {
            kind = Kind.CORNER;
        } else {
            // Gegenüberliegende oder drei gerade Seiten gibt es nur in einreihigen Puzzles.
            kind = Kind.UNKNOWN;
        }
        double[] normals = new double[count];
        double c = 0;
        double s = 0;
        for (int i = 0; i < count; i++) {
            normals[i] = flats.get(i);
            c += Math.cos(Math.toRadians(4 * normals[i]));
            s += Math.sin(Math.toRadians(4 * normals[i]));
        }
        if (count > 0 && kind != Kind.UNKNOWN) {
            // Eine gerade Kante gibt die Achse genauer an als der ganze Umriss.
            axis = Math.toDegrees(Math.atan2(s, c)) / 4;
        }
        return new PieceShape(normalize90(axis), normals, kind);
    }

    /**
     * Häufigste Kantenrichtung modulo 90 Grad. Die runden Nasen zeigen in alle Richtungen und
     * verteilen sich; die geraden Stücke der vier Seiten bilden die Spitze. Ein Häufigkeitsgipfel
     * statt eines Mittelwerts, weil eine schief abgeschnittene Freistellung sonst mitzieht.
     */
    private static double dominantAxis(List<Point> outline) {
        int n = outline.size();
        int step = Math.max(3, n / 80);
        double[] histogram = new double[90];
        for (int i = 0; i < n; i++) {
            Point a = outline.get(i);
            Point b = outline.get((i + step) % n);
            double dx = b.x - a.x;
            double dy = b.y - a.y;
            double angle = normalize90(Math.toDegrees(Math.atan2(dy, dx)));
            histogram[(int) angle % 90] += Math.hypot(dx, dy);
        }
        int peak = 0;
        double best = -1;
        for (int i = 0; i < 90; i++) {
            double sum = 0;
            for (int d = -3; d <= 3; d++) {
                sum += histogram[(i + d + 90) % 90];
            }
            if (sum > best) {
                best = sum;
                peak = i;
            }
        }
        // Gewichtetes Mittel rund um die Spitze.
        double sum = 0;
        double weight = 0;
        for (int d = -5; d <= 5; d++) {
            double w = histogram[(peak + d + 90) % 90];
            sum += w * (peak + d + 0.5);
            weight += w;
        }
        return sum / weight;
    }

    /**
     * Prüft die Seite, deren Außennormale ungefähr in {@code direction} zeigt.
     *
     * @return größte Abweichung von einer Geraden als Anteil der Teilseite, und die genaue
     *     Richtung der Außennormale dieser Geraden
     */
    static double[] sideTest(List<Point> outline, double direction, double side) {
        double ux = Math.cos(Math.toRadians(direction));
        double uy = Math.sin(Math.toRadians(direction));
        int n = outline.size();
        double[] r = new double[n];
        double[] s = new double[n];
        double rMin = Double.MAX_VALUE;
        double rMax = -Double.MAX_VALUE;
        for (int i = 0; i < n; i++) {
            Point p = outline.get(i);
            s[i] = p.x * ux + p.y * uy;
            r[i] = -p.x * uy + p.y * ux;
            rMin = Math.min(rMin, r[i]);
            rMax = Math.max(rMax, r[i]);
        }
        double width = rMax - rMin;
        if (width < 1e-6) {
            return new double[]{Double.POSITIVE_INFINITY, direction};
        }
        // Äußerster Umrisspunkt je Streifen quer zur Seite.
        double[] outer = new double[BINS];
        java.util.Arrays.fill(outer, Double.NaN);
        for (int i = 0; i < n; i++) {
            int bin = Math.min(BINS - 1, (int) ((r[i] - rMin) / width * BINS));
            if (Double.isNaN(outer[bin]) || s[i] > outer[bin]) {
                outer[bin] = s[i];
            }
        }
        // Nur die Mitte: Nasen der Nachbarseiten liegen außerhalb, Nase oder Loch dieser Seite
        // samt Schultern innerhalb.
        int from = (int) (BINS * 0.3);
        int to = (int) Math.ceil(BINS * 0.7);
        double sumR = 0;
        double sumS = 0;
        double sumRR = 0;
        double sumRS = 0;
        int count = 0;
        for (int b = from; b < to; b++) {
            if (!Double.isNaN(outer[b])) {
                double rc = b + 0.5;
                sumR += rc;
                sumS += outer[b];
                sumRR += rc * rc;
                sumRS += rc * outer[b];
                count++;
            }
        }
        if (count < (to - from) * 0.7) {
            return new double[]{Double.POSITIVE_INFINITY, direction};
        }
        double slopePerBin = (count * sumRS - sumR * sumS) / (count * sumRR - sumR * sumR);
        double offset = (sumS - slopePerBin * sumR) / count;
        double deviation = 0;
        for (int b = from; b < to; b++) {
            if (!Double.isNaN(outer[b])) {
                deviation = Math.max(deviation,
                        Math.abs(outer[b] - offset - slopePerBin * (b + 0.5)));
            }
        }
        // Über die gerade Kante darf nichts hinausragen.
        double slope = slopePerBin * BINS / width;
        for (int i = 0; i < n; i++) {
            double line = offset + slopePerBin * ((r[i] - rMin) / width * BINS);
            deviation = Math.max(deviation, s[i] - line);
        }
        return new double[]{deviation / side, direction - Math.toDegrees(Math.atan(slope))};
    }

    /** Wohin zeigt diese gerade Seite, wenn das Teil um {@code angle} (OpenCV) gedreht ist? */
    static int facing(double normal, double angle) {
        double d = ((normal - angle) % 360 + 360) % 360;
        return (int) Math.round(d / 90) % 4;
    }

    static double normalize90(double angle) {
        return ((angle % 90) + 90) % 90;
    }
}
