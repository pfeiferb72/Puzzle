package io.github.pfeiferb72.puzzle.engine;

/**
 * Gleichmäßiger Helligkeitsverlauf über ein Teil.
 *
 * <p>Licht von der Seite macht ein einfarbiges Teil an einem Ende heller. Das darf nicht wie ein
 * Muster zählen. Der Verlauf wird deshalb vom Rest getrennt und darf beim Vergleich ein Stück weit
 * abweichen.
 */
final class Slope {

    /** So stark kann Licht über ein Teil hinweg wechseln, als Anteil der Helligkeit. */
    static final double TOLERANCE = 0.04;

    /** Zwei Verläufe quer zueinander, je Schablonenpixel; Mittelwert 0, Streuung 1. */
    final float[] first;
    final float[] second;
    /** Stärke beider Verläufe im Teil. */
    final double a;
    final double b;

    /** @param light Helligkeit ohne Mittelwert je Pixel, {@code x} und {@code y} seine Lage */
    Slope(float[] light, int[] x, int[] y, int n) {
        first = new float[n];
        second = new float[n];
        double mx = 0;
        double my = 0;
        for (int i = 0; i < n; i++) {
            mx += (double) x[i] / n;
            my += (double) y[i] / n;
        }
        double xx = 1e-9;
        double xy = 0;
        for (int i = 0; i < n; i++) {
            xx += (x[i] - mx) * (x[i] - mx);
            xy += (x[i] - mx) * (y[i] - my);
        }
        double yy = 1e-9;
        for (int i = 0; i < n; i++) {
            double v = y[i] - my - xy / xx * (x[i] - mx);
            yy += v * v;
        }
        double sumA = 0;
        double sumB = 0;
        for (int i = 0; i < n; i++) {
            first[i] = (float) ((x[i] - mx) / Math.sqrt(xx / n));
            second[i] = (float) ((y[i] - my - xy / xx * (x[i] - mx)) / Math.sqrt(yy / n));
            sumA += first[i] * light[i];
            sumB += second[i] * light[i];
        }
        a = sumA / n;
        b = sumB / n;
    }

    /** Verlauf des Teils, so weit wie mit Licht erklärbar an {@code wanted} angenähert. */
    static double toward(double own, double wanted, double tolerance) {
        return Math.max(own - tolerance, Math.min(own + tolerance, wanted));
    }
}
