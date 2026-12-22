package io.github.pfeiferb72.puzzle.engine;

/** Eine gedrehte Schablone als flache Felder, für den schnellen Vergleich ohne OpenCV-Aufrufe. */
final class Stencil {

    final int width;
    final int height;
    final int count;
    /** Abstand jedes Schablonenpixels zur linken oberen Ecke, in Vorlagenpixeln. */
    final int[] offset;
    /** Werte ohne Mittelwert, schon mit dem Kanalgewicht multipliziert: L, a, b, L, a, b, … */
    final float[] values;
    final double[] mean;
    /** Kontrast ohne den Helligkeitsverlauf. */
    final double variance;
    final Slope slope;
    final double slopeTolerance;
    final double anchorX;
    final double anchorY;

    Stencil(PieceLocator.Template t, int stride) {
        width = t.lab.cols();
        height = t.lab.rows();
        anchorX = t.anchorX;
        anchorY = t.anchorY;
        mean = t.mean;
        count = t.pixels;
        byte[] mask = new byte[width * height];
        t.mask.get(0, 0, mask);
        float[] centered = new float[3 * width * height];
        t.centered.get(0, 0, centered);
        offset = new int[count];
        values = new float[3 * count];
        float color = (float) Reference.COLOR_WEIGHT;
        int[] x = new int[count];
        int[] y = new int[count];
        float[] light = new float[count];
        int n = 0;
        for (int i = 0; i < mask.length; i++) {
            if (mask[i] != 0) {
                offset[n] = i / width * stride + i % width;
                x[n] = i % width;
                y[n] = i / width;
                light[n] = centered[3 * i];
                values[3 * n + 1] = centered[3 * i + 1] * color;
                values[3 * n + 2] = centered[3 * i + 2] * color;
                n++;
            }
        }
        slope = new Slope(light, x, y, count);
        slopeTolerance = Slope.TOLERANCE * mean[0];
        for (int i = 0; i < count; i++) {
            values[3 * i] = (float) (light[i] - slope.a * slope.first[i]
                    - slope.b * slope.second[i]);
        }
        variance = Math.max(0, t.variance - slope.a * slope.a - slope.b * slope.b);
    }
}
