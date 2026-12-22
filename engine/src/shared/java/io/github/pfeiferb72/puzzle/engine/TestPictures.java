package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.Collections;
import java.util.Random;

/** Gezeichnete Bilder, damit die Tests ohne fremde Fotos auskommen. */
public final class TestPictures {

    private TestPictures() {
    }

    /** Dorf vor Bergen: Himmel, Felsen, Häuser, Blumenwiese. */
    public static Mat village(int width, int height, long seed) {
        Random random = new Random(seed);
        Mat m = new Mat(height, width, CvType.CV_8UC3);
        for (int y = 0; y < height; y++) {
            double t = Math.min(1, y / (height * 0.55));
            Imgproc.line(m, new Point(0, y), new Point(width, y),
                    new Scalar(215 - 20 * t, 150 + 70 * t, 70 + 150 * t), 1);
        }
        double u = height / 100.0;
        for (int i = 0; i < 26; i++) {
            Point c = new Point(random.nextDouble() * width, random.nextDouble() * 30 * u);
            for (int k = 0; k < 7; k++) {
                int g = 225 + random.nextInt(30);
                Imgproc.ellipse(m, new Point(c.x + (k - 3) * 2.2 * u, c.y + random.nextDouble() * u),
                        new Size((2 + random.nextDouble() * 2) * u, (1 + random.nextDouble()) * u),
                        0, 0, 360, new Scalar(g, g, g - 8), -1, Imgproc.LINE_AA);
            }
        }
        for (int layer = 0; layer < 3; layer++) {
            double base = (34 + layer * 9) * u;
            for (double x = -10 * u; x < width + 10 * u; x += (7 + random.nextDouble() * 9) * u) {
                double peak = base - (6 + random.nextDouble() * 14) * u;
                double half = (8 + random.nextDouble() * 9) * u;
                int shade = random.nextInt(50);
                Scalar light = new Scalar(150 - layer * 35 + shade / 2.0, 130 - layer * 15 + shade,
                        110 - layer * 10 + shade);
                Scalar dark = new Scalar(light.val[0] * 0.65, light.val[1] * 0.65,
                        light.val[2] * 0.65);
                Point top = new Point(x, peak);
                Point foot = new Point(x + half * 0.2, 62 * u);
                fill(m, light, top, foot, new Point(x - half, 62 * u));
                fill(m, dark, top, new Point(x + half, 62 * u), foot);
            }
        }
        Imgproc.rectangle(m, new Point(0, 60 * u), new Point(width, height),
                new Scalar(60, 140, 85), -1);
        for (int i = 0; i < 45; i++) {
            house(m, random, random.nextDouble() * width, (58 + i * 0.38) * u, u);
        }
        for (int i = 0; i < 9000; i++) {
            double y = (74 + 26 * Math.sqrt(random.nextDouble())) * u;
            double x = random.nextDouble() * width;
            double size = (y / u - 66) * 0.018 * u;
            Scalar[] colors = {new Scalar(40, 40, 215), new Scalar(40, 205, 245),
                    new Scalar(235, 235, 240), new Scalar(200, 70, 160),
                    new Scalar(45, 105, 50), new Scalar(80, 175, 110)};
            Scalar color = colors[random.nextInt(colors.length)];
            Imgproc.circle(m, new Point(x, y), (int) Math.max(1, size), color, -1,
                    Imgproc.LINE_AA);
        }
        Mat grain = new Mat(m.size(), CvType.CV_8UC3);
        Core.setRNGSeed((int) seed);
        Core.randu(grain, 0, 22);
        Imgproc.GaussianBlur(grain, grain, new Size(3, 3), 0);
        Core.add(m, grain, m);
        grain.release();
        return m;
    }

    private static void house(Mat m, Random random, double x, double y, double u) {
        double w = (3 + random.nextDouble() * 4) * u;
        double h = (3 + random.nextDouble() * 4) * u;
        Scalar wall = new Scalar(140 + random.nextInt(110), 150 + random.nextInt(100),
                170 + random.nextInt(85));
        Scalar roof = new Scalar(30 + random.nextInt(60), 40 + random.nextInt(70),
                110 + random.nextInt(120));
        Imgproc.rectangle(m, new Point(x, y), new Point(x + w, y + h), wall, -1);
        fill(m, roof, new Point(x - 0.6 * u, y), new Point(x + w / 2, y - 3 * u),
                new Point(x + w + 0.6 * u, y));
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 2; k++) {
                double wx = x + w * (0.15 + 0.3 * i);
                double wy = y + h * (0.15 + 0.42 * k);
                Imgproc.rectangle(m, new Point(wx, wy), new Point(wx + w * 0.14, wy + h * 0.24),
                        random.nextBoolean() ? new Scalar(90, 60, 40) : new Scalar(90, 210, 250),
                        -1);
            }
        }
    }

    private static void fill(Mat m, Scalar color, Point... points) {
        MatOfPoint shape = new MatOfPoint(points);
        Imgproc.fillPoly(m, Collections.singletonList(shape), color, Imgproc.LINE_AA);
        shape.release();
    }

    public static Mat table(double blue, double green, double red) {
        Mat m = new Mat(600, 800, CvType.CV_8UC3, new Scalar(blue, green, red));
        Mat noise = new Mat(m.size(), CvType.CV_8UC3);
        Core.randu(noise, 0, 14);
        Core.add(m, noise, m);
        noise.release();
        return m;
    }

    /** Holztisch mit Maserung in hellen und dunklen Streifen. */
    public static Mat wood(long seed) {
        Mat grain = new Mat(600, 800, CvType.CV_32F);
        Core.setRNGSeed((int) seed);
        Core.randn(grain, 0, 1);
        Mat fine = new Mat();
        Imgproc.GaussianBlur(grain, fine, new Size(0, 0), 60, 1.2);
        Core.randn(grain, 0, 1);
        Imgproc.GaussianBlur(grain, grain, new Size(0, 0), 90, 9);
        Core.normalize(fine, fine, -22, 22, Core.NORM_MINMAX);
        Core.normalize(grain, grain, -28, 28, Core.NORM_MINMAX);
        Core.add(fine, grain, grain);
        Mat wood = new Mat();
        Core.merge(java.util.Arrays.asList(grain, grain, grain), wood);
        Core.multiply(wood, new Scalar(0.6, 0.85, 1), wood);
        Core.add(wood, new Scalar(75, 115, 165), wood);
        wood.convertTo(wood, CvType.CV_8UC3);
        return wood;
    }
}
