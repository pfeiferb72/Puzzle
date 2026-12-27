package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Zerlegt ein Bild in Puzzleteile und „fotografiert“ sie: Drehung, Perspektive, Licht, Schatten,
 * Unschärfe, Rauschen und JPEG. So lässt sich die Erkennung ohne Handy messen.
 */
public final class SyntheticPuzzle {

    public final Mat print;
    public final int columns;
    public final int rows;
    final double cellWidth;
    final double cellHeight;
    private final int[][] vertical;
    private final int[][] horizontal;
    private final double[][] shift;
    private Mat lastProgress;
    /** Verzeichnung des Objektivs im Foto des Stands; 0,005 rückt die Bildecken um 0,5 %. */
    double lens;

    public SyntheticPuzzle(Mat print, int columns, int rows, long seed) {
        this.print = print;
        this.columns = columns;
        this.rows = rows;
        this.cellWidth = (double) print.cols() / columns;
        this.cellHeight = (double) print.rows() / rows;
        Random random = new Random(seed);
        vertical = new int[rows][columns + 1];
        horizontal = new int[rows + 1][columns];
        shift = new double[rows + 1][columns + 1];
        for (int r = 0; r <= rows; r++) {
            for (int c = 0; c <= columns; c++) {
                shift[r][c] = random.nextDouble() * 0.12 - 0.06;
                if (r < rows && c > 0 && c < columns) {
                    vertical[r][c] = random.nextBoolean() ? 1 : -1;
                }
                if (c < columns && r > 0 && r < rows) {
                    horizontal[r][c] = random.nextBoolean() ? 1 : -1;
                }
            }
        }
    }

    /** Das Bild, wie es jemand in die App lädt: kleiner, andere Farben, JPEG. */
    public Mat boxPicture(int maxSize, long seed) {
        Random random = new Random(seed);
        Mat box = Images.limitSize(print, maxSize);
        tint(box, 0.9 + random.nextDouble() * 0.2, random, 0.05);
        return jpeg(box, 85);
    }

    List<Point> outline(int column, int row) {
        List<Point> points = new ArrayList<>();
        double x0 = column * cellWidth;
        double y0 = row * cellHeight;
        double x1 = x0 + cellWidth;
        double y1 = y0 + cellHeight;
        edge(points, x0, y0, x1, y0, horizontal[row][column], shift[row][column], false);
        edge(points, x1, y0, x1, y1, vertical[row][column + 1], shift[row][column + 1], false);
        edge(points, x0, y1, x1, y1, horizontal[row + 1][column], shift[row + 1][column], true);
        edge(points, x0, y0, x0, y1, vertical[row][column], shift[row][column], true);
        return points;
    }

    private static void edge(List<Point> out, double ax, double ay, double bx, double by,
            int tab, double shift, boolean reverse) {
        List<Point> line = new ArrayList<>();
        double dx = bx - ax;
        double dy = by - ay;
        line.add(new Point(ax, ay));
        if (tab != 0) {
            double mid = 0.5 + shift;
            double neck = 0.065;
            double radius = 0.115;
            double height = Math.sqrt(radius * radius - neck * neck) + 0.06;
            double start = Math.atan2(0.06 - height, -neck);
            double end = Math.atan2(0.06 - height, neck);
            line.add(at(ax, ay, dx, dy, mid - neck, 0, tab));
            for (int i = 0; i <= 20; i++) {
                double a = start - i / 20.0 * (start + 2 * Math.PI - end);
                line.add(at(ax, ay, dx, dy, mid + radius * Math.cos(a),
                        height + radius * Math.sin(a), tab));
            }
            line.add(at(ax, ay, dx, dy, mid + neck, 0, tab));
        }
        line.add(new Point(bx, by));
        if (reverse) {
            Collections.reverse(line);
        }
        out.addAll(line);
    }

    private static Point at(double ax, double ay, double dx, double dy, double along, double off,
            int tab) {
        return new Point(ax + dx * along - dy * off * tab, ay + dy * along + dx * off * tab);
    }

    /** Foto eines einzelnen Teils; {@code angle} dreht es im Uhrzeigersinn. */
    public Mat photographPiece(int column, int row, double angle, Mat table, long seed) {
        Random random = new Random(seed);
        Size size = new Size(1600, 1200);
        double side = 330 + random.nextInt(300);
        double scale = side / Math.sqrt(cellWidth * cellHeight);
        double cx = (column + 0.5) * cellWidth;
        double cy = (row + 0.5) * cellHeight;
        double tx = size.width / 2 + (random.nextDouble() - 0.5) * 250;
        double ty = size.height / 2 + (random.nextDouble() - 0.5) * 180;
        Point[] from = new Point[4];
        Point[] to = new Point[4];
        double a = Math.toRadians(angle);
        for (int i = 0; i < 4; i++) {
            double px = (i == 0 || i == 3 ? -1 : 1) * cellWidth;
            double py = (i < 2 ? -1 : 1) * cellHeight;
            from[i] = new Point(cx + px, cy + py);
            to[i] = new Point(
                    tx + scale * (px * Math.cos(a) - py * Math.sin(a)) + jitter(random, side, .05),
                    ty + scale * (px * Math.sin(a) + py * Math.cos(a)) + jitter(random, side, .05));
        }
        Mat h = Imgproc.getPerspectiveTransform(new MatOfPoint2f(from), new MatOfPoint2f(to));
        MatOfPoint2f shape = new MatOfPoint2f();
        Core.perspectiveTransform(new MatOfPoint2f(outline(column, row).toArray(new Point[0])),
                shape, h);
        Mat mask = Mat.zeros(size, CvType.CV_8U);
        MatOfPoint polygon = new MatOfPoint(shape.toArray());
        Imgproc.fillPoly(mask, Collections.singletonList(polygon), new Scalar(255),
                Imgproc.LINE_AA);

        Mat photo = new Mat();
        Imgproc.resize(table, photo, size);
        shadow(photo, mask, 8 + random.nextInt(10));
        Mat surface = new Mat();
        Imgproc.warpPerspective(print, surface, h, size, Imgproc.INTER_CUBIC,
                Core.BORDER_REPLICATE);
        surface.copyTo(photo, mask);
        Imgproc.polylines(photo, Collections.singletonList(polygon), true,
                new Scalar(150, 165, 175), 3, Imgproc.LINE_AA);
        return develop(photo, random);
    }

    /** Neun Teile in drei Reihen auf einem Foto; Teil i liegt auf Feld i, zeilenweise gezählt. */
    public Mat photographMany(int[][] cells, Mat table, long seed) {
        int size = 700;
        Mat photo = new Mat(3 * size, 3 * size, CvType.CV_8UC3);
        for (int i = 0; i < 9; i++) {
            Mat shot = photographPiece(cells[i][0], cells[i][1], 25 + 40 * i, table, seed);
            int half = (int) (0.3 * Math.min(shot.cols(), shot.rows()));
            Rect box = new Rect(shot.cols() / 2 - half, shot.rows() / 2 - half, 2 * half,
                    2 * half);
            Mat tile = new Mat();
            Imgproc.resize(shot.submat(box), tile, new Size(size, size));
            tile.copyTo(photo.submat(new Rect(i % 3 * size, i / 3 * size, size, size)));
        }
        return photo;
    }

    /** Foto des teilweise gelegten Puzzles auf dem Tisch. */
    public Mat photographProgress(boolean[][] placed, Mat table, long seed) {
        Random random = new Random(seed);
        Size size = new Size(2400, 1800);
        double scale = Math.min(size.width / print.cols(), size.height / print.rows()) * 0.86;
        double w = print.cols() * scale;
        double h = print.rows() * scale;
        double left = (size.width - w) / 2;
        double top = (size.height - h) / 2;
        Point[] from = {new Point(0, 0), new Point(print.cols(), 0),
                new Point(print.cols(), print.rows()), new Point(0, print.rows())};
        Point[] to = {new Point(left, top), new Point(left + w, top),
                new Point(left + w, top + h), new Point(left, top + h)};
        for (Point p : to) {
            p.x += jitter(random, size.width, 0.03);
            p.y += jitter(random, size.height, 0.03);
        }
        Mat m = Imgproc.getPerspectiveTransform(new MatOfPoint2f(from), new MatOfPoint2f(to));
        lastProgress = m;
        Mat mask = Mat.zeros(size, CvType.CV_8U);
        List<MatOfPoint> polygons = new ArrayList<>();
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                if (placed[r][c]) {
                    MatOfPoint2f shape = new MatOfPoint2f();
                    Core.perspectiveTransform(
                            new MatOfPoint2f(outline(c, r).toArray(new Point[0])), shape, m);
                    MatOfPoint polygon = new MatOfPoint(shape.toArray());
                    polygons.add(polygon);
                    Imgproc.fillPoly(mask, Collections.singletonList(polygon), new Scalar(255));
                }
            }
        }
        Mat photo = new Mat();
        Imgproc.resize(table, photo, size);
        shadow(photo, mask, 5);
        Mat surface = new Mat();
        Imgproc.warpPerspective(print, surface, m, size, Imgproc.INTER_AREA);
        surface.copyTo(photo, mask);
        Imgproc.polylines(photo, polygons, true, new Scalar(70, 70, 70), 1, Imgproc.LINE_AA);
        return develop(lens == 0 ? photo : distort(photo, lens), random);
    }

    private static Mat distort(Mat photo, double amount) {
        int w = photo.cols();
        int h = photo.rows();
        float[] map = new float[2 * w * h];
        double cx = w / 2.0;
        double cy = h / 2.0;
        double corner = cx * cx + cy * cy;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double dx = x - cx;
                double dy = y - cy;
                double f = 1 + amount * (dx * dx + dy * dy) / corner;
                map[2 * (y * w + x)] = (float) (cx + dx * f);
                map[2 * (y * w + x) + 1] = (float) (cy + dy * f);
            }
        }
        Mat maps = new Mat(h, w, CvType.CV_32FC2);
        maps.put(0, 0, map);
        Mat result = new Mat();
        Imgproc.remap(photo, result, maps, new Mat(), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE);
        return result;
    }

    /** Wo ein Punkt der Vorlage (0 bis 1) im letzten Fortschrittsfoto liegt. */
    double[] lastPhotoPosition(double x, double y) {
        MatOfPoint2f out = new MatOfPoint2f();
        Core.perspectiveTransform(new MatOfPoint2f(
                new Point(x * print.cols(), y * print.rows())), out, lastProgress);
        return out.get(0, 0);
    }

    private static double jitter(Random random, double size, double amount) {
        return (random.nextDouble() * 2 - 1) * size * amount;
    }

    private static void shadow(Mat photo, Mat mask, int offset) {
        Mat shifted = Mat.zeros(mask.size(), CvType.CV_8U);
        mask.submat(0, mask.rows() - offset, 0, mask.cols() - offset)
                .copyTo(shifted.submat(offset, mask.rows(), offset, mask.cols()));
        Imgproc.GaussianBlur(shifted, shifted, new Size(0, 0), offset * 0.7);
        Mat factor = new Mat();
        shifted.convertTo(factor, CvType.CV_32F, -0.45 / 255, 1);
        multiply(photo, factor);
    }

    private static void multiply(Mat photo, Mat factor) {
        Mat factor3 = new Mat();
        Core.merge(Arrays.asList(factor, factor, factor), factor3);
        Mat f = new Mat();
        photo.convertTo(f, CvType.CV_32FC3);
        Core.multiply(f, factor3, f);
        f.convertTo(photo, CvType.CV_8UC3);
    }

    /** Licht von der Seite, Farbstich, Unschärfe, Rauschen, JPEG. */
    private static Mat develop(Mat photo, Random random) {
        Mat ramp = new Mat(2, 2, CvType.CV_32F);
        for (int i = 0; i < 4; i++) {
            ramp.put(i / 2, i % 2, 0.78 + random.nextDouble() * 0.35);
        }
        Mat light = new Mat();
        Imgproc.resize(ramp, light, photo.size(), 0, 0, Imgproc.INTER_LINEAR);
        multiply(photo, light);
        tint(photo, 0.8 + random.nextDouble() * 0.45, random, 0.08);
        Imgproc.GaussianBlur(photo, photo, new Size(0, 0), 0.8 + random.nextDouble() * 1.2);
        Mat noise = new Mat(photo.size(), CvType.CV_16SC3);
        Core.setRNGSeed(random.nextInt());
        Core.randn(noise, 0, 4);
        Mat wide = new Mat();
        photo.convertTo(wide, CvType.CV_16SC3);
        Core.add(wide, noise, wide);
        wide.convertTo(photo, CvType.CV_8UC3);
        return jpeg(photo, 88);
    }

    private static void tint(Mat image, double gamma, Random random, double cast) {
        Mat table = new Mat(1, 256, CvType.CV_8UC3);
        double[] gain = new double[3];
        for (int c = 0; c < 3; c++) {
            gain[c] = 1 + (random.nextDouble() * 2 - 1) * cast;
        }
        for (int i = 0; i < 256; i++) {
            double v = 255 * Math.pow(i / 255.0, gamma);
            table.put(0, i, Math.min(255, v * gain[0]), Math.min(255, v * gain[1]),
                    Math.min(255, v * gain[2]));
        }
        Core.LUT(image, table, image);
    }

    private static Mat jpeg(Mat image, int quality) {
        MatOfByte buffer = new MatOfByte();
        Imgcodecs.imencode(".jpg", image, buffer,
                new MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, quality));
        return Imgcodecs.imdecode(buffer, Imgcodecs.IMREAD_COLOR);
    }
}
