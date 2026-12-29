package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.core.TermCriteria;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.stream.Collectors;

/**
 * Findet in einem Foto mit vielen Teilen das mittlere und räumt die anderen weg.
 *
 * <p>Am Bildrand liegen dann Teile und nicht nur Untergrund. Deshalb wird jede häufige Farbe des
 * Fotos einmal als Untergrund angenommen; richtig ist die, bei der in der Mitte etwas mit vier
 * geraden Seiten übrig bleibt.
 */
final class PieceIsolator {

    private static final int WORK_SIZE = 640;
    private static final int COLORS = 7;
    /** So weit darf eine Farbe vom beleuchteten oder beschatteten Untergrund abweichen. */
    static final double[] TOLERANCES = {20, 32};
    /** Abstand, um den sich berührende Teile zum Trennen schrumpfen, als Anteil des Bilds. */
    private static final double[] SHRINK = {0.022, 0.012, 0.004, 0.034};

    private PieceIsolator() {
    }

    static final class Isolated {
        final Mat photo;
        final Mat mask;
        /** Wo die linke obere Ecke im ganzen Foto liegt. */
        final int x;
        final int y;

        Isolated(Mat photo, Mat mask, int x, int y) {
            this.photo = photo;
            this.mask = mask;
            this.x = x;
            this.y = y;
        }

        void release() {
            photo.release();
            mask.release();
        }
    }

    /** Ausschnitt um das mittlere Teil, die Nachbarn mit Untergrund übermalt; oder {@code null}. */
    static Isolated isolate(Mat photo) {
        try (Scope scope = new Scope()) {
            Mat small = scope.add(Images.limitSize(photo, WORK_SIZE));
            Mat smooth = scope.mat();
            Imgproc.medianBlur(small, smooth, 5);
            Found found = find(smooth);
            if (found == null) {
                return null;
            }
            scope.add(found.piece);
            scope.add(found.background);
            return clear(photo, small, found.piece, found.background);
        }
    }

    /**
     * @param small      verkleinertes Foto
     * @param piece      Maske des Teils darin
     * @param background Maske des Untergrunds darin
     */
    static Isolated clear(Mat photo, Mat small, Mat piece, Mat background) {
        try (Scope scope = new Scope()) {
            double side = Math.sqrt(Core.countNonZero(piece));
            Rect box = PieceSegmenter.grow(Imgproc.boundingRect(piece),
                    (int) (0.3 * side), small.size());
            // Alles außer dem Teil und seinem Rand bekommt die Farbe des Untergrunds ringsum.
            Mat table = scope.add(PieceSegmenter.spread(scope.add(toFloat(small)),
                    background, 0.3 * side));
            table.convertTo(table, CvType.CV_8UC3);
            Mat near = scope.mat();
            Imgproc.dilate(piece, near, scope.add(PieceSegmenter.disc(0.04 * side)));
            Mat others = scope.mat();
            Core.bitwise_or(near, background, others);
            Core.bitwise_not(others, others);
            Imgproc.dilate(others, others, scope.add(PieceSegmenter.disc(0.05 * side)));
            others.setTo(new Scalar(0), near);

            double zoom = (double) photo.cols() / small.cols();
            Rect large = new Rect((int) (box.x * zoom), (int) (box.y * zoom),
                    (int) (box.width * zoom), (int) (box.height * zoom));
            large = PieceSegmenter.grow(large, 0, photo.size());
            Mat result = photo.submat(large).clone();
            Mat fill = scope.mat();
            Mat where = scope.mat();
            Imgproc.resize(scope.add(table.submat(box)), fill, large.size(), 0, 0,
                    Imgproc.INTER_LINEAR);
            Imgproc.resize(scope.add(others.submat(box)), where, large.size(), 0, 0,
                    Imgproc.INTER_NEAREST);
            fill.copyTo(result, where);
            // Rundum Untergrund, auch wenn das Teil nahe am Bildrand liegt.
            int frame = Math.max(4, large.width / 12);
            Mat framed = new Mat();
            Scalar color = Core.mean(small, background);
            Core.copyMakeBorder(result, framed, frame, frame, frame, frame,
                    Core.BORDER_CONSTANT, color);
            result.release();
            Mat mask = scope.mat();
            Imgproc.resize(scope.add(piece.submat(box)), mask, large.size(), 0, 0,
                    Imgproc.INTER_LINEAR);
            Mat framedMask = new Mat();
            Core.copyMakeBorder(mask, framedMask, frame, frame, frame, frame,
                    Core.BORDER_CONSTANT, new Scalar(0));
            return new Isolated(framed, framedMask, large.x - frame, large.y - frame);
        }
    }

    private static final class Found {
        final Mat piece;
        final Mat background;
        final double quality;

        Found(Mat piece, Mat background, double quality) {
            this.piece = piece;
            this.background = background;
            this.quality = quality;
        }
    }

    private static Found find(Mat bgr) {
        try (Scope scope = new Scope()) {
            Mat image = scope.add(toFloat(bgr));
            float[] pixels = new float[(int) (3 * image.total())];
            image.get(0, 0, pixels);
            List<Found> all = commonColors(image).parallelStream()
                    .flatMap(color -> Arrays.stream(TOLERANCES).mapToObj(
                            t -> middlePiece(background(pixels, color, t, bgr.size()))))
                    .filter(Objects::nonNull)
                    .collect(Collectors.toList());
            Found best = null;
            for (Found found : all) {
                if (best == null || found.quality > best.quality) {
                    best = found;
                }
            }
            for (Found found : all) {
                if (found != best) {
                    found.piece.release();
                    found.background.release();
                }
            }
            return best;
        }
    }

    static List<float[]> commonColors(Mat image) {
        try (Scope scope = new Scope()) {
            Mat few = scope.mat();
            Imgproc.resize(image, few, new Size(160, 160), 0, 0, Imgproc.INTER_NEAREST);
            Mat samples = scope.add(few.reshape(1, (int) few.total()));
            Mat labels = scope.mat();
            Mat centers = scope.mat();
            Core.setRNGSeed(7);
            Core.kmeans(samples, COLORS, labels,
                    new TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 20, 0.5), 2,
                    Core.KMEANS_PP_CENTERS, centers);
            List<float[]> result = new ArrayList<>();
            for (int i = 0; i < centers.rows(); i++) {
                float[] color = new float[3];
                centers.get(i, 0, color);
                result.add(color);
            }
            return result;
        }
    }

    /** 255, wo die Farbe zum heller oder dunkler beleuchteten Untergrund passt. */
    static Mat background(float[] pixels, float[] color, double tolerance, Size size) {
        byte[] result = new byte[pixels.length / 3];
        double norm = color[0] * color[0] + color[1] * color[1] + color[2] * color[2] + 1;
        for (int i = 0; i < result.length; i++) {
            double dot = 0;
            for (int c = 0; c < 3; c++) {
                dot += pixels[3 * i + c] * color[c];
            }
            double shade = Math.max(0.1, Math.min(1.35, dot / norm));
            double sum = 0;
            for (int c = 0; c < 3; c++) {
                double d = pixels[3 * i + c] - shade * color[c];
                sum += d * d;
            }
            result[i] = (byte) (sum < tolerance * tolerance ? 255 : 0);
        }
        Mat mat = new Mat(size, CvType.CV_8U);
        mat.put(0, 0, result);
        return mat;
    }

    private static Found middlePiece(Mat background) {
        double share = Core.countNonZero(background) / (double) background.total();
        if (share < 0.08) {
            background.release();
            return null;
        }
        try (Scope scope = new Scope()) {
            Mat things = scope.mat();
            Core.bitwise_not(background, things);
            Mat best = null;
            double quality = 0;
            int size = Math.min(background.cols(), background.rows());
            for (double shrink : SHRINK) {
                Mat piece = separate(things, Math.max(1, shrink * size));
                if (piece == null) {
                    continue;
                }
                double q = PieceSegmenter.quality(piece)
                        * (0.4 + 0.6 * surrounded(piece, background));
                if (q > quality * 1.03) {
                    if (best != null) {
                        best.release();
                    }
                    best = piece;
                    quality = q;
                } else {
                    piece.release();
                }
            }
            if (best == null) {
                background.release();
                return null;
            }
            return new Found(best, background, quality);
        }
    }

    /**
     * Anteil des Untergrunds in einem Ring mit etwas Abstand um das Teil. Direkt daneben liegt sein
     * Schatten; hält man ihn für den Untergrund, fällt es hier auf.
     */
    static double surrounded(Mat piece, Mat background) {
        try (Scope scope = new Scope()) {
            double side = Math.sqrt(Core.countNonZero(piece));
            Mat inner = scope.mat();
            Mat ring = scope.mat();
            Imgproc.dilate(piece, inner, scope.add(PieceSegmenter.disc(0.1 * side)));
            Imgproc.dilate(inner, ring, scope.add(PieceSegmenter.disc(0.08 * side)));
            ring.setTo(new Scalar(0), inner);
            double size = Math.max(1, Core.countNonZero(ring));
            Core.bitwise_and(ring, background, ring);
            return Core.countNonZero(ring) / size;
        }
    }

    /** Das mittlere Teil; sich nur knapp berührende Nachbarn bleiben weg. */
    private static Mat separate(Mat things, double radius) {
        try (Scope scope = new Scope()) {
            Mat cores = scope.mat();
            Imgproc.erode(things, cores, scope.add(PieceSegmenter.disc(radius)), new Point(-1, -1),
                    1, Core.BORDER_CONSTANT, new Scalar(0));
            MatOfPoint contour = middle(cores);
            if (contour == null) {
                return null;
            }
            scope.add(contour);
            Mat core = scope.add(Mat.zeros(things.size(), CvType.CV_8U));
            Imgproc.drawContours(core, Collections.singletonList(contour), 0, new Scalar(255), -1);
            Mat rest = scope.add(cores.clone());
            rest.setTo(new Scalar(0), core);
            // Jedes Pixel gehört zum nächsten Kern.
            Mat toCore = scope.add(distanceTo(core));
            Mat toRest = scope.add(distanceTo(rest));
            Mat piece = new Mat();
            Core.compare(toCore, toRest, piece, Core.CMP_LT);
            Mat close = scope.mat();
            Core.compare(toCore, new Scalar(1.5 * radius + 1.5), close, Core.CMP_LE);
            Core.bitwise_and(piece, close, piece);
            Mat filled = scope.mat();
            Core.bitwise_or(things, core, filled);
            Core.bitwise_and(piece, filled, piece);
            // Löcher im Inneren schließen, etwa wo das Muster die Farbe des Untergrunds hat.
            MatOfPoint outline = PieceSegmenter.bestContour(piece);
            if (outline != null) {
                piece.setTo(new Scalar(0));
                Imgproc.drawContours(piece, Collections.singletonList(outline), 0,
                        new Scalar(255), -1);
                outline.release();
            }
            return piece;
        }
    }

    /** Bei vielen Teilen zählt die Nähe zur Bildmitte mehr als die Größe. */
    private static MatOfPoint middle(Mat mask) {
        try (Scope scope = new Scope()) {
            List<MatOfPoint> contours = new ArrayList<>();
            Imgproc.findContours(mask, contours, scope.mat(), Imgproc.RETR_EXTERNAL,
                    Imgproc.CHAIN_APPROX_NONE);
            Point center = new Point(mask.cols() / 2.0, mask.rows() / 2.0);
            double reach = Math.min(center.x, center.y);
            MatOfPoint best = null;
            double bestScore = 0;
            for (MatOfPoint contour : contours) {
                scope.add(contour);
                double area = Imgproc.contourArea(contour);
                if (area < 0.003 * mask.total() || area > 0.9 * mask.total()) {
                    continue;
                }
                Rect box = Imgproc.boundingRect(contour);
                double away = Math.hypot(box.x + box.width / 2.0 - center.x,
                        box.y + box.height / 2.0 - center.y) / reach;
                double score = Math.sqrt(area) * Math.exp(-3 * away);
                if (score > bestScore) {
                    bestScore = score;
                    best = contour;
                }
            }
            return best == null ? null : new MatOfPoint(best.toArray());
        }
    }

    private static Mat distanceTo(Mat mask) {
        Mat inverse = new Mat();
        Core.bitwise_not(mask, inverse);
        Mat distance = new Mat();
        Imgproc.distanceTransform(inverse, distance, Imgproc.DIST_L2, 5);
        inverse.release();
        return distance;
    }

    static Mat toFloat(Mat bgr) {
        Mat result = new Mat();
        bgr.convertTo(result, CvType.CV_32FC3);
        return result;
    }
}
