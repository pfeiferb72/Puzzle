package io.github.pfeiferb72.puzzle.engine;

import org.opencv.calib3d.Calib3d;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.DMatch;
import org.opencv.core.KeyPoint;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDMatch;
import org.opencv.core.MatOfKeyPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.features2d.DescriptorMatcher;
import org.opencv.features2d.SIFT;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Richtet ein Foto des bisherigen Puzzles an der Vorlage aus und findet belegte Stellen. */
public final class ProgressAnalyzer {

    private static final int WORK_SIZE = 1600;
    private static final int FEATURES = 6000;
    private static final float RATIO = 0.75f;
    private static final int MIN_INLIERS = 14;
    private static final double FILLED_SCORE = 0.05;

    private ProgressAnalyzer() {
    }

    /** @return {@code null}, wenn das Foto nicht sicher zur Vorlage passt */
    public static Progress analyze(Mat photo, Reference reference) {
        // Die Suche nach gleichen Bildpunkten hängt etwas vom Zufall ab. Ist erst wenig gelegt,
        // klappt manchmal erst der zweite Anlauf.
        Progress progress = align(photo, reference);
        return progress != null ? progress : align(photo, reference);
    }

    private static Progress align(Mat photo, Reference reference) {
        try (Scope scope = new Scope()) {
            Mat refSmall = scope.add(Images.limitSize(reference.bgr, WORK_SIZE));
            Mat photoSmall = scope.add(Images.limitSize(photo, WORK_SIZE));
            double refScale = (double) refSmall.cols() / reference.width;
            double photoScale = (double) photoSmall.cols() / photo.cols();

            List<Point> inReference = new ArrayList<>();
            List<Point> inPhoto = new ArrayList<>();
            match(refSmall, photoSmall, inReference, inPhoto);
            if (inReference.size() < MIN_INLIERS) {
                return null;
            }
            for (Point p : inReference) {
                p.x /= refScale;
                p.y /= refScale;
            }
            for (Point p : inPhoto) {
                p.x /= photoScale;
                p.y /= photoScale;
            }
            MatOfPoint2f from = scope.add(new MatOfPoint2f(inReference.toArray(new Point[0])));
            MatOfPoint2f to = scope.add(new MatOfPoint2f(inPhoto.toArray(new Point[0])));
            Mat inliers = scope.mat();
            Core.setRNGSeed(7);
            Mat h = scope.add(Calib3d.findHomography(from, to, Calib3d.RANSAC,
                    4 / photoScale, inliers, 4000, 0.997));
            if (h.empty() || Core.countNonZero(inliers) < MIN_INLIERS
                    || !plausible(h, reference, photo.size())) {
                return null;
            }
            double[] matrix = new double[9];
            h.get(0, 0, matrix);

            List<Point> anchors = new ArrayList<>();
            byte[] good = new byte[(int) inliers.total()];
            inliers.get(0, 0, good);
            for (int i = 0; i < good.length; i++) {
                if (good[i] != 0) {
                    anchors.add(inReference.get(i));
                }
            }
            Mat filled = filledMap(photo, reference, h, anchors);
            GapMap gaps = gapMap(photo, reference, h, filled);
            if (gaps != null) {
                // Genauer als der grobe Vergleich, vor allem auf einfarbigen Flächen.
                Size size = filled.size();
                filled.release();
                filled = gaps.filled(size, reference.pieceSide);
            }
            return new Progress(photo.cols(), photo.rows(), filled, Core.mean(filled).val[0],
                    matrix, gaps);
        }
    }

    /** Feine Karte der Lücken; {@code null}, wenn das Foto dafür zu grob ist. */
    private static GapMap gapMap(Mat photo, Reference reference, Mat h, Mat filled) {
        double zoom = magnification(h, reference);
        double scale = GapMap.scaleFor(reference, zoom);
        if (scale == 0) {
            return null;
        }
        try (Scope scope = new Scope()) {
            double shrink = Math.min(1, 1.5 * scale / zoom);
            Mat small = scope.add(Images.scale(photo, shrink));
            // Mit einem Teil Rand ringsum: Dort ist der Tisch zu sehen.
            int border = (int) Math.round(reference.pieceSide * scale);
            Size inner = new Size(Math.round(reference.width * scale),
                    Math.round(reference.height * scale));
            Size outer = new Size(inner.width + 2 * border, inner.height + 2 * border);
            Mat toRef = scope.add(new Mat(3, 3, CvType.CV_64F));
            toRef.put(0, 0, 1 / scale, 0, -border / scale, 0, 1 / scale, -border / scale,
                    0, 0, 1);
            Mat toSmall = scope.add(new Mat(3, 3, CvType.CV_64F));
            toSmall.put(0, 0, shrink, 0, 0, 0, shrink, 0, 0, 0, 1);
            Mat chain = scope.mat();
            Core.gemm(h, toRef, 1, scope.mat(), 0, chain);
            Core.gemm(toSmall, chain, 1, scope.mat(), 0, chain);
            int flags = Imgproc.INTER_LINEAR | Imgproc.WARP_INVERSE_MAP;
            Mat flat = scope.mat();
            Imgproc.warpPerspective(small, flat, chain, outer, flags, Core.BORDER_REPLICATE);
            Mat ones = scope.add(new Mat(small.size(), CvType.CV_32F, new Scalar(1)));
            Mat visible = scope.mat();
            Imgproc.warpPerspective(ones, visible, chain, outer, flags, Core.BORDER_CONSTANT,
                    new Scalar(0));
            Rect puzzle = new Rect(border, border, (int) inner.width, (int) inner.height);
            Mat around = scope.add(surroundings(flat, visible, puzzle, border));
            return GapMap.build(scope.add(flat.submat(puzzle)),
                    scope.add(visible.submat(puzzle).clone()), filled, around, reference, scale);
        }
    }

    /** Farben neben dem Puzzle, mit etwas Abstand zu seiner Kante. */
    private static Mat surroundings(Mat flat, Mat visible, Rect puzzle, int border) {
        try (Scope scope = new Scope()) {
            Mat lab = scope.add(Images.toLabFloat(flat));
            Reference.CoarseLevel.weightColors(lab);
            float[] seen = new float[(int) visible.total()];
            visible.get(0, 0, seen);
            int gap = border / 3;
            int step = Math.max(2, border / 6);
            List<float[]> colors = new ArrayList<>();
            float[] pixel = new float[3];
            for (int y = 0; y < lab.rows(); y += step) {
                for (int x = 0; x < lab.cols(); x += step) {
                    boolean near = x >= puzzle.x - gap && x < puzzle.x + puzzle.width + gap
                            && y >= puzzle.y - gap && y < puzzle.y + puzzle.height + gap;
                    if (!near && seen[y * lab.cols() + x] > 0.99) {
                        lab.get(y, x, pixel);
                        colors.add(pixel.clone());
                    }
                }
            }
            Mat result = new Mat(colors.size(), 1, CvType.CV_32FC3);
            for (int i = 0; i < colors.size(); i++) {
                result.put(i, 0, colors.get(i));
            }
            return result;
        }
    }

    private static void match(Mat a, Mat b, List<Point> inA, List<Point> inB) {
        try (Scope scope = new Scope()) {
            SIFT sift = SIFT.create(FEATURES);
            MatOfKeyPoint keysA = scope.add(new MatOfKeyPoint());
            MatOfKeyPoint keysB = scope.add(new MatOfKeyPoint());
            Mat describeA = scope.mat();
            Mat describeB = scope.mat();
            Mat grayA = scope.mat();
            Mat grayB = scope.mat();
            Imgproc.cvtColor(a, grayA, Imgproc.COLOR_BGR2GRAY);
            Imgproc.cvtColor(b, grayB, Imgproc.COLOR_BGR2GRAY);
            sift.detectAndCompute(grayA, scope.mat(), keysA, describeA);
            sift.detectAndCompute(grayB, scope.mat(), keysB, describeB);
            if (describeA.rows() < MIN_INLIERS || describeB.rows() < MIN_INLIERS) {
                return;
            }
            List<MatOfDMatch> pairs = new ArrayList<>();
            DescriptorMatcher.create(DescriptorMatcher.FLANNBASED)
                    .knnMatch(describeB, describeA, pairs, 2);
            KeyPoint[] a1 = keysA.toArray();
            KeyPoint[] b1 = keysB.toArray();
            for (MatOfDMatch pair : pairs) {
                scope.add(pair);
                DMatch[] m = pair.toArray();
                if (m.length == 2 && m[0].distance < RATIO * m[1].distance) {
                    inA.add(a1[m[0].trainIdx].pt);
                    inB.add(b1[m[0].queryIdx].pt);
                }
            }
        }
    }

    /** Das Puzzle muss als konvexes, nicht gespiegeltes Viereck brauchbarer Größe erscheinen. */
    private static boolean plausible(Mat h, Reference reference, Size photo) {
        try (Scope scope = new Scope()) {
            double w = reference.width;
            double t = reference.height;
            MatOfPoint2f corners = scope.add(new MatOfPoint2f(new Point(0, 0), new Point(w, 0),
                    new Point(w, t), new Point(0, t)));
            MatOfPoint2f mapped = scope.add(new MatOfPoint2f());
            Core.perspectiveTransform(corners, mapped, h);
            Point[] p = mapped.toArray();
            double area = 0;
            for (int i = 0; i < 4; i++) {
                Point a = p[i];
                Point b = p[(i + 1) % 4];
                Point c = p[(i + 2) % 4];
                double cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
                if (!(cross > 0)) {
                    return false;
                }
                area += (a.x * b.y - b.x * a.y) / 2;
            }
            return area > 0.02 * photo.area() && area < 60 * photo.area();
        }
    }

    private static Mat filledMap(Mat photo, Reference reference, Mat h, List<Point> anchors) {
        Reference.CoarseLevel level = reference.coarseLevel();
        try (Scope scope = new Scope()) {
            Rect inner = new Rect(level.pad, level.pad, level.lab.cols() - 2 * level.pad,
                    level.lab.rows() - 2 * level.pad);
            Mat ref = scope.add(level.lab.submat(inner));

            // Foto -> Vorlage in grober Auflösung; vorher verkleinern, sonst rauscht es.
            double sx = (double) inner.width / reference.width;
            double sy = (double) inner.height / reference.height;
            double shrink = Math.min(1, 2.0 * Math.sqrt(sx * sy) / magnification(h, reference));
            Mat small = scope.add(Images.scale(photo, shrink));
            Mat toRef = scope.add(new Mat(3, 3, CvType.CV_64F));
            toRef.put(0, 0, 1 / sx, 0, 0, 0, 1 / sy, 0, 0, 0, 1);
            Mat toSmall = scope.add(new Mat(3, 3, CvType.CV_64F));
            toSmall.put(0, 0, shrink, 0, 0, 0, shrink, 0, 0, 0, 1);
            Mat chain = scope.mat();
            Core.gemm(h, toRef, 1, scope.mat(), 0, chain);
            Core.gemm(toSmall, chain, 1, scope.mat(), 0, chain);
            Size size = inner.size();
            int flags = Imgproc.INTER_LINEAR | Imgproc.WARP_INVERSE_MAP;
            Mat flat = scope.mat();
            Imgproc.warpPerspective(small, flat, chain, size, flags, Core.BORDER_REPLICATE);
            Mat visible = scope.mat();
            Mat ones = scope.add(new Mat(small.size(), CvType.CV_32F, new Scalar(1)));
            Imgproc.warpPerspective(ones, visible, chain, size, flags, Core.BORDER_CONSTANT,
                    new Scalar(0));

            Mat lab = scope.add(Images.toLabFloat(flat));
            Reference.CoarseLevel.weightColors(lab);
            Size box = new Size(level.side | 1, level.side | 1);
            Mat mean = scope.mat();
            Imgproc.blur(lab, mean, box);
            // Beide Seiten gleich am Bildrand behandeln, sonst täuscht er Ähnlichkeit vor.
            Mat refMean = scope.mat();
            Imgproc.blur(ref, refMean, box);
            Mat product = scope.mat();
            Core.multiply(ref, ref, product);
            Mat refVariance = scope.add(centered(product, refMean, refMean, box));
            Core.multiply(lab, lab, product);
            Mat variance = scope.add(centered(product, mean, mean, box));
            Core.multiply(lab, ref, product);
            Mat covariance = scope.add(centered(product, mean, refMean, box));

            Mat numerator = scope.mat();
            Core.addWeighted(covariance, 2, covariance, 0, PieceLocator.contrastFloor, numerator);
            Mat denominator = scope.mat();
            Core.addWeighted(variance, 1, refVariance, 1, PieceLocator.contrastFloor, denominator);
            Mat score = scope.mat();
            Core.divide(numerator, denominator, score);

            double[] cast = colorCast(mean, refMean, anchors, sx, sy);
            Mat difference = scope.mat();
            Core.subtract(mean, refMean, difference);
            Mat color = scope.add(Images.colorDistance(difference, cast,
                    PieceLocator.lightnessWeight));
            Core.addWeighted(score, 1, color, -1 / 60.0, 0, score);

            Mat filled = new Mat();
            Imgproc.threshold(score, filled, FILLED_SCORE, 1, Imgproc.THRESH_BINARY);
            Core.multiply(filled, visible, filled);
            Imgproc.medianBlur(filled, filled, 5);
            Imgproc.blur(filled, filled, new Size(level.side * 3 / 4 | 1, level.side * 3 / 4 | 1));
            return filled;
        }
    }

    private static Mat centered(Mat product, Mat meanA, Mat meanB, Size box) {
        try (Scope scope = new Scope()) {
            Mat average = scope.mat();
            Imgproc.blur(product, average, box);
            Mat means = scope.mat();
            Core.multiply(meanA, meanB, means);
            Core.subtract(average, means, average);
            return Images.sumChannels(average);
        }
    }

    /** Farbstich des Fotos, gemessen an den Stellen, die sicher zur Vorlage gehören. */
    private static double[] colorCast(Mat mean, Mat refMean, List<Point> anchors, double sx,
            double sy) {
        double[][] values = new double[3][anchors.size()];
        for (int i = 0; i < anchors.size(); i++) {
            int x = Math.max(0, Math.min(mean.cols() - 1, (int) (anchors.get(i).x * sx)));
            int y = Math.max(0, Math.min(mean.rows() - 1, (int) (anchors.get(i).y * sy)));
            double[] a = mean.get(y, x);
            double[] b = refMean.get(y, x);
            for (int c = 0; c < 3; c++) {
                values[c][i] = a[c] - b[c];
            }
        }
        double[] median = new double[3];
        for (int c = 0; c < 3; c++) {
            Arrays.sort(values[c]);
            median[c] = values[c][values[c].length / 2];
        }
        return median;
    }

    /** Fotopixel je Vorlagenpixel in der Bildmitte. */
    private static double magnification(Mat h, Reference reference) {
        double[] m = new double[9];
        h.get(0, 0, m);
        double x = reference.width / 2.0;
        double y = reference.height / 2.0;
        double[][] p = new double[3][];
        double[][] at = {{x, y}, {x + 1, y}, {x, y + 1}};
        for (int i = 0; i < 3; i++) {
            double w = m[6] * at[i][0] + m[7] * at[i][1] + m[8];
            p[i] = new double[]{(m[0] * at[i][0] + m[1] * at[i][1] + m[2]) / w,
                    (m[3] * at[i][0] + m[4] * at[i][1] + m[5]) / w};
        }
        double area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
        return Math.sqrt(Math.abs(area));
    }
}
