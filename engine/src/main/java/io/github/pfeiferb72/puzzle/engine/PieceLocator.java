package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgproc.Moments;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Sucht den Platz eines Teils in der Vorlage.
 *
 * <p>Die grobe Stufe probiert jede Lage in allen Drehungen und drei Größen. Die besten Treffer
 * werden in höherer Auflösung nachgerechnet. Verglichen werden Struktur (Kreuzkorrelation, gegen
 * Belichtung unempfindlich), Kontrast und mittlere Farbe.
 */
public final class PieceLocator {

    private static final int COARSE_ANGLE_STEP = 15;
    private static final double[] COARSE_SCALES = {0.88, 1.0, 1.13};
    private static final int PEAKS_PER_TEMPLATE = 4;
    private static final int[] KEEP = {70, 14, 14};

    /** Stabilisiert den Vergleich einfarbiger Flächen. */
    static final double contrastFloor = 30;
    static final double colorPenalty = 0.2;
    static final double colorRange = 60;
    static final double lightnessWeight = 0.4;
    static double occupiedPenalty = 0.25;

    private static final int BASE_SIDE = 128;

    private final Reference reference;

    public PieceLocator(Reference reference) {
        this.reference = reference;
    }

    /**
     * @param progress bisheriger Stand oder {@code null}
     * @param limit    höchstens so viele Vorschläge
     * @return Vorschläge, bester zuerst
     */
    public List<Match> locate(Piece piece, Progress progress, int limit) {
        // Parallel wird hier über die Schablonen gerechnet. Würde OpenCV jede einzelne
        // Korrelation zusätzlich aufteilen, stünden sich auf dem Handy die Threads im Weg.
        int threads = Core.getNumThreads();
        Core.setNumThreads(1);
        try {
            return search(piece, progress, limit);
        } finally {
            Core.setNumThreads(threads);
        }
    }

    private List<Match> search(Piece piece, Progress progress, int limit) {
        Template.Source source = new Template.Source(piece, reference.detail);
        List<Candidate> candidates = coarse(source, progress);
        double angleStep = COARSE_ANGLE_STEP / 2.0;
        double scaleStep = 0.06;
        for (int level = 1; level < reference.detail.length; level++) {
            candidates = refine(source, progress, candidates, level, angleStep, scaleStep);
            angleStep /= 2.5;
            scaleStep /= 2;
        }
        source.release();
        return toMatches(piece, source, candidates, limit);
    }


    private List<Candidate> coarse(Template.Source source, Progress progress) {
        Reference.Level level = reference.level(0);
        Mat occupied = occupiedMap(level, progress);
        int angles = 360 / COARSE_ANGLE_STEP;
        List<Candidate> pool = IntStream.range(0, angles * COARSE_SCALES.length).parallel()
                .mapToObj(i -> peaks(source, level, occupied, (i % angles) * COARSE_ANGLE_STEP,
                        COARSE_SCALES[i / angles]))
                .flatMap(List::stream)
                .collect(Collectors.toCollection(ArrayList::new));
        release(occupied);
        return distinct(pool, KEEP[0], reference.pieceSide * 0.35, 40);
    }

    /** Die besten Stellen für eine feste Drehung und Größe im ganzen Bild. */
    private static List<Candidate> peaks(Template.Source source, Reference.Level level,
            Mat occupied, double angle, double scale) {
        List<Candidate> result = new ArrayList<>();
        Template template = source.render(0, angle, scale);
        Rect all = new Rect(0, 0, level.lab.cols(), level.lab.rows());
        Mat score = scoreMap(level, template, all, occupied, false);
        if (score != null) {
            for (int i = 0; i < PEAKS_PER_TEMPLATE; i++) {
                Core.MinMaxLocResult peak = Core.minMaxLoc(score);
                result.add(new Candidate(
                        (peak.maxLoc.x + template.anchorX - level.pad) / level.scale,
                        (peak.maxLoc.y + template.anchorY - level.pad) / level.scale,
                        angle, scale, peak.maxVal));
                Imgproc.circle(score, peak.maxLoc, level.side / 2, new Scalar(-9), -1);
            }
            score.release();
        }
        template.release();
        return result;
    }

    private List<Candidate> refine(Template.Source source, Progress progress,
            List<Candidate> candidates, int levelIndex, double angleStep, double scaleStep) {
        Reference.Level level = reference.level(levelIndex);
        Mat occupied = occupiedMap(level, progress);
        int radius = Math.round(level.side * (levelIndex == 1 ? 0.2f : 0.1f)) + 1;
        Map<Long, Template> cache = new ConcurrentHashMap<>();
        List<Candidate> result = candidates.parallelStream()
                .map(c -> climb(source, level, levelIndex, occupied, cache, c, angleStep,
                        scaleStep, radius))
                .filter(Objects::nonNull)
                .collect(Collectors.toCollection(ArrayList::new));
        for (Template t : cache.values()) {
            t.release();
        }
        release(occupied);
        return distinct(result, KEEP[levelIndex], reference.pieceSide * 0.35, 40);
    }

    /** Verbessert einen Treffer zuerst grob, dann mit halber Schrittweite. */
    private static Candidate climb(Template.Source source, Reference.Level level, int levelIndex,
            Mat occupied, Map<Long, Template> cache, Candidate c, double angleStep,
            double scaleStep, int radius) {
        Candidate best = null;
        Candidate start = c;
        for (int pass = 0; pass < 2; pass++) {
            for (int a = -1; a <= 1; a++) {
                for (int s = -1; s <= 1; s++) {
                    if (pass == 1 && a == 0 && s == 0) {
                        continue;
                    }
                    Candidate tried = tryAt(source, level, levelIndex, occupied, cache, start,
                            start.angle + a * angleStep, start.scale * (1 + s * scaleStep),
                            pass == 0 ? radius : 2);
                    if (tried != null && (best == null || tried.score > best.score)) {
                        best = tried;
                    }
                }
            }
            if (best == null) {
                return null;
            }
            start = best;
            angleStep /= 2;
            scaleStep /= 2;
        }
        return best;
    }

    private static Candidate tryAt(Template.Source source, Reference.Level level, int levelIndex,
            Mat occupied, Map<Long, Template> cache, Candidate around, double angle, double scale,
            int radius) {
        if (scale < 0.75 || scale > 1.32) {
            return null;
        }
        long key = Math.round(((angle % 360) + 360) % 360 * 20) * 100000L
                + Math.round(scale * 1000);
        Template template = cache.computeIfAbsent(key,
                k -> source.render(levelIndex, angle, scale));
        int cx = (int) Math.round(around.x * level.scale + level.pad - template.anchorX);
        int cy = (int) Math.round(around.y * level.scale + level.pad - template.anchorY);
        int x0 = Math.max(0, cx - radius);
        int y0 = Math.max(0, cy - radius);
        int x1 = Math.min(level.lab.cols(), cx + radius + 1 + template.lab.cols());
        int y1 = Math.min(level.lab.rows(), cy + radius + 1 + template.lab.rows());
        Rect window = new Rect(x0, y0, Math.max(0, x1 - x0), Math.max(0, y1 - y0));
        Mat score = scoreMap(level, template, window, occupied, true);
        if (score == null) {
            return null;
        }
        Core.MinMaxLocResult peak = Core.minMaxLoc(score);
        score.release();
        return new Candidate(
                (x0 + peak.maxLoc.x + template.anchorX - level.pad) / level.scale,
                (y0 + peak.maxLoc.y + template.anchorY - level.pad) / level.scale,
                angle, scale, peak.maxVal);
    }

    /** Bewertung für jede Lage der Schablone im Fenster; {@code null}, wenn sie nicht passt. */
    private static Mat scoreMap(Reference.Level level, Template t, Rect window, Mat occupied,
            boolean exact) {
        int w = window.width - t.lab.cols() + 1;
        int h = window.height - t.lab.rows() + 1;
        if (w < 1 || h < 1 || t.pixels < 20) {
            return null;
        }
        Rect centers = new Rect(window.x + t.centerX, window.y + t.centerY, w, h);
        Mat variance = level.variance.submat(centers);
        Mat covariance = exact ? exactCovariance(level, t, window, variance)
                : fastCovariance(level, t, window, variance);

        // (2·cov + c) / (σt² + σr² + c)
        Mat numerator = new Mat();
        Core.addWeighted(covariance, 2, covariance, 0, contrastFloor, numerator);
        Mat denominator = new Mat();
        Core.add(variance, new Scalar(t.variance + contrastFloor), denominator);
        Mat score = new Mat();
        Core.divide(numerator, denominator, score);

        Mat means = level.mean.submat(centers);
        Mat color = Images.colorDistance(means, t.mean, lightnessWeight);
        Core.min(color, new Scalar(colorRange), color);
        Core.addWeighted(score, 1, color, -colorPenalty / colorRange, 0, score);
        if (occupied != null) {
            Mat taken = occupied.submat(centers);
            Core.addWeighted(score, 1, taken, -occupiedPenalty, 0, score);
            taken.release();
        }
        release(variance, covariance, numerator, denominator, means, color);
        return score;
    }

    /** Kovarianz aus der maskierten Kreuzkorrelation; genau, aber teuer. */
    private static Mat exactCovariance(Reference.Level level, Template t, Rect window,
            Mat variance) {
        Mat area = level.lab.submat(window);
        Mat ncc = new Mat();
        Imgproc.matchTemplate(area, t.lab, ncc, Imgproc.TM_CCOEFF_NORMED, t.mask);
        Core.patchNaNs(ncc, 0);
        Core.min(ncc, new Scalar(1), ncc);
        Core.max(ncc, new Scalar(-1), ncc);
        Mat deviation = new Mat();
        Core.sqrt(variance, deviation);
        Core.multiply(ncc, deviation, ncc, Math.sqrt(t.variance));
        release(area, deviation);
        return ncc;
    }

    /**
     * Eine einzige Korrelation mit der mittelwertfreien Schablone. Der Kontrast der Vorlage kommt
     * aus dem quadratischen Umfeld statt aus der Teileform; für die grobe Suche genügt das.
     */
    private static Mat fastCovariance(Reference.Level level, Template t, Rect window,
            Mat variance) {
        Mat area = level.lab.submat(window);
        Mat covariance = new Mat();
        Imgproc.matchTemplate(area, t.centered, covariance, Imgproc.TM_CCORR);
        Mat bound = new Mat();
        Core.sqrt(variance, bound);
        Core.multiply(bound, new Scalar(Math.sqrt(t.variance)), bound);
        Core.multiply(covariance, new Scalar(1.0 / t.pixels), covariance);
        Core.min(covariance, bound, covariance);
        release(area, bound);
        return covariance;
    }

    /** Native Speicherblöcke sofort freigeben; der Garbage Collector sieht ihre Größe nicht. */
    static void release(Mat... mats) {
        for (Mat mat : mats) {
            if (mat != null) {
                mat.release();
            }
        }
    }

    private Mat occupiedMap(Reference.Level level, Progress progress) {
        if (progress == null) {
            return null;
        }
        Mat inner = new Mat();
        Imgproc.resize(progress.filled, inner,
                new Size(level.lab.cols() - 2 * level.pad, level.lab.rows() - 2 * level.pad),
                0, 0, Imgproc.INTER_LINEAR);
        Mat padded = new Mat();
        Core.copyMakeBorder(inner, padded, level.pad, level.pad, level.pad, level.pad,
                Core.BORDER_REPLICATE);
        inner.release();
        return padded;
    }

    /** Beste Treffer ohne Dubletten; gleiche Lage in deutlich anderer Drehung zählt eigens. */
    private static List<Candidate> distinct(List<Candidate> pool, int keep, double radius,
            double angleRadius) {
        pool.sort((a, b) -> Double.compare(b.score, a.score));
        List<Candidate> result = new ArrayList<>();
        for (Candidate c : pool) {
            boolean duplicate = false;
            for (Candidate r : result) {
                double turn = Math.abs(((c.angle - r.angle) % 360 + 540) % 360 - 180);
                if (Math.hypot(c.x - r.x, c.y - r.y) < radius && turn < angleRadius) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                result.add(c);
                if (result.size() == keep) {
                    break;
                }
            }
        }
        return result;
    }

    private List<Match> toMatches(Piece piece, Template.Source source, List<Candidate> candidates,
            int limit) {
        List<Candidate> places = distinct(candidates, 8, reference.pieceSide * 0.5, 999);
        double[] confidence = Confidence.estimate(places);
        List<Match> result = new ArrayList<>();
        for (int i = 0; i < places.size() && i < limit; i++) {
            Candidate c = places.get(i);
            double scale = c.scale * reference.pieceSide / Math.sqrt(piece.area);
            // Schwerpunkt statt Ausschnittsmitte: Nasen verschieben sonst die Zelle.
            double a = Math.toRadians(-c.angle);
            double mx = c.x + scale * (source.centroid.x * Math.cos(a)
                    - source.centroid.y * Math.sin(a));
            double my = c.y + scale * (source.centroid.x * Math.sin(a)
                    + source.centroid.y * Math.cos(a));
            int column = cell(mx, reference.width, reference.columns);
            int row = cell(my, reference.height, reference.rows);
            double rotation = ((-c.angle) % 360 + 360) % 360;
            result.add(new Match(c.x / reference.width, c.y / reference.height, rotation, scale,
                    c.score, confidence[i], column, row));
        }
        return result;
    }

    private static int cell(double position, double size, int count) {
        return Math.max(1, Math.min(count, (int) Math.floor(position / size * count) + 1));
    }

    static final class Candidate {
        final double x;
        final double y;
        /** OpenCV-Richtung: positiv gegen den Uhrzeigersinn. */
        final double angle;
        final double scale;
        final double score;

        Candidate(double x, double y, double angle, double scale, double score) {
            this.x = x;
            this.y = y;
            this.angle = angle;
            this.scale = scale;
            this.score = score;
        }
    }

    /** Das Teil, gedreht und auf eine Suchstufe verkleinert. */
    static final class Template {
        Mat lab;
        Mat mask;
        /** Schablone ohne Mittelwert, außerhalb der Maske 0. */
        Mat centered;
        double[] mean;
        double variance;
        int pixels;
        /** Mitte des Teilebilds relativ zur linken oberen Ecke der Schablone. */
        double anchorX;
        double anchorY;
        int centerX;
        int centerY;

        void release() {
            lab.release();
            mask.release();
            centered.release();
        }

        static final class Source {
            private final int[] detail;
            private final Mat[] lab;
            private final Mat[] mask;
            private final double[] side;
            /** Schwerpunkt relativ zur Bildmitte, in Pixeln des Teilebilds. */
            final Point centroid;

            Source(Piece piece, int[] detail) {
                this.detail = detail;
                lab = new Mat[detail.length];
                mask = new Mat[detail.length];
                side = new double[detail.length];
                double original = Math.sqrt(piece.area);
                double factor = Math.min(1, BASE_SIDE / original);
                Mat bgr = Images.scale(piece.bgr, factor);
                Mat m = new Mat();
                Imgproc.resize(piece.mask, m, bgr.size(), 0, 0, Imgproc.INTER_AREA);
                Imgproc.threshold(m, m, 200, 255, Imgproc.THRESH_BINARY);
                // Schnittkante und Schatten weglassen.
                int r = Math.max(1, (int) Math.round(original * factor * 0.035));
                Imgproc.erode(m, m, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,
                        new Size(2 * r + 1, 2 * r + 1)), new Point(-1, -1), 1,
                        Core.BORDER_CONSTANT, new Scalar(0));

                Moments moments = Imgproc.moments(piece.mask, true);
                centroid = new Point(moments.m10 / moments.m00 - piece.center().x,
                        moments.m01 / moments.m00 - piece.center().y);

                Mat full = Images.toLabFloat(bgr);
                Reference.Level.weightColors(full);
                fillOutside(full, m);
                for (int i = 0; i < lab.length; i++) {
                    double want = Math.min(1, 2.0 * detail[i] / (original * factor));
                    lab[i] = Images.scale(full, want);
                    mask[i] = new Mat();
                    Imgproc.resize(m, mask[i], lab[i].size(), 0, 0, Imgproc.INTER_AREA);
                    side[i] = original * factor * want;
                }
                PieceLocator.release(bgr, m, full);
            }

            void release() {
                PieceLocator.release(lab);
                PieceLocator.release(mask);
            }

            /** Führt die Randfarben nach außen fort, damit beim Verkleinern nichts einblutet. */
            private static void fillOutside(Mat lab, Mat mask) {
                Mat weight = new Mat();
                mask.convertTo(weight, CvType.CV_32F, 1 / 255.0);
                Mat outside = new Mat();
                Core.bitwise_not(mask, outside);
                lab.setTo(new Scalar(0, 0, 0), outside);
                Mat blurred = new Mat();
                Imgproc.GaussianBlur(lab, blurred, new Size(0, 0), 5);
                Imgproc.GaussianBlur(weight, weight, new Size(0, 0), 5);
                Core.max(weight, new Scalar(1e-4), weight);
                Mat weight3 = new Mat();
                Core.merge(Arrays.asList(weight, weight, weight), weight3);
                Core.divide(blurred, weight3, blurred);
                blurred.copyTo(lab, outside);
                PieceLocator.release(weight, outside, blurred, weight3);
            }

            Template render(int level, double angle, double scale) {
                double factor = detail[level] * scale / side[level];
                Mat src = lab[level];
                int size = (int) Math.ceil(Math.hypot(src.cols(), src.rows()) * factor) + 3;
                Point center = new Point((src.cols() - 1) / 2.0, (src.rows() - 1) / 2.0);
                Mat m = Imgproc.getRotationMatrix2D(center, angle, factor);
                double c = (size - 1) / 2.0;
                m.put(0, 2, m.get(0, 2)[0] + c - center.x);
                m.put(1, 2, m.get(1, 2)[0] + c - center.y);
                Mat turned = new Mat();
                Imgproc.warpAffine(src, turned, m, new Size(size, size), Imgproc.INTER_LINEAR,
                        Core.BORDER_REPLICATE);
                Mat turnedMask = new Mat();
                Imgproc.warpAffine(mask[level], turnedMask, m, new Size(size, size),
                        Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, new Scalar(0));
                Imgproc.threshold(turnedMask, turnedMask, 160, 255, Imgproc.THRESH_BINARY);

                Template t = new Template();
                Rect box = Imgproc.boundingRect(turnedMask);
                if (box.width < 3 || box.height < 3) {
                    box = new Rect(0, 0, size, size);
                }
                t.lab = turned.submat(box).clone();
                t.anchorX = c - box.x;
                t.anchorY = c - box.y;
                t.centerX = box.width / 2;
                t.centerY = box.height / 2;
                Mat mask8 = turnedMask.submat(box);
                t.pixels = Core.countNonZero(mask8);
                MatOfDouble mean = new MatOfDouble();
                MatOfDouble deviation = new MatOfDouble();
                Core.meanStdDev(t.lab, mean, deviation, mask8);
                t.mean = mean.toArray();
                for (double d : deviation.toArray()) {
                    t.variance += d * d;
                }
                PieceLocator.release(mean, deviation);
                Mat one = new Mat();
                mask8.convertTo(one, CvType.CV_32F, 1 / 255.0);
                t.mask = new Mat();
                Core.merge(Arrays.asList(one, one, one), t.mask);
                t.centered = new Mat();
                Core.subtract(t.lab, new Scalar(t.mean), t.centered);
                Core.multiply(t.centered, t.mask, t.centered);
                PieceLocator.release(m, turned, turnedMask, mask8, one);
                return t;
            }
        }
    }
}
