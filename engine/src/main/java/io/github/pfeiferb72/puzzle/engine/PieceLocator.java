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
 * <p>Ein Teil passt nur in vier Drehungen: Seine Kanten liegen parallel zum Bildrand. Die grobe
 * Stufe probiert deshalb jede Lage in diesen vier Drehungen und drei Größen; Randteile nur am
 * passenden Rand. Gibt es ein Foto des bisherigen Puzzles, kommen Lücken dazu, in die der Umriss
 * passt ({@link GapFit}). Die besten Treffer werden in höherer Auflösung nachgerechnet. Verglichen werden Struktur (Kreuzkorrelation, gegen
 * Belichtung unempfindlich), Kontrast und mittlere Farbe.
 */
public final class PieceLocator {

    private static final double[] COARSE_SCALES = {0.91, 1.0, 1.1};
    private static final int PEAKS_PER_TEMPLATE = 40;
    /** So weit darf die gefundene Drehung von den vier Achsrichtungen abweichen (Schrägfoto). */
    static final double MAX_SKEW = 6;
    /** So weit weicht die Teilgröße im Foto von der Zellengröße ab (logarithmisch). */
    static final double MAX_SCALE_ERROR = 0.17;
    /** Einfarbige Teile passen in jeder Größe irgendwohin; die richtige ist wahrscheinlicher. */
    static final double SCALE_PENALTY = 1.5;
    private static final int[] KEEP = {200, 14, 14};
    /** So viele bleiben nach dem Vorsortieren. */
    private static final int KEEP_CHECKED = 80;
    /** Mit Lückenkarte nach jeder feineren Stufe. */
    private static final int KEEP_GAPS = 16;

    /** Stabilisiert den Vergleich einfarbiger Flächen. */
    static final double contrastFloor = 30;
    static final double colorPenalty = 0.2;
    static final double colorRange = 60;
    static final double lightnessWeight = 0.4;
    static double occupiedPenalty = 0.25;

    private static final int BASE_SIDE = 128;

    private final Reference reference;
    private final StringBuilder timings = new StringBuilder();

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

    /** Dauer der Stufen der letzten Suche, zum Beispiel „grob 300 ms, 32 px 120 ms“. */
    public String timings() {
        return timings.toString();
    }

    private List<Match> search(Piece piece, Progress progress, int limit) {
        Template.Source source = new Template.Source(piece, reference.detail);
        Rules rules = new Rules(piece, reference);
        timings.setLength(0);
        long start = System.nanoTime();
        GapFit gaps = progress == null || progress.gaps == null ? null
                : new GapFit(piece, progress.gaps, reference);
        List<Candidate> candidates = coarse(source, progress, rules);
        start = lap("grob", start);
        if (gaps != null) {
            // Einfarbige Teile fallen der groben Suche nicht auf, ihr Umriss passt aber.
            candidates.addAll(gaps.scan(rules));
            start = lap(", Lücken", start);
        }
        // Grob gesehen ähneln sich viele Stellen. Lieber viele davon kurz genauer prüfen.
        candidates = preselect(source, progress, rules, gaps, candidates);
        start = lap(", Auswahl", start);
        double angleStep = 3;
        double scaleStep = 0.06;
        for (int level = 1; level < reference.detail.length; level++) {
            candidates = refine(source, progress, rules, gaps, candidates, level, angleStep, scaleStep);
            start = lap(", " + reference.detail[level] + " px", start);
            angleStep /= 2;
            scaleStep /= 2;
        }
        double rival = otherRotations(source, progress, rules, gaps, candidates);
        source.release();
        return toMatches(piece, source, rules, candidates, rival, limit, gaps != null);
    }


    /** Punkte an einer vorgegebenen Stelle; zeigt in den Messungen, ob die Suche sie übersah. */
    double scoreAt(Piece piece, Progress progress, double x, double y, double angle) {
        Template.Source source = new Template.Source(piece, reference.detail);
        Rules rules = new Rules(piece, reference);
        GapFit gaps = progress == null || progress.gaps == null ? null
                : new GapFit(piece, progress.gaps, reference);
        double scale = Math.sqrt(piece.area) / piece.shape.body;
        List<Candidate> one = new ArrayList<>();
        one.add(new Candidate(x, y, rules.angle(rules.quarter(angle)), scale, 0));
        for (int level = 1; level < reference.detail.length; level++) {
            one = refine(source, progress, rules, gaps, one, level, 3.0 / level, 0.06 / level);
        }
        source.release();
        return one.isEmpty() ? Double.NaN : one.get(0).score;
    }

    private long lap(String name, long start) {
        long now = System.nanoTime();
        timings.append(name).append(' ').append((now - start) / 1000000).append(" ms");
        return now;
    }

    private List<Candidate> coarse(Template.Source source, Progress progress, Rules rules) {
        Reference.CoarseLevel level = reference.coarseLevel();
        Mat occupied = occupiedMap(level, progress);
        List<Candidate> pool = IntStream.range(0, 4 * COARSE_SCALES.length).parallel()
                .mapToObj(i -> peaks(source, level, occupied, rules.angle(i % 4),
                        rules.scale(COARSE_SCALES[i / 4]), rules.get(i % 4)))
                .flatMap(List::stream)
                .collect(Collectors.toCollection(ArrayList::new));
        release(occupied);
        return distinct(pool, KEEP[0], reference.pieceSide * 0.35, 40);
    }

    /** Die besten Stellen für eine feste Drehung und Größe im ganzen Bild. */
    private static List<Candidate> peaks(Template.Source source, Reference.CoarseLevel level,
            Mat occupied, double angle, double scale, BorderRule rule) {
        List<Candidate> result = new ArrayList<>();
        Template template = source.render(0, angle, scale);
        template.flattenLight();
        Rect all = new Rect(0, 0, level.lab.cols(), level.lab.rows());
        Mat score = scoreMap(level, template, all, occupied);
        if (score != null) {
            applyRule(score, rule, template, level);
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

    /** Zieht die Randregel von jeder Lage der Schablone ab. */
    private static void applyRule(Mat score, BorderRule rule, Template t,
            Reference.CoarseLevel level) {
        int w = score.cols();
        int h = score.rows();
        float[] values = new float[w * h];
        score.get(0, 0, values);
        for (int y = 0; y < h; y++) {
            double cy = (y + t.anchorY - level.pad) / level.scale;
            for (int x = 0; x < w; x++) {
                double cx = (x + t.anchorX - level.pad) / level.scale;
                values[y * w + x] -= (float) rule.penalty(cx, cy);
            }
        }
        score.put(0, 0, values);
    }

    /** Die vier erlaubten Drehungen samt Randregel. */
    static final class Rules {
        private final double axis;
        private final BorderRule[] rules = new BorderRule[4];
        /** Größe, bei der das Viereck des Teils genau eine Zelle füllt. */
        private final double cellScale;

        Rules(Piece piece, Reference reference) {
            PieceShape shape = piece.shape;
            axis = shape.axis;
            cellScale = Math.sqrt(piece.area) / shape.body;
            for (int k = 0; k < 4; k++) {
                rules[k] = new BorderRule(shape, angle(k), reference);
            }
        }

        /** OpenCV-Winkel, bei dem die Kanten des Teils parallel zum Bildrand liegen. */
        double angle(int quarter) {
            return axis + 90 * quarter;
        }

        int quarter(double angle) {
            return (int) ((Math.round((angle - axis) / 90) % 4 + 4) % 4);
        }

        double scale(double factor) {
            return cellScale * factor;
        }

        boolean allowsScale(double scale) {
            return Math.abs(scaleError(scale)) < MAX_SCALE_ERROR;
        }

        /** Logarithmische Abweichung von der Größe, die eine Zelle füllt. */
        double scaleError(double scale) {
            return Math.log(scale / cellScale);
        }

        double skew(double angle) {
            double d = (angle - axis) % 90;
            d = (d + 135) % 90 - 45;
            return Math.abs(d);
        }

        BorderRule get(int quarter) {
            return rules[quarter];
        }

        BorderRule forAngle(double angle) {
            return rules[quarter(angle)];
        }
    }

    /**
     * Bestes Ergebnis am besten Platz in einer der drei anderen Drehungen. Bei einfarbigen Teilen
     * ist der Platz oft klar, die Drehung aber nicht.
     */
    private double otherRotations(Template.Source source, Progress progress, Rules rules,
            GapFit gaps, List<Candidate> candidates) {
        if (candidates.isEmpty()) {
            return Double.NEGATIVE_INFINITY;
        }
        Candidate best = candidates.get(0);
        for (Candidate c : candidates) {
            if (c.score > best.score) {
                best = c;
            }
        }
        int quarter = rules.quarter(best.angle);
        double skew = best.angle - rules.angle(quarter);
        List<Candidate> turned = new ArrayList<>();
        for (int k = 1; k < 4; k++) {
            turned.add(new Candidate(best.x, best.y, rules.angle((quarter + k) % 4) + skew,
                    best.scale, 0));
        }
        int finest = reference.detail.length - 1;
        double rival = Double.NEGATIVE_INFINITY;
        for (Candidate c : refine(source, progress, rules, gaps, turned, finest, 1.5, 0.03)) {
            rival = Math.max(rival, c.score);
        }
        return rival;
    }

    private List<Candidate> refine(Template.Source source, Progress progress, Rules rules,
            GapFit gaps, List<Candidate> candidates, int levelIndex, double angleStep,
            double scaleStep) {
        int radius = Math.round(reference.fineLevel(levelIndex).side
                * (levelIndex == 1 ? 0.14f : 0.06f)) + 1;
        Refiner refiner = refiner(source, progress, rules, levelIndex);
        List<Candidate> result = candidates.parallelStream()
                .map(c -> refiner.climb(c, angleStep, scaleStep, radius))
                .filter(Objects::nonNull)
                .map(c -> gaps == null ? c : c.with(gaps.near(c)))
                .collect(Collectors.toCollection(ArrayList::new));
        return distinct(result, gaps == null ? KEEP[levelIndex] : KEEP_GAPS, reference.pieceSide * 0.35, 40);
    }

    /** Bringt beide Trefferlisten auf denselben Maßstab und behält nur aussichtsreiche. */
    private List<Candidate> preselect(Template.Source source, Progress progress, Rules rules,
            GapFit gaps, List<Candidate> candidates) {
        Refiner refiner = refiner(source, progress, rules, 1);
        List<Candidate> result = candidates.parallelStream()
                .map(c -> refiner.check(c, 4))
                .filter(Objects::nonNull)
                .map(c -> gaps == null ? c : c.with(gaps.near(c)))
                .collect(Collectors.toCollection(ArrayList::new));
        return distinct(result, KEEP_CHECKED, reference.pieceSide * 0.35, 40);
    }

    private Refiner refiner(Template.Source source, Progress progress, Rules rules,
            int levelIndex) {
        Reference.FineLevel level = reference.fineLevel(levelIndex);
        Map<Long, Stencil> cache = new ConcurrentHashMap<>();
        return new Refiner(level, progress, rules, (angle, scale) -> cache.computeIfAbsent(
                Math.round(((angle % 360) + 360) % 360 * 20) * 100000L + Math.round(scale * 1000),
                key -> source.stencil(levelIndex, angle, scale, level.width)));
    }

    /** Bewertung für jede Lage der Schablone im Fenster; {@code null}, wenn sie nicht passt. */
    private static Mat scoreMap(Reference.CoarseLevel level, Template t, Rect window, Mat occupied) {
        int w = window.width - t.lab.cols() + 1;
        int h = window.height - t.lab.rows() + 1;
        if (w < 1 || h < 1 || t.pixels < 20) {
            return null;
        }
        Rect centers = new Rect(window.x + t.centerX, window.y + t.centerY, w, h);
        Mat variance = level.variance.submat(centers);
        Mat covariance = covariance(level, t, window, variance);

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

    /**
     * Eine einzige Korrelation mit der mittelwertfreien Schablone. Der Kontrast der Vorlage kommt
     * aus dem quadratischen Umfeld statt aus der Teileform; für die grobe Suche genügt das.
     */
    private static Mat covariance(Reference.CoarseLevel level, Template t, Rect window,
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

    private Mat occupiedMap(Reference.CoarseLevel level, Progress progress) {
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
    static List<Candidate> distinct(List<Candidate> pool, int keep, double radius,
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

    private List<Match> toMatches(Piece piece, Template.Source source, Rules rules,
            List<Candidate> candidates, double rotationRival, int limit,
            boolean withProgress) {
        List<Candidate> places = distinct(candidates, 8, reference.pieceSide * 0.5, 999);
        // Am selben Platz, aber anders gedreht: Bei einfarbigen Teilen oft fast gleich gut.
        double rival = rotationRival;
        if (!places.isEmpty()) {
            Candidate best = places.get(0);
            for (Candidate c : candidates) {
                if (rules.quarter(c.angle) != rules.quarter(best.angle)
                        && Math.hypot(c.x - best.x, c.y - best.y) < reference.pieceSide * 0.5) {
                    rival = Math.max(rival, c.score);
                }
            }
        }
        double[] confidence = Confidence.estimate(places, rival, withProgress);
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
            // Eingebaut wird nur in einer der vier Achsrichtungen, nie schief.
            double placed = rules.angle(rules.quarter(c.angle));
            double rotation = ((-placed) % 360 + 360) % 360;
            double lead = i > 0 ? 0 : places.size() > 1
                    ? c.score - Math.max(rival, places.get(1).score) : c.score - rival;
            result.add(new Match(c.x / reference.width, c.y / reference.height, rotation, scale,
                    c.score, confidence[i], column, row, lead, c.sides));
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
        /** Seiten, an denen das Teil zu schon gelegten Nachbarn passt. */
        final int sides;

        Candidate(double x, double y, double angle, double scale, double score) {
            this(x, y, angle, scale, score, 0);
        }

        /** Rechnet ein, wie gut Nasen und Löcher zur Lücke passen. */
        Candidate with(GapFit.Fit fit) {
            return new Candidate(x, y, angle, scale, score + fit.points(),
                    fit.sides);
        }

        private Candidate(double x, double y, double angle, double scale, double score,
                int sides) {
            this.sides = sides;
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
        /** 255 auf dem Teil. */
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

        /** Nimmt heraus, was am Helligkeitsverlauf bloß Licht von der Seite sein kann. */
        void flattenLight() {
            int width = lab.cols();
            byte[] inside = new byte[(int) mask.total()];
            mask.get(0, 0, inside);
            float[] values = new float[3 * inside.length];
            centered.get(0, 0, values);
            int[] x = new int[pixels];
            int[] y = new int[pixels];
            float[] light = new float[pixels];
            int n = 0;
            for (int i = 0; i < inside.length; i++) {
                if (inside[i] != 0) {
                    x[n] = i % width;
                    y[n] = i / width;
                    light[n++] = values[3 * i];
                }
            }
            Slope slope = new Slope(light, x, y, n);
            double tolerance = Slope.TOLERANCE * mean[0];
            double a = slope.a - Slope.toward(slope.a, 0, tolerance);
            double b = slope.b - Slope.toward(slope.b, 0, tolerance);
            for (int i = 0; i < n; i++) {
                values[3 * (y[i] * width + x[i])] -= (float) (a * slope.first[i]
                        + b * slope.second[i]);
            }
            centered.put(0, 0, values);
            variance += (slope.a - a) * (slope.a - a) - slope.a * slope.a
                    + (slope.b - b) * (slope.b - b) - slope.b * slope.b;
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
                Reference.CoarseLevel.weightColors(full);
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
                t.mask = mask8.clone();
                t.centered = Mat.zeros(t.lab.size(), t.lab.type());
                Mat centered = new Mat();
                Core.subtract(t.lab, new Scalar(t.mean), centered);
                centered.copyTo(t.centered, t.mask);
                PieceLocator.release(m, turned, turnedMask, mask8, centered);
                return t;
            }

            Stencil stencil(int level, double angle, double scale, int stride) {
                Template t = render(level, angle, scale);
                Stencil stencil = new Stencil(t, stride);
                t.release();
                return stencil;
            }
        }
    }
}
