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
import java.util.Collections;
import java.util.List;

/**
 * Trennt ein einzelnes Puzzleteil vom Untergrund.
 *
 * <p>Der Bildrand gilt als Untergrund. Daraus entsteht ein kleines Farbmodell; was davon deutlich
 * abweicht, ist Kandidat für das Teil. GrabCut zieht anschließend die Kante nach. Kommt dabei
 * nichts heraus, das klar nach einem Teil aussieht, räumt {@link PieceIsolator} Nachbarteile weg.
 */
public final class PieceSegmenter {

    private static final int WORK_SIZE = 480;
    static final int OUTPUT_SIZE = 1400;
    private static final int BACKGROUND_COLORS = 4;
    private static final double MIN_SHADOW_CONTRAST = 25;
    /** Weiter von der Farbe des Untergrunds entfernt ist es ein Muster des Teils. */
    private static final double MAX_SHADOW_ERROR = 22;

    /** Ab dieser Seitenlänge zeigt das Foto die Kante deutlich feiner als das Netz. */
    private static final double SHARPER = 300;

    /** Weiter darf die Kante beim Schärfen nicht wandern, als Anteil der Seitenlänge. */
    private static final double MAX_SHARPENING = 0.07;

    /** Ab dieser Güte lohnt die Suche zwischen Nachbarteilen nicht. */
    private static final double CLEARLY_A_PIECE = 0.55;

    private PieceSegmenter() {
    }

    /**
     * @param photo BGR-Foto auf möglichst ruhigem Untergrund; liegen mehrere Teile darauf, zählt
     *              das mittlere
     * @return das Teil oder {@code null}, wenn keines erkennbar ist
     */
    public static Piece segment(Mat photo) {
        Piece rough = byColor(photo);
        if (rough == null) {
            return null;
        }
        double zoom = (double) rough.place.width / rough.bgr.cols();
        OutlineNet.Outline outline = OutlineNet.find(photo,
                new Point(rough.place.x + rough.place.width / 2.0,
                        rough.place.y + rough.place.height / 2.0), zoom * Math.sqrt(rough.area));
        if (outline == null || outline.certainty < OutlineNet.MIN_CERTAINTY) {
            return rough;
        }
        List<Point> known = new ArrayList<>();
        for (Point p : rough.outline) {
            known.add(new Point(rough.place.x + p.x * zoom, rough.place.y + p.y * zoom));
        }
        Piece exact = outline.fits(known) ? cut(photo, outline) : null;
        return exact == null ? rough : better(exact, outline, rough);
    }

    /** Behält das genau nachgezeichnete Teil, außer das andere sieht deutlich mehr danach aus. */
    private static Piece better(Piece exact, OutlineNet.Outline outline, Piece other) {
        double zoom = (double) other.place.width / other.bgr.cols();
        double size = other.area * zoom * zoom / outline.area;
        // Eine Lücke zum Nachbarn, die das Netz überbrückt, sieht wie eine gerade Seite aus. Als
        // Randteil würde das Teil dann am falschen Ort gesucht.
        boolean bridged = exact.shape.flatNormals.length > other.shape.flatNormals.length;
        boolean keep = size < 0.75 || size > 1.25
                || quality(other.mask) < (bridged ? 0.88 : 1.08) * quality(exact.mask);
        (keep ? other : exact).release();
        return keep ? exact : other;
    }

    /**
     * Schneidet entlang des nachgezeichneten Umrisses aus. Das Netz rechnet mit wenigen Pixeln;
     * die Farben links und rechts der Kante legen sie im Foto genauer fest.
     */
    static Piece cut(Mat photo, OutlineNet.Outline outline) {
        Piece plain = OutlineNet.cut(photo, outline, OUTPUT_SIZE);
        if (plain == null || outline.area < SHARPER * SHARPER) {
            return plain;
        }
        Piece sharp;
        try (Scope scope = new Scope()) {
            Rect box = grow(plain.place, (int) (0.25 * Math.sqrt(outline.area)), photo.size());
            Mat mask = scope.add(Mat.zeros(box.size(), CvType.CV_8U));
            MatOfPoint polygon = scope.add(new MatOfPoint(outline.points.toArray(new Point[0])));
            Imgproc.fillPoly(mask, Collections.singletonList(polygon), new Scalar(255),
                    Imgproc.LINE_8, 0, new Point(-box.x, -box.y));
            sharp = cutOut(scope.add(photo.submat(box)), mask);
            if (sharp != null) {
                sharp.place.x += box.x;
                sharp.place.y += box.y;
            }
        }
        if (sharp == null) {
            return plain;
        }
        double zoom = (double) sharp.place.width / sharp.bgr.cols();
        double growth = sharp.area * zoom * zoom / outline.area;
        // Weicht es stark ab, ist die Farbe dem Motiv oder einem Nachbarn gefolgt.
        List<Point> moved = new ArrayList<>();
        for (Point p : sharp.outline) {
            moved.add(new Point(sharp.place.x + p.x * zoom, sharp.place.y + p.y * zoom));
        }
        boolean better = growth > 0.85 && growth < 1
                && outline.distance(moved) < MAX_SHARPENING * Math.sqrt(outline.area)
                && straightness(sharp) > straightness(plain);
        (better ? plain : sharp).release();
        return better ? sharp : plain;
    }

    private static double straightness(Piece piece) {
        return PieceShape.straightness(piece.outline, piece.area);
    }

    private static Piece byColor(Mat photo) {
        Piece alone = cutOut(photo, null);
        double first = alone == null ? 0 : quality(alone.mask);
        if (first >= CLEARLY_A_PIECE) {
            return alone;
        }
        PieceIsolator.Isolated cleared = PieceIsolator.isolate(photo);
        if (cleared == null) {
            return alone;
        }
        Piece among = segment(cleared);
        if (among != null) {
            among.place.x += cleared.x;
            among.place.y += cleared.y;
        }
        double part = alone == null || among == null ? 1
                : areaIn(alone, photo) / areaIn(among, cleared.photo);
        cleared.release();
        double second = among == null ? 0 : quality(among.mask);
        // Ein deutlich kleineres Stück ist meist nur ein auffälliger Teil des Musters.
        if (second * (part < 0.8 ? 2 : 1) > 1.15 * first) {
            if (alone != null) {
                alone.release();
            }
            return among;
        }
        if (among != null) {
            among.release();
        }
        return alone;
    }

    /** Schneidet ein schon gefundenes und von Nachbarn befreites Teil genau aus. */
    static Piece segment(PieceIsolator.Isolated cleared) {
        return cutOut(cleared.photo, cleared.mask);
    }

    /** Fläche in Pixeln des Fotos, aus dem das Teil ausgeschnitten wurde. */
    private static double areaIn(Piece piece, Mat photo) {
        double shrink = shrink(Math.max(photo.cols(), photo.rows()));
        return piece.area / (shrink * shrink);
    }

    /** So stark wird ein Foto dieser Länge vor dem Ausschneiden verkleinert. */
    static double shrink(double length) {
        return Math.min(1, OUTPUT_SIZE / length);
    }

    /** Wie sehr die Maske einem ganzen Teil gleicht. */
    static double quality(Mat mask) {
        MatOfPoint contour = bestContour(mask);
        if (contour == null) {
            return 0;
        }
        double area = Imgproc.contourArea(contour);
        // Der Bildrand ist auch gerade, gehört aber nicht zum Teil.
        List<Point> outline = contour.toList();
        contour.release();
        int cut = 0;
        for (Point p : outline) {
            if (p.x < 2 || p.y < 2 || p.x > mask.cols() - 3 || p.y > mask.rows() - 3) {
                cut++;
            }
        }
        double whole = Math.max(0, 1 - 4.0 * cut / outline.size());
        return whole * PieceShape.straightness(outline, area);
    }

    private static Piece cutOut(Mat photo, Mat known) {
        try (Scope scope = new Scope()) {
            Mat image = scope.add(Images.limitSize(photo, OUTPUT_SIZE));
            Mat small = scope.add(Images.limitSize(image, WORK_SIZE));

            Mat mask;
            if (known == null) {
                mask = coarseMask(small);
                if (mask == null) {
                    return null;
                }
            } else {
                mask = new Mat();
                Imgproc.resize(known, mask, small.size(), 0, 0, Imgproc.INTER_AREA);
                Imgproc.threshold(mask, mask, 127, 255, Imgproc.THRESH_BINARY);
            }
            scope.add(mask);
            Mat refined = scope.add(grabCut(small, mask));
            // GrabCut kippt bei schwachem Kontrast gelegentlich; dann zählt die grobe Maske.
            double coarseArea = Core.countNonZero(mask);
            double refinedArea = Core.countNonZero(refined);
            if (refinedArea > 0.6 * coarseArea && refinedArea < 1.6 * coarseArea) {
                mask = refined;
            }
            // Dunkles Holz im Schatten und ein braunes Muster am Rand sehen gleich aus. Deshalb wird
            // verschieden streng geschnitten und die Form entscheidet.
            mask = mostPieceLike(scope.add(withoutShadow(small, mask, 0.33, false)),
                    scope.add(withoutShadow(small, mask, 0.45, true)), mask);

            Mat full = scope.mat();
            Imgproc.resize(mask, full, image.size(), 0, 0, Imgproc.INTER_LINEAR);
            Imgproc.threshold(full, full, 127, 255, Imgproc.THRESH_BINARY);
            MatOfPoint contour = bestContour(full);
            if (contour == null) {
                return null;
            }

            double area = Imgproc.contourArea(contour);
            Rect box = grow(Imgproc.boundingRect(contour), 4, image.size());
            Mat clean = scope.add(Mat.zeros(image.size(), CvType.CV_8U));
            Imgproc.drawContours(clean, Collections.singletonList(contour), 0, new Scalar(255), -1);

            List<Point> outline = new ArrayList<>();
            for (Point p : contour.toArray()) {
                outline.add(new Point(p.x - box.x, p.y - box.y));
            }
            Piece piece = new Piece(image.submat(box).clone(), clean.submat(box).clone(), outline,
                    area);
            double zoom = (double) photo.cols() / image.cols();
            piece.place = new Rect((int) (box.x * zoom), (int) (box.y * zoom),
                    (int) (box.width * zoom), (int) (box.height * zoom));
            return piece;
        }
    }

    private static Mat coarseMask(Mat bgr) {
        try (Scope scope = new Scope()) {
            Mat lab = scope.mat();
            Imgproc.GaussianBlur(bgr, lab, new Size(5, 5), 0);
            Imgproc.cvtColor(lab, lab, Imgproc.COLOR_BGR2Lab);
            lab.convertTo(lab, CvType.CV_32FC3);

            Mat distance = scope.add(backgroundDistance(lab));
            Mat distance8 = scope.mat();
            distance.convertTo(distance8, CvType.CV_8U, 2.0);
            Mat mask = scope.mat();
            double otsu = Imgproc.threshold(distance8, mask, 0, 255,
                    Imgproc.THRESH_BINARY | Imgproc.THRESH_OTSU);
            // Helle und dunkle Bereiche desselben Teils liegen unterschiedlich weit vom Untergrund
            // entfernt. Otsu trennt dann gern mitten im Teil, deshalb wird tiefer angesetzt.
            double threshold = Math.max(10, Math.min(otsu * 0.4, 60));
            Imgproc.threshold(distance8, mask, threshold, 255, Imgproc.THRESH_BINARY);

            int k = Math.max(3, Math.min(bgr.cols(), bgr.rows()) / 100 | 1);
            Mat kernel = scope.add(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(k, k)));
            Mat kernelClose = scope.add(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,
                    new Size(2 * k + 1, 2 * k + 1)));
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kernel);
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, kernelClose);

            MatOfPoint contour = bestContour(mask);
            if (contour == null) {
                return null;
            }
            Mat result = Mat.zeros(bgr.size(), CvType.CV_8U);
            Imgproc.drawContours(result, Collections.singletonList(contour), 0, new Scalar(255), -1);
            return result;
        }
    }

    /** Abstand jedes Pixels zur ähnlichsten der typischen Randfarben. */
    private static Mat backgroundDistance(Mat lab) {
        try (Scope scope = new Scope()) {
            int rows = lab.rows();
            int cols = lab.cols();
            int band = Math.max(4, Math.min(rows, cols) / 25);
            Mat border = scope.mat();
            border.push_back(scope.add(lab.rowRange(0, band).clone().reshape(3, band * cols)));
            border.push_back(scope.add(lab.rowRange(rows - band, rows).clone().reshape(3, band * cols)));
            border.push_back(scope.add(lab.colRange(0, band).clone().reshape(3, band * rows)));
            border.push_back(scope.add(lab.colRange(cols - band, cols).clone().reshape(3, band * rows)));
            Mat samples = scope.add(border.reshape(1, border.rows()));

            Mat labels = scope.mat();
            Mat centers = scope.mat();
            Core.setRNGSeed(7);
            Core.kmeans(samples, BACKGROUND_COLORS, labels,
                    new TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 20, 0.5),
                    2, Core.KMEANS_PP_CENTERS, centers);

            int[] label = new int[(int) labels.total()];
            labels.get(0, 0, label);
            float[] values = new float[(int) samples.total()];
            samples.get(0, 0, values);
            float[] center = new float[(int) centers.total()];
            centers.get(0, 0, center);
            int[] count = new int[BACKGROUND_COLORS];
            double[] spread = new double[BACKGROUND_COLORS];
            for (int i = 0; i < label.length; i++) {
                int c = label[i];
                count[c]++;
                for (int d = 0; d < 3; d++) {
                    double v = values[i * 3 + d] - center[c * 3 + d];
                    spread[c] += v * v;
                }
            }

            Mat best = new Mat(lab.size(), CvType.CV_32F, new Scalar(1e6));
            for (int c = 0; c < BACKGROUND_COLORS; c++) {
                if (count[c] < 0.04 * label.length) {
                    continue; // Randberührung durch Finger o. Ä. nicht als Untergrund lernen
                }
                double sigma = Math.sqrt(spread[c] / count[c]);
                // Helligkeit zählt weniger: Schatten gehören zum Untergrund.
                Mat d = scope.add(Images.colorDistance(lab,
                        new double[]{center[c * 3], center[c * 3 + 1], center[c * 3 + 2]}, 0.6));
                Core.subtract(d, new Scalar(sigma), d);
                Core.min(best, d, best);
            }
            Core.max(best, new Scalar(0), best);
            return best;
        }
    }

    private static Mat grabCut(Mat bgr, Mat mask) {
        try (Scope scope = new Scope()) {
            int r = Math.max(3, Math.min(bgr.cols(), bgr.rows()) / 60);
            Mat kernel = scope.add(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,
                    new Size(2 * r + 1, 2 * r + 1)));
            Mat inner = scope.mat();
            Mat outer = scope.mat();
            Imgproc.erode(mask, inner, kernel);
            Imgproc.dilate(mask, outer, kernel);

            Mat labels = scope.add(new Mat(bgr.size(), CvType.CV_8U, new Scalar(Imgproc.GC_BGD)));
            labels.setTo(new Scalar(Imgproc.GC_PR_BGD), outer);
            labels.setTo(new Scalar(Imgproc.GC_PR_FGD), mask);
            labels.setTo(new Scalar(Imgproc.GC_FGD), inner);
            if (Core.countNonZero(inner) < 50 || Core.countNonZero(outer) > 0.97 * outer.total()) {
                return mask.clone();
            }
            Core.setRNGSeed(7);
            Imgproc.grabCut(bgr, labels, new Rect(), scope.mat(), scope.mat(), 3,
                    Imgproc.GC_INIT_WITH_MASK);
            Mat fg = scope.mat();
            Mat probable = scope.mat();
            Core.compare(labels, new Scalar(Imgproc.GC_FGD), fg, Core.CMP_EQ);
            Core.compare(labels, new Scalar(Imgproc.GC_PR_FGD), probable, Core.CMP_EQ);
            Core.bitwise_or(fg, probable, fg);
            Mat smooth = scope.add(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(5, 5)));
            Imgproc.morphologyEx(fg, fg, Imgproc.MORPH_OPEN, smooth);
            Imgproc.morphologyEx(fg, fg, Imgproc.MORPH_CLOSE, smooth);
            MatOfPoint contour = bestContour(fg);
            Mat result = Mat.zeros(bgr.size(), CvType.CV_8U);
            if (contour != null) {
                Imgproc.drawContours(result, Collections.singletonList(contour), 0,
                        new Scalar(255), -1);
            }
            return result;
        }
    }

    /**
     * Schneidet mitgenommenen Schatten ab. Neben dunklen Teilen hält GrabCut ihn für einen Teil
     * des Teils. Schatten hat die Farbe des Untergrunds, nur dunkler; entfernt wird er nur, wo das
     * Teil daneben deutlich anders aussieht.
     *
     * @param darkest  so viel Licht bleibt im dunkelsten Schatten übrig
     * @param onlyEdge nur nahe am Umriss schneiden, nicht tief in Löcher hinein
     */
    private static Mat withoutShadow(Mat bgr, Mat mask, double darkest, boolean onlyEdge) {
        try (Scope scope = new Scope()) {
            double side = Math.sqrt(Core.countNonZero(mask));
            Mat image = scope.mat();
            bgr.convertTo(image, CvType.CV_32FC3);
            Mat outside = scope.mat();
            Imgproc.dilate(mask, outside, scope.add(disc(side * 0.12)));
            Core.bitwise_not(outside, outside);
            Mat core = scope.mat();
            Imgproc.erode(mask, core, scope.add(disc(side * 0.13)), new Point(-1, -1), 1,
                    Core.BORDER_CONSTANT, new Scalar(0));
            if (Core.countNonZero(outside) < 100 || Core.countNonZero(core) < 100) {
                return mask.clone();
            }
            Mat table = scope.add(spread(image, outside, side * 0.25));
            Mat piece = scope.add(spread(image, core, side * 0.15));

            int n = (int) mask.total();
            float[] pixels = new float[3 * n];
            float[] tables = new float[3 * n];
            float[] pieces = new float[3 * n];
            byte[] inside = new byte[n];
            image.get(0, 0, pixels);
            table.get(0, 0, tables);
            piece.get(0, 0, pieces);
            mask.get(0, 0, inside);
            for (int i = 0; i < n; i++) {
                if (inside[i] != 0
                        && shadowDistance(pieces, tables, 3 * i, darkest) > MIN_SHADOW_CONTRAST
                        && shadowDistance(pixels, tables, 3 * i, darkest) < Math.min(MAX_SHADOW_ERROR,
                                0.6 * distance(pixels, pieces, 3 * i))) {
                    inside[i] = 0;
                }
            }
            Mat kept = scope.add(new Mat(mask.size(), CvType.CV_8U));
            kept.put(0, 0, inside);
            if (onlyEdge) {
                Mat middle = scope.mat();
                Imgproc.erode(mask, middle, scope.add(disc(side * 0.1)));
                Core.bitwise_or(kept, middle, kept);
            }
            Mat smooth = scope.add(disc(2));
            Imgproc.morphologyEx(kept, kept, Imgproc.MORPH_OPEN, smooth);
            Imgproc.morphologyEx(kept, kept, Imgproc.MORPH_CLOSE, smooth);
            MatOfPoint contour = bestContour(kept);
            if (contour == null
                    || Imgproc.contourArea(contour) < 0.5 * Core.countNonZero(mask)) {
                return mask.clone();
            }
            Mat result = Mat.zeros(mask.size(), CvType.CV_8U);
            Imgproc.drawContours(result, Collections.singletonList(contour), 0, new Scalar(255),
                    -1);
            return result;
        }
    }

    /** Die erste Maske, deren Umriss fast so gerade Seiten hat wie der beste. */
    private static Mat mostPieceLike(Mat... masks) {
        double[] quality = new double[masks.length];
        double best = 0;
        for (int i = 0; i < masks.length; i++) {
            MatOfPoint contour = bestContour(masks[i]);
            if (contour != null) {
                quality[i] = PieceShape.straightness(contour.toList(),
                        Imgproc.contourArea(contour));
                contour.release();
            }
            best = Math.max(best, quality[i]);
        }
        for (int i = 0; i < masks.length; i++) {
            if (quality[i] >= 0.88 * best) {
                return masks[i];
            }
        }
        return masks[masks.length - 1];
    }

    static Mat disc(double radius) {
        int r = Math.max(1, (int) Math.round(radius));
        return Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(2 * r + 1, 2 * r + 1));
    }

    /** Führt die Farben aus der Maske weich über das ganze Bild fort. */
    static Mat spread(Mat image, Mat mask, double sigma) {
        try (Scope scope = new Scope()) {
            // Weiches Ergebnis, ein Viertel der Auflösung genügt.
            Size size = new Size(Math.max(1, image.cols() / 4), Math.max(1, image.rows() / 4));
            Mat weight = scope.mat();
            mask.convertTo(weight, CvType.CV_32F, 1 / 255.0);
            Mat weight3 = scope.mat();
            Core.merge(List.of(weight, weight, weight), weight3);
            Mat colors = scope.mat();
            Core.multiply(image, weight3, colors);
            Scalar sum = Core.sumElems(colors);
            double total = Math.max(1, Core.countNonZero(mask));
            double prior = 1e-4;
            Imgproc.resize(colors, colors, size, 0, 0, Imgproc.INTER_AREA);
            Imgproc.resize(weight3, weight3, size, 0, 0, Imgproc.INTER_AREA);
            Imgproc.GaussianBlur(colors, colors, new Size(0, 0), Math.max(1, sigma / 4));
            Imgproc.GaussianBlur(weight3, weight3, new Size(0, 0), Math.max(1, sigma / 4));
            Core.add(colors, new Scalar(prior * sum.val[0] / total, prior * sum.val[1] / total,
                    prior * sum.val[2] / total), colors);
            Core.add(weight3, new Scalar(prior, prior, prior), weight3);
            Core.divide(colors, weight3, colors);
            Mat result = new Mat();
            Imgproc.resize(colors, result, image.size(), 0, 0, Imgproc.INTER_LINEAR);
            return result;
        }
    }

    /** Abstand zur nächsten Farbe, die der Untergrund im Schatten haben kann. */
    private static double shadowDistance(float[] color, float[] table, int i,
            double darkest) {
        double dot = 0;
        double norm = 1;
        for (int c = 0; c < 3; c++) {
            dot += color[i + c] * table[i + c];
            norm += table[i + c] * table[i + c];
        }
        double shade = Math.max(darkest, Math.min(1.05, dot / norm));
        double sum = 0;
        for (int c = 0; c < 3; c++) {
            double d = color[i + c] - shade * table[i + c];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    private static double distance(float[] a, float[] b, int i) {
        double sum = 0;
        for (int c = 0; c < 3; c++) {
            double d = a[i + c] - b[i + c];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    /** Größte kompakte Fläche, mit Vorliebe für die Bildmitte. */
    static MatOfPoint bestContour(Mat mask) {
        try (Scope scope = new Scope()) {
            List<MatOfPoint> contours = new ArrayList<>();
            Imgproc.findContours(mask, contours, scope.mat(), Imgproc.RETR_EXTERNAL,
                    Imgproc.CHAIN_APPROX_NONE);
            double total = mask.total();
            double diagonal = Math.hypot(mask.cols(), mask.rows());
            MatOfPoint best = null;
            double bestScore = 0;
            for (MatOfPoint contour : contours) {
                scope.add(contour);
                double area = Imgproc.contourArea(contour);
                if (area < 0.004 * total || area > 0.9 * total) {
                    continue;
                }
                Rect box = Imgproc.boundingRect(contour);
                double aspect = (double) Math.min(box.width, box.height)
                        / Math.max(box.width, box.height);
                if (aspect < 0.35) {
                    continue;
                }
                double dx = box.x + box.width / 2.0 - mask.cols() / 2.0;
                double dy = box.y + box.height / 2.0 - mask.rows() / 2.0;
                double score = area * (1 - 1.4 * Math.hypot(dx, dy) / diagonal);
                boolean touchesBorder = box.x <= 1 || box.y <= 1
                        || box.x + box.width >= mask.cols() - 1
                        || box.y + box.height >= mask.rows() - 1;
                if (touchesBorder) {
                    score *= 0.3;
                }
                if (score > bestScore) {
                    bestScore = score;
                    best = contour;
                }
            }
            return best == null ? null : new MatOfPoint(best.toArray());
        }
    }

    static Rect grow(Rect r, int by, Size limit) {
        int x0 = Math.max(0, r.x - by);
        int y0 = Math.max(0, r.y - by);
        int x1 = Math.min((int) limit.width, r.x + r.width + by);
        int y1 = Math.min((int) limit.height, r.y + r.height + by);
        return new Rect(x0, y0, x1 - x0, y1 - y0);
    }
}
