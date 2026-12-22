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
 * abweicht, ist Kandidat für das Teil. GrabCut zieht anschließend die Kante nach.
 */
public final class PieceSegmenter {

    private static final int WORK_SIZE = 480;
    private static final int OUTPUT_SIZE = 1400;
    private static final int BACKGROUND_COLORS = 4;

    private PieceSegmenter() {
    }

    /**
     * @param photo BGR-Foto mit genau einem Teil auf möglichst ruhigem Untergrund
     * @return das Teil oder {@code null}, wenn keines erkennbar ist
     */
    public static Piece segment(Mat photo) {
        try (Scope scope = new Scope()) {
            Mat image = scope.add(Images.limitSize(photo, OUTPUT_SIZE));
            Mat small = scope.add(Images.limitSize(image, WORK_SIZE));

            Mat mask = coarseMask(small);
            if (mask == null) {
                return null;
            }
            scope.add(mask);
            Mat refined = scope.add(grabCut(small, mask));
            // GrabCut kippt bei schwachem Kontrast gelegentlich; dann zählt die grobe Maske.
            double coarseArea = Core.countNonZero(mask);
            double refinedArea = Core.countNonZero(refined);
            if (refinedArea > 0.6 * coarseArea && refinedArea < 1.6 * coarseArea) {
                mask = refined;
            }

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
            return new Piece(image.submat(box).clone(), clean.submat(box).clone(), outline, area);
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

    /** Größte kompakte Fläche, mit Vorliebe für die Bildmitte. */
    private static MatOfPoint bestContour(Mat mask) {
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

    private static Rect grow(Rect r, int by, Size limit) {
        int x0 = Math.max(0, r.x - by);
        int y0 = Math.max(0, r.y - by);
        int x1 = Math.min((int) limit.width, r.x + r.width + by);
        int y1 = Math.min((int) limit.height, r.y + r.height + by);
        return new Rect(x0, y0, x1 - x0, y1 - y0);
    }
}
