package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Net;
import org.opencv.imgproc.Imgproc;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Kleines neuronales Netz, das den Umriss des mittleren Teils in einem Ausschnitt nachzeichnet.
 *
 * <p>Es hat an künstlichen Teilen gelernt, wie Puzzleteile aussehen: vier Seiten mit Nase oder
 * Loch, nur am Rand gerade. Deshalb verwechselt es Kanten im Motiv oder Maserung im Tisch seltener
 * mit dem Umriss als Verfahren, die nur Farben und Kanten vergleichen.
 */
final class OutlineNet {

    /** Seitenlänge des Eingangsbilds. */
    private static final int SIZE = 160;
    /** So viel vom Ausschnitt nimmt ein Teil (Wurzel seiner Fläche) ein. */
    private static final double SHARE = 0.45;
    /** Halbe Breite von Zipfeln, die nicht zum Teil gehören, als Anteil der Seitenlänge. */
    private static final double TIP = 0.04;
    /** Beim Absuchen genügen gröbere Bilder. */
    private static final double SEARCH_SHARE = 0.28;
    /** Von jedem Ausschnitt zählt beim Absuchen nur die Mitte; am Rand fehlt die Umgebung. */
    private static final int STRIDE = 128;
    /** Feiner als das Netz rechnet, damit der Umriss glatt wird. */
    private static final int FINE = 4;

    /** Darunter ist der Umriss nur geraten. */
    static final double MIN_CERTAINTY = 0.3;
    /** Ab dieser Sicherheit lohnt kein weiterer Versuch. */
    private static final double SURE = 0.6;
    /** Die Teile eines Puzzles sind ähnlich groß. */
    private static final double SIZE_WEIGHT = 0.25;
    /**
     * Größe und Verschiebung gegenüber der Schätzung. Oft ist nur die auffälligere Hälfte des
     * Teils bekannt; dann liegt die Mitte daneben und das Teil ist größer.
     */
    private static final double[][] GUESSES = {{1, 0, 0}, {1.4, 0, 0}, {0.75, 0, 0},
            {1.4, 0.4, 0}, {1.4, -0.4, 0}, {1.4, 0, 0.4}, {1.4, 0, -0.4}};

    private static Net net;

    private OutlineNet() {
    }

    static final class Outline {
        /** In Pixeln des Fotos. */
        final List<Point> points;
        final double area;
        /** 0 bis 1: wie eindeutig das Netz zwischen Teil und Umgebung unterscheidet. */
        final double certainty;

        private Outline(List<Point> points, double area, double certainty) {
            this.points = points;
            this.area = area;
            this.certainty = certainty;
        }

        Point center() {
            double x = 0;
            double y = 0;
            for (Point p : points) {
                x += p.x / points.size();
                y += p.y / points.size();
            }
            return new Point(x, y);
        }

        /** Umfasst fast denselben Bereich; einer der beiden darf unvollständig sein. */
        boolean fits(List<Point> other) {
            return Math.max(inside(other, points), inside(points, other)) > 0.75;
        }

        /** Wie weit sich ein anderer Umriss höchstens von diesem entfernt. */
        double distance(List<Point> other) {
            MatOfPoint2f curve = new MatOfPoint2f(points.toArray(new Point[0]));
            double most = 0;
            for (int i = 0; i < other.size(); i += 4) {
                most = Math.max(most,
                        Math.abs(Imgproc.pointPolygonTest(curve, other.get(i), true)));
            }
            curve.release();
            return most;
        }

        boolean touches(Outline other) {
            return inside(points, other.points) > 0.15;
        }

        boolean contains(List<Point> other) {
            return inside(other, points) > 0.6;
        }
    }

    /** Anteil der Fläche von {@code a}, der auch in {@code b} liegt. */
    private static double inside(List<Point> a, List<Point> b) {
        MatOfPoint2f first = new MatOfPoint2f(a.toArray(new Point[0]));
        MatOfPoint2f second = new MatOfPoint2f(b.toArray(new Point[0]));
        Rect box = Imgproc.boundingRect(first);
        int hits = 0;
        int all = 0;
        for (int i = 0; i < 900; i++) {
            Point p = new Point(box.x + box.width * (i % 30 + 0.5) / 30,
                    box.y + box.height * (i / 30 + 0.5) / 30);
            if (Imgproc.pointPolygonTest(first, p, false) > 0) {
                all++;
                hits += Imgproc.pointPolygonTest(second, p, false) > 0 ? 1 : 0;
            }
        }
        first.release();
        second.release();
        return all == 0 ? 0 : (double) hits / all;
    }

    /**
     * @param center ungefähre Mitte des Teils in Pixeln des Fotos
     * @param side   ungefähre Seitenlänge, also die Wurzel der Fläche
     * @return der Umriss oder {@code null}, wenn dort kein ganzes Teil liegt
     */
    static Outline find(Mat photo, Point center, double side) {
        return find(photo, center, side, 0);
    }

    /** Wie {@link #find(Mat, Point, double)}, aber mit Vorliebe für die übliche Größe. */
    static Outline findTypical(Mat photo, Point center, double side) {
        return find(photo, center, side, SIZE_WEIGHT);
    }

    private static Outline find(Mat photo, Point center, double side, double sizeWeight) {
        Outline best = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (double[] guess : GUESSES) {
            Outline next = follow(photo, new Point(center.x + guess[1] * side,
                    center.y + guess[2] * side), guess[0] * side);
            if (next == null) {
                continue;
            }
            double score = next.certainty
                    - sizeWeight * Math.abs(Math.log(next.area / (side * side)));
            if (score > bestScore) {
                best = next;
                bestScore = score;
            }
            if (bestScore >= SURE) {
                break;
            }
        }
        return best;
    }

    private static Outline follow(Mat photo, Point center, double side) {
        Outline first = look(photo, center, side);
        if (first == null) {
            return null;
        }
        // Mit der richtigen Mitte und Größe wird der Umriss beim zweiten Mal genauer.
        double size = Math.max(0.6 * side, Math.min(1.6 * side, Math.sqrt(first.area)));
        Outline second = look(photo, first.center(), size);
        return second == null || second.certainty < first.certainty ? first : second;
    }

    /**
     * Mitten aller Stellen, an denen ein einzelnes Teil liegen könnte.
     *
     * @param side Seitenlänge der Teile in Pixeln des Fotos
     */
    static List<Point> search(Mat photo, double side) {
        List<Point> result = new ArrayList<>();
        double zoom = Math.min(1, SIZE * SEARCH_SHARE / side);
        try (Scope scope = new Scope()) {
            Mat small = scope.add(Images.scale(photo, zoom));
            int rows = Math.max(1, (small.rows() - 1) / STRIDE + 1);
            int columns = Math.max(1, (small.cols() - 1) / STRIDE + 1);
            int border = (SIZE - STRIDE) / 2;
            Mat padded = scope.mat();
            Core.copyMakeBorder(small, padded, border, rows * STRIDE + border - small.rows() + 1,
                    border, columns * STRIDE + border - small.cols() + 1, Core.BORDER_REPLICATE);
            Mat pieces = scope.add(Mat.zeros(rows * STRIDE, columns * STRIDE, CvType.CV_8U));
            for (int i = 0; i < rows * columns; i++) {
                int x = i % columns * STRIDE;
                int y = i / columns * STRIDE;
                Mat values = scope.add(run(scope.add(padded.submat(
                        new Rect(x, y, SIZE, SIZE))), 1));
                Mat mask = scope.mat();
                Core.compare(values, new Scalar(0), mask, Core.CMP_GT);
                scope.add(mask.submat(new Rect(border, border, STRIDE, STRIDE)))
                        .copyTo(scope.add(pieces.submat(new Rect(x, y, STRIDE, STRIDE))));
            }
            Mat stats = scope.mat();
            Mat centers = scope.mat();
            int count = Imgproc.connectedComponentsWithStats(pieces, scope.mat(), stats, centers);
            double typical = side * side * zoom * zoom;
            int[] box = new int[5];
            double[] center = new double[2];
            for (int l = 1; l < count; l++) {
                stats.get(l, 0, box);
                centers.get(l, 0, center);
                if (box[4] > 0.4 * typical && box[4] < 1.8 * typical && box[0] > 1 && box[1] > 1
                        && box[0] + box[2] < small.cols() - 1
                        && box[1] + box[3] < small.rows() - 1) {
                    result.add(new Point(center[0] / zoom, center[1] / zoom));
                }
            }
        }
        return result;
    }

    private static Outline look(Mat photo, Point center, double side) {
        double zoom = SIZE * SHARE / side;
        try (Scope scope = new Scope()) {
            Mat values = scope.add(run(scope.add(crop(photo, center, zoom)), 0));
            Mat fine = scope.mat();
            Imgproc.resize(values, fine, new Size(SIZE * FINE, SIZE * FINE), 0, 0,
                    Imgproc.INTER_CUBIC);
            Mat mask = scope.mat();
            Core.compare(fine, new Scalar(0), mask, Core.CMP_GT);
            // Schmale Zipfel sind Schatten zum Nachbarn; Nasen sind viel breiter.
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN,
                    scope.add(PieceSegmenter.disc(TIP * SIZE * SHARE * FINE)));
            MatOfPoint contour = middle(mask);
            if (contour == null) {
                return null;
            }
            scope.add(contour);
            double pixels = Imgproc.contourArea(contour);
            Rect box = Imgproc.boundingRect(contour);
            int limit = SIZE * FINE - 2;
            if (box.x < 2 || box.y < 2 || box.x + box.width > limit
                    || box.y + box.height > limit) {
                return null;
            }
            double scale = 1 / (zoom * FINE);
            List<Point> points = new ArrayList<>();
            for (Point p : contour.toArray()) {
                points.add(new Point(
                        ((p.x + 0.5) / FINE - 0.5 - SIZE / 2.0) / zoom + center.x,
                        ((p.y + 0.5) / FINE - 0.5 - SIZE / 2.0) / zoom + center.y));
            }
            return new Outline(points, pixels * scale * scale,
                    certainty(values, mask, contour));
        }
    }

    private static Mat crop(Mat photo, Point center, double zoom) {
        try (Scope scope = new Scope()) {
            // Erst flächig verkleinern: Sonst bleibt vom Rauschen und Muster zu viel übrig.
            int steps = Math.max(1, (int) (1 / zoom));
            int reach = (int) (0.55 * SIZE / zoom) + 2;
            Rect box = PieceSegmenter.grow(new Rect((int) center.x, (int) center.y, 1, 1), reach,
                    photo.size());
            Mat part = scope.add(photo.submat(box));
            Mat small = scope.mat();
            Imgproc.resize(part, small, new Size(Math.max(1, box.width / steps),
                    Math.max(1, box.height / steps)), 0, 0, Imgproc.INTER_AREA);
            double x = (double) small.cols() / box.width;
            double y = (double) small.rows() / box.height;
            Mat move = scope.add(new Mat(2, 3, CvType.CV_64F));
            double half = SIZE / 2.0;
            // Pixelmitten liegen bei halben Koordinaten.
            move.put(0, 0,
                    zoom / x, 0, half - zoom * (center.x - box.x + 0.5 - 0.5 / x),
                    0, zoom / y, half - zoom * (center.y - box.y + 0.5 - 0.5 / y));
            Mat result = new Mat();
            Imgproc.warpAffine(small, result, move, new Size(SIZE, SIZE), Imgproc.INTER_LINEAR,
                    Core.BORDER_REPLICATE);
            return result;
        }
    }

    /**
     * Je Pixel positiv, wo ein Teil liegt.
     *
     * @param channel 0 für das mittlere Teil, 1 für alle
     */
    private static synchronized Mat run(Mat image, int channel) {
        if (net == null) {
            net = load();
        }
        try (Scope scope = new Scope()) {
            net.setInput(scope.add(Dnn.blobFromImage(image, 1 / 255.0)));
            Mat output = scope.add(net.forward());
            float[] values = new float[(int) output.total()];
            scope.add(output.reshape(1, 1)).get(0, 0, values);
            Mat result = new Mat(SIZE, SIZE, CvType.CV_32F);
            result.put(0, 0, Arrays.copyOfRange(values, channel * SIZE * SIZE,
                    (channel + 1) * SIZE * SIZE));
            return result;
        }
    }

    private static Net load() {
        try (InputStream in = OutlineNet.class.getResourceAsStream("umriss.onnx")) {
            if (in == null) {
                throw new IllegalStateException("umriss.onnx fehlt");
            }
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] buffer = new byte[1 << 16];
            for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                bytes.write(buffer, 0, n);
            }
            MatOfByte model = new MatOfByte(bytes.toByteArray());
            Net result = Dnn.readNetFromONNX(model);
            model.release();
            result.setPreferableBackend(Dnn.DNN_BACKEND_OPENCV);
            result.setPreferableTarget(Dnn.DNN_TARGET_CPU);
            return result;
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    /** Die Fläche nahe der Mitte. */
    private static MatOfPoint middle(Mat mask) {
        List<MatOfPoint> contours = new ArrayList<>();
        Mat hierarchy = new Mat();
        Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL,
                Imgproc.CHAIN_APPROX_NONE);
        hierarchy.release();
        MatOfPoint best = null;
        double bestScore = 0.01 * mask.total();
        for (MatOfPoint contour : contours) {
            Rect box = Imgproc.boundingRect(contour);
            double away = Math.hypot(box.x + box.width / 2.0 - mask.cols() / 2.0,
                    box.y + box.height / 2.0 - mask.rows() / 2.0) / mask.cols();
            double score = Imgproc.contourArea(contour) * Math.exp(-away * away / 0.08);
            if (score > bestScore) {
                bestScore = score;
                best = contour;
            }
        }
        for (MatOfPoint contour : contours) {
            if (contour != best) {
                contour.release();
            }
        }
        return best;
    }

    /** Bei einem sicheren Umriss zweifelt das Netz nur an einem schmalen Rand. */
    private static double certainty(Mat values, Mat mask, MatOfPoint contour) {
        try (Scope scope = new Scope()) {
            // Zweifel bei den Nachbarn ringsum sagen nichts über dieses Teil.
            Mat near = scope.add(Mat.zeros(mask.size(), CvType.CV_8U));
            Imgproc.drawContours(near, Collections.singletonList(contour), 0, new Scalar(255), -1);
            Imgproc.dilate(near, near, scope.add(PieceSegmenter.disc(3 * FINE)));
            Imgproc.resize(near, near, values.size(), 0, 0, Imgproc.INTER_AREA);
            float[] v = new float[SIZE * SIZE];
            values.get(0, 0, v);
            byte[] here = new byte[v.length];
            near.get(0, 0, here);
            double doubt = 0;
            for (int i = 0; i < v.length; i++) {
                if (here[i] != 0) {
                    double p = 1 / (1 + Math.exp(-v[i]));
                    doubt += Math.min(p, 1 - p);
                }
            }
            MatOfPoint2f curve = scope.add(new MatOfPoint2f(contour.toArray()));
            double length = Imgproc.arcLength(curve, true) / FINE;
            return Math.max(0, 1 - doubt / length);
        }
    }

    /** Schneidet das Teil entlang dieses Umrisses aus. */
    static Piece cut(Mat photo, Outline outline, int maxSize) {
        try (Scope scope = new Scope()) {
            MatOfPoint points = scope.add(new MatOfPoint(outline.points.toArray(new Point[0])));
            Rect box = PieceSegmenter.grow(Imgproc.boundingRect(points),
                    (int) (0.05 * Math.sqrt(outline.area)) + 2, photo.size());
            Mat image = Images.limitSize(scope.add(photo.submat(box)), maxSize);
            double zoom = (double) image.cols() / box.width;
            List<Point> moved = new ArrayList<>();
            for (Point p : outline.points) {
                moved.add(new Point(
                        Math.max(0, Math.min(image.cols() - 1, (p.x + 0.5 - box.x) * zoom - 0.5)),
                        Math.max(0, Math.min(image.rows() - 1, (p.y + 0.5 - box.y) * zoom - 0.5))));
            }
            Mat mask = Mat.zeros(image.size(), CvType.CV_8U);
            MatOfPoint polygon = scope.add(new MatOfPoint(moved.toArray(new Point[0])));
            Imgproc.fillPoly(mask, Collections.singletonList(polygon), new Scalar(255));
            // Dicht an dicht liegende Punkte, wie sie der Formvergleich erwartet.
            MatOfPoint contour = PieceSegmenter.bestContour(mask);
            if (contour == null) {
                image.release();
                mask.release();
                return null;
            }
            scope.add(contour);
            Piece piece = new Piece(image, mask, contour.toList(), Imgproc.contourArea(contour));
            piece.place = box;
            return piece;
        }
    }
}
