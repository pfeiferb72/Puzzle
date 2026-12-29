package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Alle ganzen Teile in einem Foto, damit man eines davon auswählen kann.
 *
 * <p>Wie {@link PieceIsolator} nimmt es jede häufige Farbe einmal als Untergrund an. Aus allen
 * Versuchen behält es je Stelle den Umriss, der am meisten nach einem Puzzleteil aussieht.
 */
public final class PhotoPieces {

    private static final int WORK_SIZE = 900;
    /** Abstand, um den sich berührende Teile zum Trennen schrumpfen, als Anteil des Bilds. */
    private static final double[] SHRINK = {0.004, 0.009, 0.015, 0.022};
    /** Nahe Fotos sind unschärfer, ihre Kanten treten erst verkleinert hervor. */
    private static final int[] EDGE_SIZES = {800, 1300, 2600};
    private static final double[] EDGES = {8, 14, 20};
    /** Kleinstes Teil in Pixeln der Arbeitsgröße. */
    private static final double MIN_PIXELS = 1000;
    /** Ab dieser Güte sieht ein Umriss nach Farbe sicher nach einem Teil aus. */
    private static final double SURE_QUALITY = 0.34;
    /** Ab diesem Anteil am Foto ist ein Teil auch verkleinert gut zu erkennen. */
    private static final double LARGE_SHARE = 0.008;
    private static final double EDGE_BONUS = 1.5;
    /** Farbabstand zum Tisch, den Maserung nicht erreicht. */
    private static final double DIFFERENT = 34;
    /** So viel eines Teils hat mindestens eine andere Farbe als der Tisch. */
    private static final double MIN_COLORED = 0.08;
    /** Anteil an der konvexen Hülle; Schatten und Bruchstücke sind schmal und krumm. */
    private static final double MIN_SOLIDITY = 0.55;
    /** So sicher muss ein Teil sein, das nur das Netz gesehen hat. */
    private static final double SURELY_MISSED = 0.5;
    /** So klein ist ein ganzes Teil gegenüber den anderen höchstens. */
    private static final double SMALLEST = 0.72;
    private static final double MIN_AREA = 0.002;
    private static final double MAX_AREA = 0.3;
    private static final double MIN_QUALITY = 0.24;
    /** So weit weichen Teile von der mittleren Größe ab: viele Nasen oder viele Löcher. */
    private static final double SIZE_RATIO = 1.6;

    /** Foto in Arbeitsgröße; die Masken beziehen sich darauf. */
    private final Mat small;
    private final double zoom;
    private final List<Found> found;

    private PhotoPieces(Mat small, double zoom, List<Found> found) {
        this.small = small;
        this.zoom = zoom;
        this.found = found;
    }

    private static final class Found {
        final List<Point> outline;
        final double area;
        final double quality;
        final Mat background;
        /** Der genaue Umriss oder {@code null}, wo das Netz keinen findet. */
        OutlineNet.Outline exact;

        Found(List<Point> outline, double area, double quality, Mat background) {
            this.outline = outline;
            this.area = area;
            this.quality = quality;
            this.background = background;
        }
    }

    /** Findet die Teile, die ganz im Foto liegen; von oben nach unten sortiert. */
    public static PhotoPieces find(Mat photo) {
        // Farben trennen auch Teile, die sich berühren. Kanten finden dafür jedes einzeln liegende
        // Teil ganz, auch wenn es stellenweise wie der Tisch aussieht.
        PhotoPieces colored = findByColor(photo);
        PhotoPieces best = colored;
        double most = best.size();
        for (int size : EDGE_SIZES) {
            if (best != colored && size > 1300 && best.share() > LARGE_SHARE) {
                break; // Große Teile werden mit mehr Pixeln nicht deutlicher.
            }
            PhotoPieces next = findByEdges(photo, size);
            double score = EDGE_BONUS * next.size();
            // Klein im Bild gehen einzelne Teile verloren, und Gruppen sehen wie Teile aus.
            boolean finer = next.size() >= 5 && score > 0.7 * most
                    && next.share() < 0.95 * best.share();
            if ((score > most || finer) && !next.isInside(colored)) {
                if (best != colored) {
                    best.release();
                }
                best = next;
                most = score;
            } else {
                next.release();
            }
        }
        if (best != colored) {
            colored.release();
        }
        best.trace(photo);
        best.addMissed(photo);
        return best;
    }

    /**
     * Zeichnet alle Umrisse genau nach. Farben und Kanten sagen gut, wo ungefähr ein Teil liegt,
     * aber ihr Umriss folgt manchmal dem Motiv oder der Maserung.
     */
    private void trace(Mat photo) {
        for (Found f : found) {
            Rect box = box(f);
            Point center = new Point((box.x + box.width / 2.0) * zoom,
                    (box.y + box.height / 2.0) * zoom);
            OutlineNet.Outline outline = OutlineNet.find(photo, center, Math.sqrt(f.area) * zoom);
            f.exact = fits(outline, f) ? outline : null;
        }
        // Von einem Teil waren manchmal zwei Bruchstücke bekannt.
        for (int i = found.size() - 1; i >= 0; i--) {
            Found f = found.get(i);
            List<Point> outline = outline(i);
            double certainty = f.exact == null ? 0 : f.exact.certainty;
            if (found.stream().anyMatch(g -> g != f && g.exact != null
                    && g.exact.certainty >= certainty && g.exact.contains(outline))) {
                remove(i);
            }
        }
    }

    /**
     * Sucht das ganze Foto nach weiteren Teilen ab. Wie groß sie sind, ist von den gefundenen
     * bekannt; zusammengesetzte Gruppen sind größer und zählen nicht.
     */
    private void addMissed(Mat photo) {
        double[] areas = found.stream().filter(f -> f.exact != null)
                .mapToDouble(f -> f.exact.area).sorted().toArray();
        if (areas.length == 0) {
            return;
        }
        double typical = areas[areas.length / 2];
        if (areas.length > 2) {
            completeHalves(photo, typical);
        }
        int before = found.size();
        for (Point center : OutlineNet.search(photo, Math.sqrt(typical))) {
            if (at(center.x, center.y, 0) >= 0) {
                continue;
            }
            OutlineNet.Outline outline = OutlineNet.findTypical(photo, center,
                    Math.sqrt(typical));
            if (outline == null || outline.certainty < SURELY_MISSED
                    || outline.area * SIZE_RATIO < typical || outline.area > SIZE_RATIO * typical
                    || found.stream().anyMatch(f -> f.exact != null
                            && (f.exact.touches(outline) || outline.touches(f.exact)))) {
                continue;
            }
            List<Point> points = new ArrayList<>();
            for (Point p : outline.points) {
                points.add(new Point(p.x / zoom, p.y / zoom));
            }
            Found f = new Found(points, outline.area / (zoom * zoom), outline.certainty,
                    new Mat());
            f.exact = outline;
            found.add(f);
        }
        if (found.size() > before) {
            found.sort((a, b) -> Double.compare(center(a).y, center(b).y));
        }
    }

    /**
     * Manchmal ist nur die auffälligere Hälfte eines Teils umrandet. Wo das Netz auch mit der
     * üblichen Größe kein Teil sieht, war es die Maserung.
     */
    private void completeHalves(Mat photo, double typical) {
        for (int i = found.size() - 1; i >= 0; i--) {
            Found f = found.get(i);
            if (f.exact != null && f.exact.area > SMALLEST * typical) {
                continue;
            }
            Point center = center(f);
            OutlineNet.Outline whole = OutlineNet.findTypical(photo,
                    new Point(center.x * zoom, center.y * zoom), Math.sqrt(typical));
            if (fits(whole, f) && whole.area > SMALLEST * typical) {
                f.exact = whole;
            } else if (f.exact == null) {
                remove(i);
            }
        }
    }

    private void remove(int i) {
        Mat background = found.remove(i).background;
        if (found.stream().noneMatch(f -> f.background == background)) {
            background.release();
        }
    }

    /** Der genaue Umriss gehört zu demselben Teil wie der ungefähre. */
    private boolean fits(OutlineNet.Outline outline, Found f) {
        if (outline == null || outline.certainty < OutlineNet.MIN_CERTAINTY) {
            return false;
        }
        List<Point> rough = new ArrayList<>();
        for (Point p : f.outline) {
            rough.add(new Point(p.x * zoom, p.y * zoom));
        }
        return outline.fits(rough);
    }

    /** Aus der Nähe hat ein Teil auch innen Kanten; dann sind dies nur Stücke davon. */
    private boolean isInside(PhotoPieces whole) {
        if (whole.size() == 0 || share() > 0.4 * whole.share()
                // Viele kleine Teile auf einer großen Fläche: Dann ist sie der Tisch.
                || size() >= 5 && size() * share() < 0.08 * whole.size() * whole.share()
                || whole.found.stream().anyMatch(f -> f.quality < SURE_QUALITY)) {
            return false;
        }
        int inside = 0;
        for (Found f : found) {
            Point center = center(f);
            int at = whole.at(center.x * zoom, center.y * zoom);
            inside += at >= 0 ? 1 : 0;
        }
        return inside > 0.7 * size();
    }

    /** Mittlere Größe der Teile als Anteil des Fotos. */
    private double share() {
        return found.stream().mapToDouble(f -> f.area).average().orElse(0) / small.total();
    }

    private static PhotoPieces findByColor(Mat photo) {
        Mat small = Images.limitSize(photo, WORK_SIZE);
        try (Scope scope = new Scope()) {
            Mat smooth = scope.mat();
            Imgproc.medianBlur(small, smooth, 5);
            Mat image = scope.add(PieceIsolator.toFloat(smooth));
            float[] pixels = new float[(int) (3 * image.total())];
            image.get(0, 0, pixels);
            double[] tolerances = PieceIsolator.TOLERANCES;
            List<float[]> colors = PieceIsolator.commonColors(image);
            List<Found> all = IntStream.range(0, colors.size() * tolerances.length).parallel()
                    .mapToObj(i -> candidates(PieceIsolator.background(pixels,
                            colors.get(i / tolerances.length), tolerances[i % tolerances.length],
                            small.size()), SHRINK, MIN_AREA, MAX_AREA))
                    .flatMap(List::stream)
                    .collect(Collectors.toCollection(ArrayList::new));
            return choose(photo, small, all, MIN_AREA, MAX_AREA, false);
        }
    }

    /**
     * Teile, die einzeln auf dem Tisch liegen. Dessen Farbe wechselt über das Foto, aber er ist
     * glatt, während jedes Teil ringsum eine deutliche Kante hat.
     */
    private static PhotoPieces findByEdges(Mat photo, int workSize) {
        Mat small = Images.limitSize(photo, workSize);
        double minArea = MIN_PIXELS / small.total();
        try (Scope scope = new Scope()) {
            Mat edges = scope.mat();
            Imgproc.medianBlur(small, edges, 3);
            Mat different = scope.add(unlikeTable(edges));
            Imgproc.morphologyEx(edges, edges, Imgproc.MORPH_GRADIENT,
                    scope.add(PieceSegmenter.disc(1)));
            List<Mat> channels = new ArrayList<>();
            Core.split(edges, channels);
            channels.forEach(scope::add);
            Mat strongest = scope.mat();
            Core.max(channels.get(0), channels.get(1), strongest);
            Core.max(strongest, channels.get(2), strongest);
            // Wo sich ein Teil kaum abhebt, hat sein Umriss Lücken; dann hilft die Farbe innen.
            strongest.setTo(new Scalar(255), different);
            // Je feiner die Kanten, desto dichter die Umrisse. Zu fein, und Maserung verbindet sie.
            List<Found> best = new ArrayList<>();
            int most = 0;
            for (double threshold : EDGES) {
                List<Found> next = islands(smooth(strongest, threshold), different, minArea);
                int count = ofOneSize(next, small.size(), minArea, MAX_AREA, true).size();
                List<Found> worse = count > most ? best : next;
                if (worse == best) {
                    best = next;
                    most = count;
                }
                if (!worse.isEmpty()) {
                    worse.get(0).background.release();
                }
            }
            return choose(photo, small, best, minArea, MAX_AREA, true);
        }
    }

    /**
     * 255, wo die Farbe nicht zum Tisch daneben passt. Heller oder dunkler darf er sein, denn
     * Lampen und Schatten verändern vor allem die Helligkeit.
     */
    private static Mat unlikeTable(Mat image) {
        byte[] pixels = new byte[(int) (3 * image.total())];
        byte[] around = new byte[pixels.length];
        try (Scope scope = new Scope()) {
            Mat table = scope.mat();
            double scale = 200.0 / Math.max(image.cols(), image.rows());
            Imgproc.resize(image, table, new Size(), scale, scale, Imgproc.INTER_AREA);
            Imgproc.medianBlur(table, table, 51);
            Imgproc.resize(table, table, image.size(), 0, 0, Imgproc.INTER_LINEAR);
            image.get(0, 0, pixels);
            table.get(0, 0, around);
        }
        byte[] result = new byte[pixels.length / 3];
        for (int i = 0; i < result.length; i++) {
            double dot = 0;
            double norm = 1;
            for (int c = 0; c < 3; c++) {
                double t = around[3 * i + c] & 0xff;
                dot += (pixels[3 * i + c] & 0xff) * t;
                norm += t * t;
            }
            double shade = Math.max(0.3, Math.min(1.5, dot / norm));
            double sum = 0;
            for (int c = 0; c < 3; c++) {
                double d = (pixels[3 * i + c] & 0xff) - shade * (around[3 * i + c] & 0xff);
                sum += d * d;
            }
            result[i] = (byte) (sum > DIFFERENT * DIFFERENT ? 255 : 0);
        }
        Mat mat = new Mat(image.size(), CvType.CV_8U);
        mat.put(0, 0, result);
        return mat;
    }

    /** 255 auf großen Flächen ohne Kanten, also auf dem Tisch. */
    private static Mat smooth(Mat edges, double threshold) {
        try (Scope scope = new Scope()) {
            Mat flat = scope.mat();
            Imgproc.threshold(edges, flat, threshold, 255, Imgproc.THRESH_BINARY);
            Imgproc.morphologyEx(flat, flat, Imgproc.MORPH_CLOSE,
                    scope.add(PieceSegmenter.disc(2)));
            Core.bitwise_not(flat, flat);
            Mat labels = scope.mat();
            Mat stats = scope.mat();
            int count = Imgproc.connectedComponentsWithStats(flat, labels, stats, scope.mat(), 4);
            boolean[] table = new boolean[count];
            int[] values = new int[5];
            for (int l = 1; l < count; l++) {
                stats.get(l, 0, values);
                boolean border = values[0] == 0 || values[1] == 0
                        || values[0] + values[2] == edges.cols()
                        || values[1] + values[3] == edges.rows();
                // Im Inneren eines Teils ist es auch glatt, aber ringsum abgeschlossen.
                table[l] = values[4] > (border ? 0.004 : 0.1) * edges.total();
            }
            int[] label = new int[(int) edges.total()];
            labels.get(0, 0, label);
            byte[] result = new byte[label.length];
            for (int i = 0; i < label.length; i++) {
                result[i] = (byte) (table[label[i]] ? 255 : 0);
            }
            Mat background = new Mat(edges.size(), CvType.CV_8U);
            background.put(0, 0, result);
            // Die Kante reicht ein Pixel über das Teil hinaus.
            Imgproc.dilate(background, background, scope.add(PieceSegmenter.disc(1)));
            return background;
        }
    }

    /** Einzeln liegende Flächen; zusammengesetzte Gruppen fallen später durch ihre Größe weg. */
    private static List<Found> islands(Mat background, Mat different, double minArea) {
        List<Found> result = new ArrayList<>();
        try (Scope scope = new Scope()) {
            Mat things = scope.mat();
            Core.bitwise_not(background, things);
            // Schmale Schatten und Fugen im Tisch verbinden sonst Teile miteinander.
            Imgproc.morphologyEx(things, things, Imgproc.MORPH_OPEN,
                    scope.add(PieceSegmenter.disc(2)));
            Core.bitwise_not(things, background);
            Mat labels = scope.mat();
            Mat stats = scope.mat();
            int count = Imgproc.connectedComponentsWithStats(things, labels, stats, scope.mat(),
                    4);
            int w = things.cols();
            int h = things.rows();
            int[] label = new int[w * h];
            labels.get(0, 0, label);
            byte[] here = new byte[w * h];
            things.get(0, 0, here);
            int[] values = new int[5];
            Mat mask = scope.mat();
            for (int l = 1; l < count; l++) {
                stats.get(l, 0, values);
                int[] b = {values[0], values[1], values[0] + values[2] - 1,
                        values[1] + values[3] - 1};
                if (values[4] < 0.5 * minArea * w * h || values[4] > MAX_AREA * w * h
                        || b[0] < 2 || b[1] < 2 || b[2] > w - 3 || b[3] > h - 3) {
                    continue;
                }
                Core.compare(labels, new Scalar(l), mask, Core.CMP_EQ);
                Rect box = new Rect(values[0], values[1], values[2], values[3]);
                Mat colored = scope.mat();
                Core.bitwise_and(mask.submat(box), different.submat(box), colored);
                if (Core.countNonZero(colored) < MIN_COLORED * values[4]) {
                    continue; // Astlöcher und Maserung sind nur dunkler als der Tisch.
                }
                Found f = piece(label, here, l, b, w, background, 0.8, 0.1);
                if (f != null) {
                    result.add(f);
                }
            }
        }
        if (result.isEmpty()) {
            background.release();
        }
        return result;
    }

    private static PhotoPieces choose(Mat photo, Mat small, List<Found> all, double minArea,
            double maxArea, boolean islands) {
        List<Found> kept = ofOneSize(all, small.size(), minArea, maxArea, islands);
        // Zwischen den Teilen bleiben Flecken Untergrund, die selbst wie Teile aussehen.
        Mat table = mainBackground(kept);
        if (table != null) {
            List<Found> solid = all.stream().filter(f -> !isTable(f, table))
                    .collect(Collectors.toCollection(ArrayList::new));
            kept = withNoses(ofOneSize(solid, small.size(), minArea, maxArea, islands), solid,
                    small.size());
        }
        kept.sort((a, b) -> Double.compare(center(a).y, center(b).y));
        Set<Mat> needed = Collections.newSetFromMap(new IdentityHashMap<>());
        kept.forEach(f -> needed.add(f.background));
        for (Found f : all) {
            if (!needed.contains(f.background)) {
                f.background.release();
            }
        }
        return new PhotoPieces(small, (double) photo.cols() / small.cols(), kept);
    }

    double quality(int i) {
        return found.get(i).quality;
    }

    public int size() {
        return found.size();
    }

    /**
     * Das Teil, wenn nur eines im Foto liegt, sonst {@code null}. Ein Teil mit hellem und dunklem
     * Muster zerfällt manchmal in zwei Umrisse; als Ganzes ausgeschnitten umfasst es dann beide.
     *
     * @param photo dasselbe Foto wie in {@link #find}
     */
    public Piece single(Mat photo) {
        if (found.size() > 3) {
            return null;
        }
        Piece piece = PieceSegmenter.segment(photo);
        if (piece == null || found.size() < 2) {
            return piece;
        }
        boolean all = piece.place != null;
        for (int i = 0; all && i < found.size(); i++) {
            Point center = center(found.get(i));
            all = piece.place.contains(new Point(center.x * zoom, center.y * zoom));
        }
        if (all) {
            return piece;
        }
        piece.release();
        return null;
    }

    /** Umriss in Pixeln des Fotos. */
    public List<Point> outline(int index) {
        if (found.get(index).exact != null) {
            return found.get(index).exact.points;
        }
        List<Point> result = new ArrayList<>();
        for (Point p : found.get(index).outline) {
            result.add(new Point(p.x * zoom, p.y * zoom));
        }
        return result;
    }

    /** Das Teil an dieser Stelle des Fotos, auch knapp daneben; sonst −1. */
    public int at(double x, double y) {
        return at(x, y, 0.35);
    }

    private int at(double x, double y, double margin) {
        Point tapped = new Point(x, y);
        int best = -1;
        double nearest = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < found.size(); i++) {
            Found f = found.get(i);
            MatOfPoint2f outline = new MatOfPoint2f(outline(i).toArray(new Point[0]));
            double inside = Imgproc.pointPolygonTest(outline, tapped, true);
            outline.release();
            if (inside > nearest && inside > -margin * zoom * Math.sqrt(f.area)) {
                nearest = inside;
                best = i;
            }
        }
        return best;
    }

    /**
     * Schneidet ein Teil genau aus.
     *
     * @param photo dasselbe Foto wie in {@link #find}
     */
    public Piece cut(Mat photo, int index) {
        if (found.get(index).exact != null) {
            Piece piece = PieceSegmenter.cut(photo, found.get(index).exact);
            if (piece != null) {
                return piece;
            }
        }
        Found f = found.get(index);
        Piece here;
        try (Scope scope = new Scope()) {
            Mat mask = scope.add(mask(f, small.size()));
            PieceIsolator.Isolated cleared = PieceIsolator.clear(photo, small, mask, f.background);
            here = PieceSegmenter.segment(cleared);
            cleared.release();
        }
        // Aus der Nähe gelingt der Umriss oft besser, etwa bei Nasen neben einem Nachbarn.
        Rect box = box(f);
        Piece near = cutAround(photo, (box.x + box.width / 2.0) * zoom,
                (box.y + box.height / 2.0) * zoom, 0.72 * Math.max(box.width, box.height) * zoom);
        if (near == null || here == null) {
            return here == null ? near : here;
        }
        double shrinkHere = PieceSegmenter.shrink(1.6 * Math.max(box.width, box.height) * zoom);
        double shrinkNear = PieceSegmenter.shrink(1.44 * Math.max(box.width, box.height) * zoom);
        double growth = near.area / (shrinkNear * shrinkNear) / (here.area / (shrinkHere * shrinkHere));
        boolean better = growth > 0.95 && growth < 1.4
                && PieceSegmenter.quality(near.mask) > 0.9 * PieceSegmenter.quality(here.mask);
        (better ? here : near).release();
        return better ? near : here;
    }

    /** Für Teile, die {@link #find} übersehen hat: das Teil rund um einen Punkt des Fotos. */
    public Piece cutAt(Mat photo, double x, double y) {
        double side = found.isEmpty() ? 0.25 * Math.min(photo.cols(), photo.rows())
                : zoom * Math.sqrt(found.stream().mapToDouble(f -> f.area).average().orElse(0));
        OutlineNet.Outline outline = OutlineNet.find(photo, new Point(x, y), side);
        if (outline != null && outline.certainty >= OutlineNet.MIN_CERTAINTY) {
            Piece piece = PieceSegmenter.cut(photo, outline);
            if (piece != null) {
                return piece;
            }
        }
        return cutAround(photo, x, y, 1.15 * side);
    }

    private static Piece cutAround(Mat photo, double x, double y, double reach) {
        Rect box = PieceSegmenter.grow(new Rect((int) x, (int) y, 1, 1), (int) reach,
                photo.size());
        Mat part = photo.submat(box);
        Piece piece = PieceSegmenter.segment(part);
        part.release();
        return piece;
    }

    public void release() {
        small.release();
        for (Found f : found) {
            f.background.release();
        }
    }

    private static Mat mask(Found f, Size size) {
        Mat mask = Mat.zeros(size, CvType.CV_8U);
        MatOfPoint polygon = new MatOfPoint(f.outline.toArray(new Point[0]));
        Imgproc.fillPoly(mask, Collections.singletonList(polygon), new Scalar(255));
        polygon.release();
        return mask;
    }

    private static Point center(Found f) {
        double x = 0;
        double y = 0;
        for (Point p : f.outline) {
            x += p.x / f.outline.size();
            y += p.y / f.outline.size();
        }
        return new Point(x, y);
    }

    /** Alle möglichen Teile, wenn der Untergrund richtig geraten ist. */
    private static List<Found> candidates(Mat background, double[] shrinks, double minArea,
            double maxArea) {
        List<Found> result = new ArrayList<>();
        double share = Core.countNonZero(background) / (double) background.total();
        if (share >= 0.08) {
            try (Scope scope = new Scope()) {
                Mat things = scope.mat();
                Core.bitwise_not(background, things);
                int size = Math.min(background.cols(), background.rows());
                for (double shrink : shrinks) {
                    separate(things, background, Math.max(1, shrink * size), minArea, maxArea,
                            result);
                }
            }
        }
        if (result.isEmpty()) {
            background.release();
        }
        return result;
    }

    private static void separate(Mat things, Mat background, double radius, double minArea,
            double maxArea, List<Found> result) {
        try (Scope scope = new Scope()) {
            Mat cores = scope.mat();
            Imgproc.erode(things, cores, scope.add(PieceSegmenter.disc(radius)), new Point(-1, -1),
                    1, Core.BORDER_CONSTANT, new Scalar(0));
            // Jedes Pixel gehört zum nächsten Kern.
            Mat inverse = scope.mat();
            Core.bitwise_not(cores, inverse);
            Mat distance = scope.mat();
            Mat nearest = scope.mat();
            Imgproc.distanceTransformWithLabels(inverse, distance, nearest, Imgproc.DIST_L2, 5,
                    Imgproc.DIST_LABEL_CCOMP);
            Mat close = scope.mat();
            Core.compare(distance, new Scalar(1.5 * radius + 1.5), close, Core.CMP_LE);
            Core.bitwise_and(close, things, close);

            int w = things.cols();
            int h = things.rows();
            int[] label = new int[w * h];
            nearest.get(0, 0, label);
            byte[] here = new byte[w * h];
            close.get(0, 0, here);
            int count = 0;
            for (int l : label) {
                count = Math.max(count, l + 1);
            }
            int[] pixels = new int[count];
            int[][] box = new int[count][];
            for (int i = 0; i < label.length; i++) {
                if (here[i] == 0) {
                    continue;
                }
                int l = label[i];
                int x = i % w;
                int y = i / w;
                pixels[l]++;
                if (box[l] == null) {
                    box[l] = new int[]{x, y, x, y};
                }
                int[] b = box[l];
                b[0] = Math.min(b[0], x);
                b[1] = Math.min(b[1], y);
                b[2] = Math.max(b[2], x);
                b[3] = Math.max(b[3], y);
            }
            for (int l = 0; l < count; l++) {
                int[] b = box[l];
                if (pixels[l] < minArea * w * h || pixels[l] > maxArea * w * h
                        || b[0] < 2 || b[1] < 2 || b[2] > w - 3 || b[3] > h - 3) {
                    continue; // Angeschnittene Teile haben nicht alle vier Seiten.
                }
                Found f = piece(label, here, l, b, w, background, 0, MIN_QUALITY);
                if (f != null) {
                    result.add(f);
                }
            }
        }
    }

    private static Found piece(int[] label, byte[] here, int which, int[] b, int width,
            Mat background, double minSurrounded, double minQuality) {
        try (Scope scope = new Scope()) {
            int edge = (int) Math.ceil(0.25 * Math.max(b[2] - b[0], b[3] - b[1])) + 2;
            Rect area = PieceSegmenter.grow(new Rect(b[0], b[1], b[2] - b[0] + 1,
                    b[3] - b[1] + 1), edge, background.size());
            byte[] values = new byte[area.width * area.height];
            for (int y = b[1]; y <= b[3]; y++) {
                for (int x = b[0]; x <= b[2]; x++) {
                    int at = y * width + x;
                    if (here[at] != 0 && label[at] == which) {
                        values[(y - area.y) * area.width + x - area.x] = (byte) 255;
                    }
                }
            }
            Mat mask = scope.add(new Mat(area.height, area.width, CvType.CV_8U));
            mask.put(0, 0, values);
            List<MatOfPoint> contours = new ArrayList<>();
            Imgproc.findContours(mask, contours, scope.mat(), Imgproc.RETR_EXTERNAL,
                    Imgproc.CHAIN_APPROX_NONE);
            MatOfPoint best = null;
            double size = 0;
            for (MatOfPoint contour : contours) {
                scope.add(contour);
                double a = Imgproc.contourArea(contour);
                if (a > size) {
                    size = a;
                    best = contour;
                }
            }
            if (best == null || size < MIN_SOLIDITY * hullArea(best) || Math.min(b[2] - b[0], b[3] - b[1])
                    < 0.45 * Math.max(b[2] - b[0], b[3] - b[1])) {
                return null;
            }
            mask.setTo(new Scalar(0));
            Imgproc.drawContours(mask, Collections.singletonList(best), 0, new Scalar(255), -1);
            double surrounded = PieceIsolator.surrounded(mask,
                    scope.add(background.submat(area)));
            double quality = PieceShape.straightness(best.toList(), size)
                    * (0.4 + 0.6 * surrounded);
            if (quality < minQuality || surrounded < minSurrounded) {
                return null;
            }
            List<Point> outline = new ArrayList<>();
            for (Point p : best.toArray()) {
                outline.add(new Point(p.x + area.x, p.y + area.y));
            }
            return new Found(outline, size, quality, background);
        }
    }

    private static double hullArea(MatOfPoint contour) {
        MatOfInt indices = new MatOfInt();
        Imgproc.convexHull(contour, indices);
        Point[] points = contour.toArray();
        List<Point> hull = new ArrayList<>();
        for (int i : indices.toArray()) {
            hull.add(points[i]);
        }
        MatOfPoint polygon = new MatOfPoint(hull.toArray(new Point[0]));
        double area = Imgproc.contourArea(polygon);
        indices.release();
        polygon.release();
        return area;
    }

    /** Je Stelle der beste Umriss. */
    private static List<Found> withoutOverlap(List<Found> all, Size size) {
        all.sort((a, b) -> Double.compare(b.quality, a.quality));
        List<Found> kept = new ArrayList<>();
        Mat taken = Mat.zeros(size, CvType.CV_8U);
        try (Scope scope = new Scope()) {
            for (Found f : all) {
                Mat mask = scope.add(mask(f, size));
                Mat both = scope.mat();
                Core.bitwise_and(mask, taken, both);
                if (Core.countNonZero(both) < 0.15 * f.area) {
                    kept.add(f);
                    Core.bitwise_or(taken, mask, taken);
                }
            }
        }
        taken.release();
        return kept;
    }

    /** Der Untergrund, der viel Fläche einnimmt und vor dem viele Teile gut zu sehen sind. */
    private static Mat mainBackground(List<Found> kept) {
        Map<Mat, Double> votes = new IdentityHashMap<>();
        Mat best = null;
        for (Found f : kept) {
            votes.merge(f.background, f.quality * f.quality * f.area
                    * Core.countNonZero(f.background), Double::sum);
            if (best == null || votes.get(f.background) > votes.get(best)) {
                best = f.background;
            }
        }
        return best;
    }

    private static boolean isTable(Found f, Mat table) {
        try (Scope scope = new Scope()) {
            Mat mask = scope.add(mask(f, table.size()));
            Core.bitwise_and(mask, table, mask);
            return Core.countNonZero(mask) > 0.5 * f.area;
        }
    }

    /**
     * Beim Trennen gehen manchmal Nasen verloren, und ohne sie wirken die Seiten sogar gerader.
     * Deshalb gewinnt ein etwas größerer Umriss, der den besten enthält.
     */
    private static List<Found> withNoses(List<Found> kept, List<Found> all, Size size) {
        List<Found> result = new ArrayList<>(kept);
        try (Scope scope = new Scope()) {
            Mat owner = scope.add(Mat.zeros(size, CvType.CV_8U));
            for (int i = 0; i < result.size(); i++) {
                owner.setTo(new Scalar(i % 255 + 1), scope.add(mask(result.get(i), size)));
            }
            Mat same = scope.mat();
            Mat others = scope.mat();
            for (int i = 0; i < kept.size(); i++) {
                Found f = kept.get(i);
                Rect box = box(f);
                for (Found g : all) {
                    if (g.area <= result.get(i).area || g.area > 1.4 * f.area
                            || g.quality < 0.7 * f.quality || !contains(box(g), box)) {
                        continue;
                    }
                    Mat larger = scope.add(mask(g, size));
                    Core.compare(owner, new Scalar(i % 255 + 1), same, Core.CMP_EQ);
                    Core.bitwise_and(larger, same, same);
                    Core.bitwise_and(larger, owner, others);
                    int inside = Core.countNonZero(same);
                    if (inside > 0.95 * f.area
                            && Core.countNonZero(others) - inside < 0.05 * g.area) {
                        result.set(i, g);
                    }
                }
                owner.setTo(new Scalar(i % 255 + 1), scope.add(mask(result.get(i), size)));
            }
        }
        return result;
    }

    private static Rect box(Found f) {
        MatOfPoint points = new MatOfPoint(f.outline.toArray(new Point[0]));
        Rect box = Imgproc.boundingRect(points);
        points.release();
        return box;
    }

    private static boolean contains(Rect a, Rect b) {
        return a.x <= b.x + 3 && a.y <= b.y + 3 && a.x + a.width >= b.x + b.width - 3
                && a.y + a.height >= b.y + b.height - 3;
    }

    /**
     * Die Teile eines Puzzles sind ähnlich groß, Maserung und Bruchstücke nicht. Gesucht ist die
     * Größe, bei der zusammen am meisten Fläche nach Puzzleteilen aussieht.
     */
    private static List<Found> ofOneSize(List<Found> all, Size size, double minArea,
            double maxArea, boolean islands) {
        List<List<Found>> choices = new ArrayList<>();
        List<Double> scores = new ArrayList<>();
        double most = 0;
        for (double area = minArea * size.area(); area < maxArea * size.area(); area *= 1.25) {
            List<Found> alike = new ArrayList<>();
            for (Found f : all) {
                if (f.area < SIZE_RATIO * area && f.area * SIZE_RATIO > area) {
                    alike.add(f);
                }
            }
            alike = withoutOverlap(alike, size);
            double score = islands ? alike.size()
                    : alike.stream().mapToDouble(f -> f.quality * f.quality * f.area).sum();
            choices.add(alike);
            scores.add(score);
            most = Math.max(most, score);
        }
        // Neben einzelnen Teilen liegen oft Paare und Gruppen; die Teile sind die kleineren.
        double enough = islands ? 0.6 * most : most;
        List<Found> best = new ArrayList<>();
        double bestScore = 0;
        for (int i = 0; i < choices.size() && most > 0; i++) {
            if (scores.get(i) >= enough && scores.get(i) > bestScore) {
                best = choices.get(i);
                bestScore = scores.get(i);
            } else if (bestScore > 0) {
                break;
            }
        }
        return best;
    }
}
