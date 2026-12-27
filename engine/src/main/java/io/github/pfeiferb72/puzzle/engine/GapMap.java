package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.core.TermCriteria;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Feine Karte des bisherigen Stands: Liegt an dieser Stelle schon ein Teil, oder sieht man den
 * Tisch? Fein genug, um Nasen und Löcher am Rand einer Lücke zu erkennen.
 *
 * <p>Jeder Punkt wird mit den Farben des Tisches und mit der Vorlage verglichen. Sehen beide dort
 * gleich aus, bleibt der Wert nahe 0 und zählt beim Vergleich mit dem Teil nicht.
 */
final class GapMap {

    private static final int MAX_SIDE = 40;
    /** Darunter sind Nasen und Löcher im Foto nicht mehr zu unterscheiden. */
    private static final double MIN_SIDE = 12;
    private static final double MAX_PIXELS = 3e6;
    private static final int TABLE_COLORS = 5;
    private static final int TABLE_SAMPLES = 4000;
    /** Farbrauschen, das im Foto immer vorkommt (Lab, gewichtet). */
    private static final double NOISE = 5;

    /**
     * So viel eines Stücks muss im groben Vergleich zur Vorlage passen. Lose Gruppen liegen bei
     * höchstens 0,05, ein schmaler Rahmen aus Randteilen bei 0,3.
     */
    private static final double MIN_AGREEMENT = 0.15;

    /** Kartenpixel je Vorlagenpixel. */
    final double scale;
    final int width;
    final int height;
    /** 1 = sicher belegt, −1 = sicher frei, 0 = unbekannt. */
    private final float[] evidence;

    private GapMap(double scale, int width, int height, float[] evidence) {
        this.scale = scale;
        this.width = width;
        this.height = height;
        this.evidence = evidence;
    }

    /** Wert an einer Stelle der Vorlage (Vorlagenpixel); außerhalb 0. */
    float at(double x, double y) {
        int col = (int) Math.floor(x * scale);
        int row = (int) Math.floor(y * scale);
        if (col < 0 || row < 0 || col >= width || row >= height) {
            return 0;
        }
        return evidence[row * width + col];
    }

    /** Belegter Anteil im Umkreis jeder Stelle, 0 bis 1; Unklares gilt als frei. */
    Mat filled(Size size, double pieceSide) {
        try (Scope scope = new Scope()) {
            Mat m = scope.add(new Mat(height, width, CvType.CV_32F));
            m.put(0, 0, evidence);
            Core.max(m, new Scalar(0), m);
            int box = (int) (pieceSide * scale * 0.7) | 1;
            Imgproc.blur(m, m, new Size(box, box));
            Mat result = new Mat();
            Imgproc.resize(m, result, size, 0, 0, Imgproc.INTER_AREA);
            return result;
        }
    }

    /** Als Graubild zum Ansehen: weiß = belegt, schwarz = frei. */
    Mat picture() {
        Mat m = new Mat(height, width, CvType.CV_32F);
        m.put(0, 0, evidence);
        m.convertTo(m, CvType.CV_8U, 127, 128);
        return m;
    }

    /** Kartenauflösung in Pixeln je Vorlagenpixel; 0, wenn das Foto zu grob ist. */
    static double scaleFor(Reference reference, double photoPerReference) {
        double side = Math.min(MAX_SIDE, Math.min(reference.pieceSide * photoPerReference,
                Math.sqrt(MAX_PIXELS / reference.pieces)));
        return side < MIN_SIDE ? 0 : side / reference.pieceSide;
    }

    /**
     * @param flat    Foto, auf die Vorlage entzerrt, BGR
     * @param visible 1, wo das Foto die Vorlage zeigt, sonst 0; 32 Bit
     * @param filled  grobe Belegung in beliebiger Auflösung, 0 bis 1
     * @param around  Farben des Untergrunds neben dem Puzzle, Lab gewichtet, eine je Zeile
     * @return {@code null}, wenn der Tisch nirgends zu sehen ist
     */
    static GapMap build(Mat flat, Mat visible, Mat filled, Mat around, Reference reference,
            double scale) {
        try (Scope scope = new Scope()) {
            Size size = flat.size();
            Mat photo = scope.add(Images.toLabFloat(flat));
            Reference.CoarseLevel.weightColors(photo);
            Mat small = scope.mat();
            Imgproc.resize(reference.bgr, small, size, 0, 0, Imgproc.INTER_AREA);
            Mat picture = scope.add(Images.toLabFloat(small));
            Reference.CoarseLevel.weightColors(picture);
            Mat coarse = scope.mat();
            Imgproc.resize(filled, coarse, size, 0, 0, Imgproc.INTER_LINEAR);

            // Farbstich und Licht wechseln über das Foto: örtlich an belegten Stellen messen.
            Mat sure = scope.mat();
            Imgproc.threshold(coarse, sure, 0.85, 1, Imgproc.THRESH_BINARY);
            Core.multiply(sure, visible, sure);
            Mat light = scope.add(localCast(photo, picture, sure, 4 * scale * reference.pieceSide));
            Core.add(picture, light, picture);

            Mat toPicture = scope.add(pictureDistance(photo, picture));
            Mat table = tableColors(photo, visible, coarse, toPicture, around, scope);
            if (table == null) {
                return null;
            }
            Mat toTable = scope.add(tableDistance(photo, table));
            Mat evidence = scope.mat();
            Core.subtract(toTable, toPicture, evidence);
            // Ab dieser Differenz gilt ein Pixel als eindeutig.
            Core.multiply(evidence, new Scalar(1 / 6.0), evidence);
            Core.min(evidence, new Scalar(1), evidence);
            Core.max(evidence, new Scalar(-1), evidence);
            Core.multiply(evidence, visible, evidence);
            double side = scale * reference.pieceSide;
            dropLoose(evidence, toTable, coarse, side);
            Imgproc.GaussianBlur(evidence, evidence, new Size(0, 0), Math.max(0.6, side * 0.025));
            // Das Glätten entfernt Rauschen, macht aber auch die Kanten weich.
            Core.multiply(evidence, new Scalar(1.8), evidence);
            Core.min(evidence, new Scalar(1), evidence);
            Core.max(evidence, new Scalar(-1), evidence);
            return new GapMap(scale, evidence.cols(), evidence.rows(), values(evidence));
        }
    }

    /**
     * Im Rahmen liegen oft lose Teile und Gruppen, die noch nicht an ihrem Platz sind. Was als
     * Ganzes nicht zur Vorlage darunter passt, zählt weder als belegt noch als frei.
     */
    private static void dropLoose(Mat evidence, Mat toTable, Mat coarse, double side) {
        try (Scope scope = new Scope()) {
            Mat things = scope.mat();
            Core.compare(toTable, new Scalar(9), things, Core.CMP_GT);
            Mat labels = scope.mat();
            Mat stats = scope.mat();
            int count = Imgproc.connectedComponentsWithStats(things, labels, stats, scope.mat(),
                    4, CvType.CV_32S);
            int[] label = new int[(int) labels.total()];
            labels.get(0, 0, label);
            float[] fits = values(coarse);
            float[] result = values(evidence);
            double[] agreement = new double[count];
            for (int i = 0; i < label.length; i++) {
                agreement[label[i]] += fits[i];
            }
            boolean[] loose = new boolean[count];
            for (int k = 1; k < count; k++) {
                double area = stats.get(k, Imgproc.CC_STAT_AREA)[0];
                loose[k] = agreement[k] < MIN_AGREEMENT * area;
            }
            for (int i = 0; i < label.length; i++) {
                if (loose[label[i]]) {
                    result[i] = 0;
                }
            }
            evidence.put(0, 0, result);
        }
    }

    private static Mat localCast(Mat photo, Mat picture, Mat sure, double reach) {
        try (Scope scope = new Scope()) {
            // Sehr weiches Ergebnis, deshalb reicht ein Achtel der Auflösung.
            Size size = new Size(Math.max(1, photo.cols() / 8), Math.max(1, photo.rows() / 8));
            Mat sure3 = scope.mat();
            List<Mat> same = List.of(sure, sure, sure);
            Core.merge(same, sure3);
            Mat difference = scope.mat();
            Core.subtract(photo, picture, difference);
            Core.multiply(difference, sure3, difference);
            Mat top = scope.mat();
            Mat bottom = scope.mat();
            Imgproc.resize(difference, top, size, 0, 0, Imgproc.INTER_AREA);
            Imgproc.resize(sure3, bottom, size, 0, 0, Imgproc.INTER_AREA);
            Scalar sum = Core.sumElems(top);
            double weight = Math.max(1e-6, Core.sumElems(bottom).val[0]);
            // Wo nichts liegt, gilt der Mittelwert des ganzen Fotos.
            double prior = 0.02;
            Scalar mean = new Scalar(sum.val[0] / weight * prior, sum.val[1] / weight * prior,
                    sum.val[2] / weight * prior);
            double sigma = Math.max(1, reach / 8);
            Imgproc.GaussianBlur(top, top, new Size(0, 0), sigma);
            Imgproc.GaussianBlur(bottom, bottom, new Size(0, 0), sigma);
            Core.add(top, mean, top);
            Core.add(bottom, new Scalar(prior, prior, prior), bottom);
            Core.divide(top, bottom, top);
            Mat result = new Mat();
            Imgproc.resize(top, result, photo.size(), 0, 0, Imgproc.INTER_LINEAR);
            return result;
        }
    }

    /**
     * Hauptfarben des Tisches, aus den Lücken und vom Rand rund um das Puzzle.
     *
     * <p>Beide Quellen können täuschen: Neben dem Puzzle liegen oft lose Teile, und eine
     * vermeintliche Lücke kann heller Himmel sein. Am sichersten ist, was an beiden vorkommt.
     */
    private static Mat tableColors(Mat photo, Mat visible, Mat coarse, Mat toPicture, Mat around,
            Scope scope) {
        int w = photo.cols();
        int h = photo.rows();
        float[] seen = values(visible);
        float[] full = values(coarse);
        float[] different = values(toPicture);
        Random random = new Random(5);
        List<float[]> samples = new ArrayList<>();
        float[] pixel = new float[3];
        for (int i = 0; i < 20 * TABLE_SAMPLES && samples.size() < TABLE_SAMPLES; i++) {
            int at = random.nextInt(w * h);
            if (seen[at] > 0.99 && full[at] < 0.3 && different[at] > 9) {
                photo.get(at / w, at % w, pixel);
                samples.add(pixel.clone());
            }
        }
        int inside = samples.size();
        for (int i = 0; around.rows() >= 100 && i < TABLE_SAMPLES; i++) {
            around.get(random.nextInt(around.rows()), 0, pixel);
            samples.add(pixel.clone());
        }
        int outside = samples.size() - inside;
        if (samples.size() < 50) {
            return null;
        }
        Mat data = scope.add(new Mat(samples.size(), 3, CvType.CV_32F));
        for (int i = 0; i < samples.size(); i++) {
            data.put(i, 0, samples.get(i));
        }
        Mat labels = scope.mat();
        Mat centers = scope.mat();
        Core.setRNGSeed(11);
        Core.kmeans(data, TABLE_COLORS, labels,
                new TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 20, 0.5), 2,
                Core.KMEANS_PP_CENTERS, centers);
        int[] label = new int[samples.size()];
        labels.get(0, 0, label);
        double[] shareInside = new double[TABLE_COLORS];
        double[] shareOutside = new double[TABLE_COLORS];
        for (int i = 0; i < label.length; i++) {
            if (i < inside) {
                shareInside[label[i]] += 1.0 / inside;
            } else {
                shareOutside[label[i]] += 1.0 / outside;
            }
        }
        List<Integer> chosen = new ArrayList<>();
        for (int k = 0; k < TABLE_COLORS; k++) {
            if (shareInside[k] > 0.05 && shareOutside[k] > 0.05) {
                chosen.add(k);
            }
        }
        double[] only = outside > 0 ? shareOutside : shareInside;
        for (int k = 0; chosen.isEmpty() && k < TABLE_COLORS; k++) {
            if (only[k] > 0.12) {
                chosen.add(k);
            }
        }
        Mat table = scope.add(new Mat(chosen.size(), 3, CvType.CV_32F));
        for (int i = 0; i < chosen.size(); i++) {
            centers.get(chosen.get(i), 0, pixel);
            table.put(i, 0, pixel);
        }
        return table;
    }

    private static float[] values(Mat mat) {
        float[] result = new float[(int) mat.total()];
        mat.get(0, 0, result);
        return result;
    }

    /** Abstand zur nächsten Tischfarbe, in Vielfachen des Rauschens. */
    private static Mat tableDistance(Mat photo, Mat table) {
        Mat best = null;
        for (int i = 0; i < table.rows(); i++) {
            double[] color = {table.get(i, 0)[0], table.get(i, 1)[0], table.get(i, 2)[0]};
            Mat distance = Images.colorDistance(photo, color, PieceLocator.lightnessWeight);
            if (best == null) {
                best = distance;
            } else {
                Core.min(best, distance, best);
                distance.release();
            }
        }
        Core.multiply(best, new Scalar(1 / NOISE), best);
        limit(best);
        return best;
    }

    /** Abstand zur Vorlage; kleine Verschiebungen sind erlaubt. */
    private static Mat pictureDistance(Mat photo, Mat picture) {
        try (Scope scope = new Scope()) {
            Mat kernel = scope.add(Imgproc.getStructuringElement(Imgproc.MORPH_RECT,
                    new Size(5, 5)));
            Mat low = scope.mat();
            Mat high = scope.mat();
            Imgproc.erode(picture, low, kernel);
            Imgproc.dilate(picture, high, kernel);
            Mat nearest = scope.mat();
            Core.max(photo, low, nearest);
            Core.min(nearest, high, nearest);
            Core.subtract(photo, nearest, nearest);
            Mat distance = Images.colorDistance(nearest, new double[3],
                    PieceLocator.lightnessWeight);
            Core.multiply(distance, new Scalar(1 / NOISE), distance);
            limit(distance);
            return distance;
        }
    }

    /** Quadriert, aber begrenzt: Einzelne Ausreißer sollen nicht alles übertönen. */
    private static void limit(Mat distance) {
        Core.min(distance, new Scalar(6), distance);
        Core.multiply(distance, distance, distance);
    }
}
