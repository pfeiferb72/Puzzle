package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.CvType;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.List;
import java.util.Random;

/** Misst die Trefferquote: {@code Benchmark <Teilezahl> <Teile je Bild> <Holzbild|-> <Bild>...} */
final class Benchmark {

    public static void main(String[] args) {
        String lib = System.getProperty("opencv.lib");
        if (lib != null) {
            System.load(lib);
        } else {
            System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        }
        int pieces = Integer.parseInt(args[0]);
        int perImage = Integer.parseInt(args[1]);
        String dump = System.getProperty("dump");
        Mat wood = args[2].equals("-") ? null : Imgcodecs.imread(args[2]);
        int total = 0, top1 = 0, top3 = 0, lost = 0, shapeOk = 0, shapeSeen = 0;
        long time = 0;
        for (int i = 3; i < args.length; i++) {
            Mat print = Imgcodecs.imread(args[i]);
            int[] grid = Reference.estimateGrid(print.cols(), print.rows(), pieces);
            SyntheticPuzzle puzzle = new SyntheticPuzzle(print, grid[0], grid[1], 11);
            Mat box = puzzle.boxPicture(Integer.getInteger("box", 1800), 5);
            Reference reference = new Reference(box, pieces);
            reference.prepare();
            PieceLocator locator = new PieceLocator(reference);
            Random random = new Random(Long.getLong("seed", 3));
            int ok1 = 0, ok3 = 0, missing = 0;
            for (int n = 0; n < perImage; n++) {
                int c = random.nextInt(grid[0]);
                int r = random.nextInt(grid[1]);
                if (Boolean.getBoolean("border")) {
                    // Nur Rand- und Eckteile.
                    if (random.nextBoolean()) {
                        r = random.nextBoolean() ? 0 : grid[1] - 1;
                    } else {
                        c = random.nextBoolean() ? 0 : grid[0] - 1;
                    }
                }
                double angle = random.nextDouble() * 360;
                File cached = new File(System.getProperty("java.io.tmpdir"), "puzzle-"
                        + Integer.toHexString(args[i].hashCode()) + "-" + pieces + "-"
                        + Long.getLong("seed", 3) + (Boolean.getBoolean("border") ? "b" : "") + "-" + n + ".png");
                if (!cached.exists()) {
                    Imgcodecs.imwrite(cached.getPath(),
                            puzzle.photographPiece(c, r, angle, table(n % 4, wood),
                                    n + 1000 * Long.getLong("seed", 3)));
                    System.gc();
                }
                Mat photo = Imgcodecs.imread(cached.getPath());
                long start = System.nanoTime();
                Piece piece = PieceSegmenter.segment(photo);
                long middle = System.nanoTime();
                String verdict = "kein Teil";
                if (piece == null) {
                    missing++;
                } else {
                    List<Match> found = locator.locate(piece, null, 3);
                    int borders = (c == 0 ? 1 : 0) + (c == grid[0] - 1 ? 1 : 0)
                            + (r == 0 ? 1 : 0) + (r == grid[1] - 1 ? 1 : 0);
                    PieceShape.Kind truth = borders == 0 ? PieceShape.Kind.INNER
                            : borders == 1 ? PieceShape.Kind.EDGE : PieceShape.Kind.CORNER;
                    shapeSeen++;
                    if (piece.shape.kind == truth) {
                        shapeOk++;
                    } else {
                        System.out.println("   Form falsch: " + piece.shape.kind + " statt " + truth
                                + " (" + c + "," + r + ")");
                    }
                    time += System.nanoTime() - start;
                    int rank = rank(found, box, grid, c, r, angle);
                    if (rank == 0) ok1++;
                    if (rank >= 0) ok3++;
                    if (Boolean.getBoolean("csv")) {
                        System.out.printf(java.util.Locale.ROOT, "CSV,%d,%.4f,%.4f,%.4f%n", rank,
                                found.get(0).confidence, found.get(0).score, found.get(0).score - found.get(0).lead);
                    }
                    verdict = "Rang " + rank + String.format(" score %.2f anteil %.2f",
                            found.get(0).score, found.get(0).confidence);
                }
                if (Boolean.getBoolean("verbose")) {
                    System.out.printf("   %d tisch %d (%d,%d) %.0f° %s seg %d ms ges %d ms%n", n,
                            n % 4, c, r, angle, verdict, (middle - start) / 1000000,
                            (System.nanoTime() - start) / 1000000);
                }
                photo.release();
                if (dump != null) {
                    Imgcodecs.imwrite(dump + "/" + new File(args[i]).getName() + n + ".jpg", photo);
                    if (piece != null) {
                        Mat cut = Mat.zeros(piece.bgr.size(), CvType.CV_8UC3);
                        piece.bgr.copyTo(cut, piece.mask);
                        Imgcodecs.imwrite(dump + "/" + new File(args[i]).getName() + n + "c.jpg",
                                cut);
                    }
                }
            }
            System.out.printf("%-60s %dx%d  Platz 1: %d/%d  Top 3: %d  ohne Teil: %d%n",
                    args[i].replaceAll(".*/(wallpapers|backgrounds)/", ""), grid[0], grid[1], ok1,
                    perImage, ok3, missing);
            total += perImage;
            top1 += ok1;
            top3 += ok3;
            lost += missing;
        }
        System.out.printf("Form richtig erkannt: %d von %d%n", shapeOk, shapeSeen);
        System.out.printf("GESAMT %d Teile: Platz 1 %.1f %%, Top 3 %.1f %%, ohne %d, %d ms/Teil%n",
                pieces, 100.0 * top1 / total, 100.0 * top3 / total, lost,
                time / 1000000 / Math.max(1, total));
    }

    static int rank(List<Match> found, Mat box, int[] grid, int c, int r, double angle) {
        for (int k = 0; k < found.size(); k++) {
            Match m = found.get(k);
            double dx = m.x * grid[0] - (c + 0.5);
            double dy = m.y * grid[1] - (r + 0.5);
            double turn = Math.abs(((m.rotation + angle) % 360 + 540) % 360 - 180);
            if (Math.hypot(dx, dy) < 0.6 && turn < 20) {
                return k;
            }
        }
        return -1;
    }

    static Mat table(int kind, Mat wood) {
        if (kind == 0 && wood != null) {
            Mat m = new Mat();
            Core.multiply(wood, new Scalar(0.35, 0.55, 0.8), m);
            return m;
        }
        Scalar[] color = {new Scalar(60, 110, 160), new Scalar(225, 228, 230),
                new Scalar(95, 95, 95), new Scalar(120, 60, 35)};
        Mat m = new Mat(600, 800, CvType.CV_8UC3, color[kind]);
        Mat noise = new Mat(m.size(), CvType.CV_8UC3);
        Core.randu(noise, 0, 14);
        Core.add(m, noise, m);
        return m;
    }
}
