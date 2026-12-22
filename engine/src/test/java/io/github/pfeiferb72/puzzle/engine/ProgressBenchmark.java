package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.function.Supplier;

/**
 * Misst, was das Foto des Stands bringt: {@code <Teilezahl> <Teile je Foto> <Bild>...}
 *
 * <p>Drei Stände (40, 75 und 95 % gelegt), jeweils ohne und mit Foto. CSV-Zeilen: Rang je Verfahren, Sicherheit, Punkte, Vorsprung.
 */
final class ProgressBenchmark {

    private static final double[] SHARES = {0.4, 0.75, 0.95};

    public static void main(String[] args) {
        String lib = System.getProperty("opencv.lib");
        if (lib != null) {
            System.load(lib);
        } else {
            System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        }
        int pieces = Integer.parseInt(args[0]);
        int tries = Integer.parseInt(args[1]);
        long seed = Long.getLong("seed", 3);
        String dump = System.getProperty("dump");
        for (int i = 2; i < args.length; i++) {
            Mat print = Imgcodecs.imread(args[i]);
            int[] grid = Reference.estimateGrid(print.cols(), print.rows(), pieces);
            SyntheticPuzzle puzzle = new SyntheticPuzzle(print, grid[0], grid[1], 11 + seed);
            puzzle.lens = 0.005;
            Reference reference = new Reference(puzzle.boxPicture(1800, 5), pieces);
            reference.prepare();
            PieceLocator locator = new PieceLocator(reference);
            String name = args[i].replaceAll(".*/", "").replaceAll("_by.*|[.].*", "");
            String cache = System.getProperty("java.io.tmpdir") + "/stand-" + name + "-" + pieces
                    + "-" + seed + "-";
            for (int n = 0; n < SHARES.length; n++) {
                boolean[][] placed = blobs(grid, SHARES[n], 40 + n + 10 * seed);
                int look = Math.abs(name.hashCode() % 1000);
                Mat photo = cached(cache + n, () -> puzzle.photographProgress(placed,
                        Benchmark.table((int) ((look + seed) % 4), TestPictures.wood(seed)),
                        look + seed));
                long start = System.nanoTime();
                Progress progress = ProgressAnalyzer.analyze(photo, reference);
                long time = (System.nanoTime() - start) / 1000000;
                if (dump != null) {
                    Imgcodecs.imwrite(dump + "/" + name + n + ".jpg", photo);
                    if (progress != null && progress.gaps != null) {
                        Imgcodecs.imwrite(dump + "/" + name + n + "g.png", progress.gaps.picture());
                    }
                }
                if (progress == null) {
                    System.out.printf("AUS,%s,%.2f,%d ms%n", name, SHARES[n], time);
                    continue;
                }
                Random random = new Random(n + 10 * seed + 1000L * look);
                for (int k = 0; k < tries; k++) {
                    int cell;
                    do {
                        cell = random.nextInt(grid[0] * grid[1]);
                    } while (placed[cell / grid[0]][cell % grid[0]]);
                    int c = cell % grid[0];
                    int r = cell / grid[0];
                    double angle = random.nextDouble() * 360;
                    int kind = k % 4;
                    Mat shot = cached(cache + n + "-" + k, () -> puzzle.photographPiece(c, r, angle,
                            Benchmark.table(kind, TestPictures.wood(r)), c + 100L * r + seed));
                    Piece piece = PieceSegmenter.segment(shot);
                    if (piece == null) {
                        System.out.printf("OHNE,%s%n", name);
                        continue;
                    }
                    int neighbours = taken(placed, r - 1, c) + taken(placed, r + 1, c)
                            + taken(placed, r, c - 1) + taken(placed, r, c + 1);
                    int[] ranks = new int[2];
                    Progress[] with = {null, progress};
                    List<Match> found = null;
                    long search = 0;
                    Match alone = null;
                    for (int m = Boolean.getBoolean("only") ? 1 : 0; m < 2; m++) {
                        long begin = System.nanoTime();
                        found = locator.locate(piece, with[m], 3);
                        search = (System.nanoTime() - begin) / 1000000;
                        if (m == 0) alone = found.get(0);
                        ranks[m] = Benchmark.rank(found, reference.bgr, grid, c, r, angle);
                    }
                    GapFit fit = new GapFit(piece, progress.gaps, reference);
                    GapFit.Fit truth = progress.gaps == null ? new GapFit.Fit(0, 0)
                            : fit.near(
                                    new PieceLocator.Candidate((c + 0.5) * reference.width / grid[0],
                                            (r + 0.5) * reference.height / grid[1], angle, fit.scale, 0));
                    Match best = found.get(0);
                    System.out.printf(Locale.ROOT, "CSV,%s,%.2f,%d,%d,%d,%.4f,%.4f,%.4f,"
                                    + "%d,%d,%d,%s,%d,%d,%s,%.2f,%d,%.3f,%.3f,%d,%.4f,%.4f,%.4f,%.4f%n",
                            name, SHARES[n], neighbours, ranks[0], ranks[1],
                            best.confidence, best.score, best.lead, best.fittingSides, search, time,
                            locator.timings().replace(",", ""), c, r,
                            piece.shape.kind, truth.value, truth.sides, fit.scale,
                            locator.scoreAt(piece, progress, (c + 0.5) * reference.width / grid[0],
                                    (r + 0.5) * reference.height / grid[1], angle), k, angle,
                            alone == null ? 0 : alone.confidence, alone == null ? 0 : alone.score,
                            alone == null ? 0 : alone.lead);
                    piece.release();
                    shot.release();
                }
                System.gc();
            }
        }
    }

    private static Mat cached(String path, Supplier<Mat> photo) {
        File file = new File(path + ".png");
        if (!file.exists()) {
            Imgcodecs.imwrite(file.getPath(), photo.get());
        }
        return Imgcodecs.imread(file.getPath());
    }

    private static int taken(boolean[][] placed, int r, int c) {
        return r >= 0 && c >= 0 && r < placed.length && c < placed[0].length && placed[r][c]
                ? 1 : 0;
    }

    /** Rand plus zufällig gewachsene Inseln, so wie man eben puzzelt. */
    static boolean[][] blobs(int[] grid, double share, long seed) {
        Random random = new Random(seed);
        boolean[][] placed = new boolean[grid[1]][grid[0]];
        int count = 0;
        for (int r = 0; r < grid[1]; r++) {
            for (int c = 0; c < grid[0]; c++) {
                if (r == 0 || c == 0 || r == grid[1] - 1 || c == grid[0] - 1) {
                    placed[r][c] = true;
                    count++;
                }
            }
        }
        int wanted = Math.max(count, (int) (share * grid[0] * grid[1]));
        while (count < wanted) {
            int cx = random.nextInt(grid[0]);
            int cy = random.nextInt(grid[1]);
            int radius = 1 + random.nextInt(4);
            for (int r = Math.max(0, cy - radius); r <= Math.min(grid[1] - 1, cy + radius); r++) {
                for (int c = Math.max(0, cx - radius); c <= Math.min(grid[0] - 1, cx + radius);
                        c++) {
                    if (!placed[r][c] && count < wanted
                            && Math.hypot(r - cy, c - cx) <= radius) {
                        placed[r][c] = true;
                        count++;
                    }
                }
            }
        }
        return placed;
    }
}
