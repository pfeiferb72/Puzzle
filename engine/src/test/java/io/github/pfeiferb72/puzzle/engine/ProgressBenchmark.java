package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

import java.util.List;
import java.util.Random;

/** Misst Ausrichtung und Belegung am Fortschrittsfoto: {@code <Teilezahl> <Holzbild> <Bild>...} */
final class ProgressBenchmark {

    public static void main(String[] args) {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        int pieces = Integer.parseInt(args[0]);
        Mat wood = Imgcodecs.imread(args[1]);
        for (int i = 2; i < args.length; i++) {
            Mat print = Imgcodecs.imread(args[i]);
            int[] grid = Reference.estimateGrid(print.cols(), print.rows(), pieces);
            SyntheticPuzzle puzzle = new SyntheticPuzzle(print, grid[0], grid[1], 11);
            Reference reference = new Reference(puzzle.boxPicture(1800, 5), pieces);
            for (int n = 0; n < 3; n++) {
                boolean[][] placed = blobs(grid, new double[]{0.15, 0.4, 0.75}[n], 40 + n);
                Mat photo = puzzle.photographProgress(placed, Benchmark.table(n, wood), n);
                long start = System.nanoTime();
                Progress progress = ProgressAnalyzer.analyze(photo, reference);
                long time = (System.nanoTime() - start) / 1000000;
                if (System.getProperty("dump") != null) {
                    Imgcodecs.imwrite(System.getProperty("dump") + "/p" + i + n + ".jpg", photo);
                }
                if (progress == null) {
                    System.out.printf("%d: nicht ausgerichtet, %d ms%n", n, time);
                    continue;
                }
                int hit = 0, falseAlarm = 0, full = 0;
                for (int r = 0; r < grid[1]; r++) {
                    for (int c = 0; c < grid[0]; c++) {
                        boolean seen = progress.filledAt((c + .5) / grid[0], (r + .5) / grid[1])
                                > 0.5;
                        if (placed[r][c]) {
                            full++;
                            if (seen) hit++;
                        } else if (seen) {
                            falseAlarm++;
                        }
                    }
                }
                int free = grid[0] * grid[1] - full;
                // Findet das Fortschrittsfoto freie Plätze besser?
                PieceLocator locator = new PieceLocator(reference);
                Random random = new Random(n);
                int with = 0, without = 0, tries = Integer.getInteger("tries", 8);
                for (int k = 0; k < tries; k++) {
                    int c, r;
                    do {
                        c = random.nextInt(grid[0]);
                        r = random.nextInt(grid[1]);
                    } while (placed[r][c]);
                    double angle = random.nextDouble() * 360;
                    Mat shot = puzzle.photographPiece(c, r, angle, Benchmark.table(k % 4, wood), k);
                    Piece piece = PieceSegmenter.segment(shot);
                    List<Match> a = locator.locate(piece, null, 3);
                    List<Match> b = locator.locate(piece, progress, 3);
                    if (Benchmark.rank(a, reference.bgr, grid, c, r, angle) == 0) without++;
                    if (Benchmark.rank(b, reference.bgr, grid, c, r, angle) == 0) with++;
                    System.gc();
                }
                System.out.printf("%d: gelegt %d, erkannt %.0f %%, Fehlalarm %.0f %%, %d ms | "
                                + "Platz 1 ohne/mit Foto: %d/%d von %d%n", n, full,
                        100.0 * hit / full, 100.0 * falseAlarm / free, time, without, with, tries);
            }
        }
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
