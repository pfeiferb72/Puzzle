package io.github.pfeiferb72.puzzle.engine;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import org.junit.BeforeClass;
import org.junit.Test;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.Arrays;
import java.util.List;

public class EngineTest {

    private static final int[][] MANY = {{2, 11}, {5, 11}, {8, 11}, {2, 13}, {5, 13}, {8, 13},
            {2, 15}, {5, 15}, {8, 15}};

    private static SyntheticPuzzle puzzle;
    private static Reference reference;

    @BeforeClass
    public static void setUp() throws Exception {
        try {
            // Auf dem PC liefert org.openpnp die native Bibliothek mit.
            Class.forName("nu.pattern.OpenCV").getMethod("loadLocally").invoke(null);
        } catch (ClassNotFoundException e) {
            System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        }
        puzzle = new SyntheticPuzzle(TestPictures.village(2400, 1600, 4), 25, 20, 9);
        reference = new Reference(puzzle.boxPicture(1800, 2), 500);
        reference.prepare();
    }

    @Test
    public void findsPiecesInAnyRotation() {
        int[][] cells = {{3, 14}, {12, 13}, {21, 12}, {7, 17}, {18, 18}, {0, 15}, {24, 19},
                {11, 9}, {5, 11}, {15, 16}, {20, 8}, {9, 12}};
        Mat[] tables = {TestPictures.table(60, 110, 160), TestPictures.table(225, 228, 230),
                TestPictures.table(95, 95, 95), TestPictures.table(120, 60, 35)};
        PieceLocator locator = new PieceLocator(reference);
        int first = 0;
        for (int i = 0; i < cells.length; i++) {
            double angle = (i * 73 + 10) % 360;
            Mat photo = puzzle.photographPiece(cells[i][0], cells[i][1], angle, tables[i % 4], i);
            Piece piece = PieceSegmenter.segment(photo);
            assertNotNull("Teil " + i + " nicht erkannt", piece);
            List<Match> found = locator.locate(piece, null, 3);
            int rank = rank(found, cells[i][0], cells[i][1], angle);
            System.out.printf("Teil %d: Rang %d, Sicherheit %.2f%n", i, rank, found.get(0).confidence);
            for (Match m : found) {
                assertStraight(piece, m);
            }
            if (rank == 0) {
                first++;
            } else {
                assertTrue("falsch und trotzdem sicher", found.get(0).confidence < 0.9);
            }
            photo.release();
            piece.release();
        }
        assertTrue("nur " + first + " von " + cells.length, first >= 10);
    }

    @Test
    public void recognisesBorderAndCornerPieces() {
        int[][] cells = {{0, 0}, {24, 19}, {24, 0}, {0, 19}, {10, 0}, {0, 7}, {24, 12}, {13, 19},
                {12, 10}, {5, 4}};
        PieceShape.Kind[] kinds = {PieceShape.Kind.CORNER, PieceShape.Kind.CORNER,
                PieceShape.Kind.CORNER, PieceShape.Kind.CORNER, PieceShape.Kind.EDGE,
                PieceShape.Kind.EDGE, PieceShape.Kind.EDGE, PieceShape.Kind.EDGE,
                PieceShape.Kind.INNER, PieceShape.Kind.INNER};
        PieceLocator locator = new PieceLocator(reference);
        int first = 0;
        for (int i = 0; i < cells.length; i++) {
            double angle = (i * 131 + 25) % 360;
            Mat photo = puzzle.photographPiece(cells[i][0], cells[i][1], angle,
                    TestPictures.table(60, 110, 160), 100 + i);
            Piece piece = PieceSegmenter.segment(photo);
            assertEquals("Teil " + i, kinds[i], piece.shape.kind);
            List<Match> found = locator.locate(piece, null, 3);
            assertStraight(piece, found.get(0));
            int rank = rank(found, cells[i][0], cells[i][1], angle);
            System.out.printf("%s %d: Rang %d, Sicherheit %.2f%n", kinds[i], i, rank,
                    found.get(0).confidence);
            if (rank == 0) {
                first++;
            } else {
                assertTrue("falsch und trotzdem sicher", found.get(0).confidence < 0.9);
            }
            photo.release();
            piece.release();
        }
        // Himmel am oberen Rand ist fast einfarbig; dort darf die Suche unsicher sein.
        assertTrue("nur " + first + " von " + cells.length, first >= 8);
    }

    /** Das Teil wird nie schief eingebaut: seine Kanten liegen parallel zum Bildrand. */
    private static void assertStraight(Piece piece, Match match) {
        double rest = ((match.rotation + piece.shape.axis) % 90 + 90) % 90;
        assertEquals(0, Math.min(rest, 90 - rest), 1e-6);
    }

    @Test
    public void emptyTableHasNoPiece() {
        assertNull(PieceSegmenter.segment(TestPictures.table(95, 95, 95)));
    }

    @Test
    public void alignsProgressPhoto() {
        boolean[][] placed = new boolean[puzzle.rows][puzzle.columns];
        for (int r = 8; r < puzzle.rows; r++) {
            for (int c = 0; c < 14; c++) {
                placed[r][c] = true;
            }
        }
        Mat photo = puzzle.photographProgress(placed, TestPictures.table(60, 110, 160), 3);
        Progress progress = ProgressAnalyzer.analyze(photo, reference);
        assertNotNull(progress);
        assertTrue(filled(progress, 6, 14) > 0.7);
        assertTrue(filled(progress, 11, 17) > 0.7);
        assertTrue(filled(progress, 20, 14) < 0.2);
        assertTrue(filled(progress, 12, 3) < 0.2);

        // Ein Punkt der Vorlage muss im Foto dieselbe Stelle treffen wie beim Fotografieren.
        double[] there = progress.toPhoto(reference.width * 0.3, reference.height * 0.7);
        double[] truth = puzzle.lastPhotoPosition(0.3, 0.7);
        assertEquals(truth[0], there[0], 6);
        assertEquals(truth[1], there[1], 6);
    }

    /** Himmel sieht überall gleich aus; erst Nasen und Löcher der Lücke verraten den Platz. */
    @Test
    public void notchesFindTheGap() {
        int[][] cells = {{4, 2}, {12, 1}, {19, 3}, {8, 4}, {15, 2}, {22, 4}, {6, 12}, {17, 15}};
        boolean[][] placed = new boolean[puzzle.rows][puzzle.columns];
        for (boolean[] row : placed) {
            Arrays.fill(row, true);
        }
        for (int[] cell : cells) {
            placed[cell[1]][cell[0]] = false;
        }
        Mat photo = puzzle.photographProgress(placed, TestPictures.table(60, 110, 160), 6);
        Progress progress = ProgressAnalyzer.analyze(photo, reference);
        assertNotNull(progress);
        PieceLocator locator = new PieceLocator(reference);
        int first = 0;
        for (int i = 0; i < cells.length; i++) {
            double angle = (i * 97 + 20) % 360;
            Mat shot = puzzle.photographPiece(cells[i][0], cells[i][1], angle,
                    TestPictures.table(60, 110, 160), 200 + i);
            Piece piece = PieceSegmenter.segment(shot);
            assertNotNull("Teil " + i + " nicht erkannt", piece);
            List<Match> found = locator.locate(piece, progress, 3);
            int rank = rank(found, cells[i][0], cells[i][1], angle);
            System.out.printf("Lücke %d: Rang %d, passt zu %d Nachbarn, Sicherheit %.2f%n", i,
                    rank, found.get(0).fittingSides, found.get(0).confidence);
            if (rank == 0) {
                first++;
                assertTrue(found.get(0).fittingSides >= 3);
            }
            shot.release();
            piece.release();
        }
        assertTrue("nur " + first + " von " + cells.length, first >= 7);
    }

    /** Neben einem dunklen Teil gehört der Schatten nicht zum Umriss. */
    @Test
    public void leavesShadowOut() {
        SyntheticPuzzle dark = new SyntheticPuzzle(new Mat(800, 1200, CvType.CV_8UC3,
                new Scalar(20, 14, 16)), 12, 8, 3);
        Mat shot = dark.photographPiece(5, 4, 30, TestPictures.table(225, 228, 230), 1);
        Piece piece = PieceSegmenter.segment(shot);
        assertNotNull(piece);
        assertTrue(Core.mean(piece.bgr, piece.mask).val[1] < 40);
    }

    @Test
    public void takesTheMiddleOfManyPieces() {
        Mat photo = puzzle.photographMany(MANY, TestPictures.table(150, 90, 25), 4);
        Piece piece = PieceSegmenter.segment(photo);
        assertNotNull(piece);
        List<Match> matches = new PieceLocator(reference).locate(piece, null, 3);
        assertEquals(0, rank(matches, 5, 13, 185));
    }

    @Test
    public void findsAllPiecesInAPhoto() {
        Mat photo = puzzle.photographMany(MANY, TestPictures.table(150, 90, 25), 4);
        PhotoPieces pieces = PhotoPieces.find(photo);
        // Die rechte Spalte ragt über den Bildrand und fehlt deshalb.
        assertTrue("nur " + pieces.size(), pieces.size() >= 5 && pieces.size() <= 9);
        assertEquals(-1, pieces.at(20, 20));
        PieceLocator locator = new PieceLocator(reference);
        for (int i : new int[]{3, 4}) {
            double x = i % 3 * 700 + 400;
            double y = i / 3 * 700 + 400;
            int index = pieces.at(x, y);
            assertTrue("Teil " + i + " fehlt", index >= 0);
            assertEquals("Teil " + i, 0, rank(locator.locate(pieces.cut(photo, index), null, 3),
                    MANY[i][0], MANY[i][1], 25 + 40 * i));
            assertEquals("Teil " + i + " angetippt", 0,
                    rank(locator.locate(pieces.cutAt(photo, x, y), null, 3),
                            MANY[i][0], MANY[i][1], 25 + 40 * i));
        }
        pieces.release();
    }

    /** Der nachgezeichnete Umriss darf nirgends dem Motiv statt der Kante folgen. */
    @Test
    public void tracesTheExactOutline() {
        Mat photo = puzzle.photographMany(MANY, TestPictures.table(150, 90, 25), 4);
        // Vor diesem Tisch ist die wahre Kante auch ohne Netz gut zu erkennen.
        Mat table = new Mat();
        Core.inRange(photo, new Scalar(105, 60, 5), new Scalar(185, 125, 60), table);
        PhotoPieces pieces = PhotoPieces.find(photo);
        int index = pieces.at(1100, 1100);
        assertTrue(index >= 0);
        List<Point> outline = pieces.outline(index);
        int near = 0;
        for (Point p : outline) {
            Rect around = new Rect((int) p.x - 12, (int) p.y - 12, 25, 25);
            int free = Core.countNonZero(table.submat(around));
            near += free > 0.1 * around.area() && free < 0.9 * around.area() ? 1 : 0;
        }
        assertTrue(near + " von " + outline.size(), near > 0.9 * outline.size());
        pieces.release();
    }

    @Test
    public void findsSmallPiecesOnAWideTable() {
        // Rund 80 Pixel große Teile auf einem großen Tisch.
        findsAllNine(TestPictures.table(150, 90, 25), 630, 7);
    }

    @Test
    public void findsPiecesFromHalfAMeterAwayOnWood() {
        findsAllNine(TestPictures.wood(3), 1300, 7);
    }

    private static void findsAllNine(Mat table, int size, int expected) {
        Mat many = puzzle.photographMany(MANY, TestPictures.table(150, 90, 25), 4);
        Mat photo = new Mat();
        Imgproc.resize(table, photo, new Size(3600, 2700));
        // Nur die Teile kommen auf den Tisch, samt schmalem Schatten.
        Mat far = new Mat();
        Imgproc.resize(many, far, new Size(size, size), 0, 0, Imgproc.INTER_AREA);
        Mat empty = new Mat();
        Core.inRange(far, new Scalar(105, 60, 5), new Scalar(185, 125, 60), empty);
        Mat piece = new Mat();
        Core.bitwise_not(empty, piece);
        Imgproc.medianBlur(piece, piece, 5);
        far.copyTo(photo.submat(new Rect(1500, 1000, size, size)), piece);
        PhotoPieces pieces = PhotoPieces.find(photo);
        assertTrue("nur " + pieces.size(), pieces.size() >= expected && pieces.size() <= 9);
        double middle = size / 2.0;
        int index = pieces.at(1500 + middle, 1000 + middle);
        assertTrue("Teil 4 fehlt", index >= 0);
        assertEquals(0, rank(new PieceLocator(reference).locate(pieces.cut(photo, index), null,
                3), MANY[4][0], MANY[4][1], 185));
        pieces.release();
    }

    @Test
    public void ignoresLoosePiecesInsideTheFrame() {
        boolean[][] laid = new boolean[puzzle.rows][puzzle.columns];
        for (int r = 0; r < puzzle.rows; r++) {
            for (int c = 0; c < puzzle.columns; c++) {
                laid[r][c] = c < 4;
            }
        }
        Mat photo = puzzle.photographProgress(laid, TestPictures.table(95, 95, 95), 5);
        Progress clean = ProgressAnalyzer.analyze(photo, reference);
        assertNotNull(clean);
        // Eine lose Gruppe aus der Blumenwiese liegt im leeren Feld, wo Himmel hingehört.
        double[] from = clean.toPhoto(reference.width * 0.02, reference.height * 0.75);
        double[] to = clean.toPhoto(reference.width * 0.65, reference.height * 0.1);
        int size = photo.cols() / 10;
        photo.submat(new Rect((int) from[0], (int) from[1], size, size)).clone()
                .copyTo(photo.submat(new Rect((int) to[0], (int) to[1], size, size)));
        Progress progress = ProgressAnalyzer.analyze(photo, reference);
        assertNotNull(progress);
        assertTrue(progress.filledAt(0.15, 0.5) > 0.7);
        assertTrue("lose Gruppe zählt als belegt", progress.filledAt(0.69, 0.16) < 0.3);
    }

    @Test
    public void rejectsForeignProgressPhoto() {
        SyntheticPuzzle other = new SyntheticPuzzle(TestPictures.village(1800, 1200, 77), 12, 8, 1);
        boolean[][] all = new boolean[8][12];
        for (boolean[] row : all) {
            Arrays.fill(row, true);
        }
        Mat photo = other.photographProgress(all, TestPictures.table(95, 95, 95), 1);
        assertNull(ProgressAnalyzer.analyze(photo, reference));
    }

    @Test
    public void gridMatchesPieceCount() {
        for (int pieces : new int[]{99, 500, 1000, 1500, 2000, 5000}) {
            int[] grid = Reference.estimateGrid(700, 500, pieces);
            assertEquals(pieces, grid[0] * grid[1], pieces * 0.04);
            assertEquals(1.4, (double) grid[0] / grid[1], 0.25);
        }
    }

    private static double filled(Progress progress, int column, int row) {
        return progress.filledAt((column + 0.5) / puzzle.columns, (row + 0.5) / puzzle.rows);
    }

    private static int rank(List<Match> found, int column, int row, double angle) {
        for (int i = 0; i < found.size(); i++) {
            Match m = found.get(i);
            double turn = Math.abs(((m.rotation + angle) % 360 + 540) % 360 - 180);
            if (Math.hypot(m.x * puzzle.columns - column - 0.5, m.y * puzzle.rows - row - 0.5) < 0.6
                    && turn < 20) {
                return i;
            }
        }
        return -1;
    }
}
