package io.github.pfeiferb72.puzzle;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.graphics.Rect;
import android.net.Uri;
import android.os.SystemClock;
import android.text.Layout;
import android.util.Log;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.TextView;

import androidx.lifecycle.ViewModelProvider;
import androidx.test.core.app.ActivityScenario;
import androidx.test.core.app.ApplicationProvider;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import io.github.pfeiferb72.puzzle.engine.Match;
import io.github.pfeiferb72.puzzle.engine.SyntheticPuzzle;
import io.github.pfeiferb72.puzzle.engine.TestPictures;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Predicate;

/** Spielt den ganzen Ablauf auf dem Gerät durch: Vorlage, Teil, Stand, Zuschnitt. */
@RunWith(AndroidJUnit4.class)
public class AppTest {

    private static final int COLUMN = 18;
    private static final int ROW = 15;
    private static final int ANGLE = 70;

    private final Context context = ApplicationProvider.getApplicationContext();
    private PuzzleStore store;

    @Before
    public void cleanUp() {
        assertTrue(OpenCVLoader.initLocal());
        store = new PuzzleStore(context);
        store.removeProgress();
        File picture = store.picture();
        assertTrue(!picture.exists() || picture.delete());
    }

    @Test
    public void welcomesWithoutPuzzle() throws Exception {
        try (ActivityScenario<MainActivity> app = ActivityScenario.launch(MainActivity.class)) {
            await(app, s -> s.loaded && s.busy == 0, 20);
            app.onActivity(a -> {
                assertEquals(View.VISIBLE, a.findViewById(R.id.welcome).getVisibility());
                assertEquals(View.GONE, a.findViewById(R.id.content).getVisibility());
            });
            checkLayout(app);
            screenshot("1-start");
        }
    }

    @Test
    public void findsPieceAndShowsItInBothPictures() throws Exception {
        SyntheticPuzzle puzzle = new SyntheticPuzzle(TestPictures.village(2400, 1600, 4), 25, 20, 9);
        ImageFiles.saveJpeg(bitmap(puzzle.boxPicture(1800, 2)), store.picture());
        store.setPieces(500);
        File piece = ImageFiles.cameraFile(context, "test-teil");
        ImageFiles.saveJpeg(bitmap(puzzle.photographPiece(COLUMN, ROW, ANGLE,
                TestPictures.table(60, 110, 160), 1)), piece);
        boolean[][] placed = new boolean[puzzle.rows][puzzle.columns];
        for (int r = 8; r < puzzle.rows; r++) {
            for (int c = 0; c < 16; c++) {
                placed[r][c] = true;
            }
        }
        File progress = ImageFiles.cameraFile(context, "test-stand");
        ImageFiles.saveJpeg(bitmap(puzzle.photographProgress(placed,
                TestPictures.table(95, 95, 95), 3)), progress);

        try (ActivityScenario<MainActivity> app = ActivityScenario.launch(MainActivity.class)) {
            await(app, s -> s.picture != null && s.busy == 0, 60);
            screenshot("2-vorlage");

            long start = SystemClock.elapsedRealtime();
            app.onActivity(a -> model(a).findPiece(Uri.fromFile(piece)));
            PuzzleModel.State found = await(app, s -> !s.suggestions.isEmpty() && s.busy == 0, 120);
            Log.i("Puzzle", "Messwert: Suche " + (SystemClock.elapsedRealtime() - start) + " ms");
            assertRightPlace(found, puzzle);
            checkLayout(app);
            screenshot("3-teil-gefunden");

            app.onActivity(a -> {
                // 70° im Uhrzeigersinn gedreht fotografiert: eine Vierteldrehung zurück.
                TextView turn = a.findViewById(R.id.turn);
                assertEquals(a.getString(R.string.turn_left), turn.getText().toString());
                a.findViewById(R.id.suggestion_2).performClick();
                assertEquals(1, model(a).selected);
                TextView title = a.findViewById(R.id.certainty);
                assertEquals(a.getString(R.string.certainty_other), title.getText().toString());
            });

            app.onActivity(a -> model(a).setProgress(Uri.fromFile(progress)));
            PuzzleModel.State aligned = await(app, s -> s.progressPhoto != null && s.busy == 0, 120);
            assertRightPlace(aligned, puzzle);
            assertNotNull(aligned.suggestions.get(0).inProgress);
            assertTrue("gelegt: " + aligned.filledPercent,
                    aligned.filledPercent > 20 && aligned.filledPercent < 60);
            checkLayout(app);
            screenshot("4-im-eigenen-puzzle");

            // Auch im Foto vom Stand lässt sich ein Teil auswählen.
            app.onActivity(a -> a.findViewById(R.id.choose).performClick());
            PuzzleModel.State choice = await(app, s -> s.choosing && s.busy == 0, 60);
            assertEquals(aligned.progressPhoto, choice.piecesPhoto);
            checkLayout(app);
            app.onActivity(a -> a.findViewById(R.id.choose).performClick());
            await(app, s -> !s.choosing && s.busy == 0, 20);

            app.recreate();
            PuzzleModel.State again = await(app, s -> s.busy == 0, 20);
            assertEquals(aligned.suggestions, again.suggestions);
            screenshot("5-nach-neustart-der-ansicht");
        }
    }

    @Test
    public void choosesOneOfManyPieces() throws Exception {
        SyntheticPuzzle puzzle = new SyntheticPuzzle(TestPictures.village(2400, 1600, 4), 25, 20, 9);
        ImageFiles.saveJpeg(bitmap(puzzle.boxPicture(1800, 2)), store.picture());
        store.setPieces(500);
        int[][] cells = {{2, 11}, {5, 11}, {8, 11}, {2, 13}, {5, 13}, {8, 13}, {2, 15}, {5, 15},
                {8, 15}};
        File many = ImageFiles.cameraFile(context, "test-viele");
        ImageFiles.saveJpeg(bitmap(puzzle.photographMany(cells,
                TestPictures.table(150, 90, 25), 4)), many);

        try (ActivityScenario<MainActivity> app = ActivityScenario.launch(MainActivity.class)) {
            await(app, s -> s.picture != null && s.busy == 0, 60);
            app.onActivity(a -> model(a).findPiece(Uri.fromFile(many)));
            PuzzleModel.State choice = await(app, s -> s.choosing && s.busy == 0, 120);
            assertTrue("nur " + choice.choices.size(), choice.choices.size() >= 5);
            checkLayout(app);
            app.onActivity(a -> assertEquals(View.GONE,
                    a.findViewById(R.id.result).getVisibility()));
            screenshot("7-teil-waehlen");

            // In der Mitte des Fotos und der Ansicht liegt Teil 4.
            app.onActivity(a -> tapMiddle(a.findViewById(R.id.puzzle)));
            PuzzleModel.State found = await(app,
                    s -> !s.choosing && !s.suggestions.isEmpty() && s.busy == 0, 120);
            Match best = found.suggestions.get(0).match;
            assertEquals(5.5, best.x * puzzle.columns, 0.6);
            assertEquals(13.5, best.y * puzzle.rows, 0.6);
            checkLayout(app);
            screenshot("8-gewaehltes-teil");

            app.onActivity(a -> {
                TextView other = a.findViewById(R.id.choose);
                assertEquals(a.getString(R.string.choose_piece), other.getText().toString());
                other.performClick();
            });
            await(app, s -> s.choosing && s.busy == 0, 20);
            checkLayout(app);
            app.onActivity(a -> a.getOnBackPressedDispatcher().onBackPressed());
            PuzzleModel.State back = await(app, s -> !s.choosing && s.busy == 0, 20);
            assertEquals(found.suggestions, back.suggestions);
            checkLayout(app);
            app.onActivity(a -> assertEquals(View.VISIBLE,
                    a.findViewById(R.id.result).getVisibility()));
        }
    }

    private static void tapMiddle(View view) {
        long now = SystemClock.uptimeMillis();
        float x = view.getWidth() / 2f;
        float y = view.getHeight() / 2f;
        MotionEvent down = MotionEvent.obtain(now, now, MotionEvent.ACTION_DOWN, x, y, 0);
        MotionEvent up = MotionEvent.obtain(now, now + 40, MotionEvent.ACTION_UP, x, y, 0);
        view.dispatchTouchEvent(down);
        view.dispatchTouchEvent(up);
        down.recycle();
        up.recycle();
    }

    @Test
    public void cropsThePicture() throws Exception {
        File photo = ImageFiles.cameraFile(context, "test-karton");
        ImageFiles.saveJpeg(bitmap(TestPictures.village(1500, 1000, 4)), photo);
        Intent intent = new CropActivity.Contract().createIntent(context,
                new CropActivity.Request(Uri.fromFile(photo), false, 0.1f));
        try (ActivityScenario<CropActivity> app = ActivityScenario.launchActivityForResult(intent)) {
            long end = SystemClock.elapsedRealtime() + 20000;
            AtomicReference<Boolean> ready = new AtomicReference<>(false);
            while (!ready.get() && SystemClock.elapsedRealtime() < end) {
                app.onActivity(a -> ready.set(a.findViewById(R.id.done).isEnabled()));
                SystemClock.sleep(100);
            }
            assertTrue(ready.get());
            checkLayout(app);
            screenshot("6-zuschnitt");
            app.onActivity(a -> a.findViewById(R.id.done).performClick());
            assertEquals(Activity.RESULT_OK, app.getResult().getResultCode());
        }
        Bitmap saved = ImageFiles.load(context, Uri.fromFile(store.picture()), 4000);
        assertEquals(1200, saved.getWidth(), 2);
        assertEquals(800, saved.getHeight(), 2);
        assertFalse(store.progress().exists());
    }

    /** Kein Text abgeschnitten, nichts außerhalb des Bildschirms, Bild groß genug. */
    private static <A extends Activity> void checkLayout(ActivityScenario<A> app) {
        InstrumentationRegistry.getInstrumentation().waitForIdleSync();
        SystemClock.sleep(600);
        app.onActivity(a -> {
            View root = a.findViewById(R.id.root);
            checkTexts(root);
            View puzzle = a.findViewById(R.id.puzzle);
            if (puzzle != null && puzzle.isShown()) {
                int share = 100 * puzzle.getHeight() / root.getHeight();
                Log.i("Puzzle", "Messwert: Bild nimmt " + share + " % der Höhe ein, Bildschirm "
                        + root.getWidth() + "x" + root.getHeight());
                assertTrue("Bild nur " + share + " % hoch", share >= 35);
            }
        });
    }

    private static void checkTexts(View view) {
        if (!view.isShown()) {
            return;
        }
        if (view instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) view;
            for (int i = 0; i < group.getChildCount(); i++) {
                checkTexts(group.getChildAt(i));
            }
        } else if (view instanceof TextView && ((TextView) view).getText().length() > 0) {
            TextView text = (TextView) view;
            Rect visible = new Rect();
            String name = "„" + text.getText() + "“";
            assertTrue(name + " unsichtbar", text.getGlobalVisibleRect(visible));
            assertEquals(name + " seitlich abgeschnitten", text.getWidth(), visible.width());
            assertEquals(name + " unten abgeschnitten", text.getHeight(), visible.height());
            Layout layout = text.getLayout();
            assertNotNull(name, layout);
            assertTrue(name + " passt nicht ins Feld", layout.getHeight() <= text.getHeight());
            assertEquals(name + " gekürzt", 0,
                    layout.getEllipsisCount(layout.getLineCount() - 1));
        }
    }

    private static void assertRightPlace(PuzzleModel.State state, SyntheticPuzzle puzzle) {
        Match best = state.suggestions.get(0).match;
        assertEquals(COLUMN + 0.5, best.x * puzzle.columns, 0.6);
        assertEquals(ROW + 0.5, best.y * puzzle.rows, 0.6);
        assertEquals(360 - ANGLE, best.rotation, 15);
    }

    private static PuzzleModel model(MainActivity activity) {
        return new ViewModelProvider(activity).get(PuzzleModel.class);
    }

    private static PuzzleModel.State await(ActivityScenario<MainActivity> app,
            Predicate<PuzzleModel.State> done, int seconds) {
        long end = SystemClock.elapsedRealtime() + seconds * 1000L;
        AtomicReference<PuzzleModel.State> last = new AtomicReference<>();
        while (SystemClock.elapsedRealtime() < end) {
            app.onActivity(a -> last.set(model(a).state().getValue()));
            if (done.test(last.get())) {
                return last.get();
            }
            SystemClock.sleep(150);
        }
        throw new AssertionError("Nicht fertig nach " + seconds + " s");
    }

    private static Bitmap bitmap(Mat bgr) {
        Mat rgba = new Mat();
        Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA);
        Bitmap bitmap = ImageFiles.toBitmap(rgba);
        rgba.release();
        return bitmap;
    }

    private void screenshot(String name) throws IOException {
        InstrumentationRegistry.getInstrumentation().waitForIdleSync();
        SystemClock.sleep(900);
        Bitmap full = InstrumentationRegistry.getInstrumentation().getUiAutomation()
                .takeScreenshot();
        Matrix half = new Matrix();
        half.setScale(0.6f, 0.6f);
        Bitmap small = Bitmap.createBitmap(full, 0, 0, full.getWidth(), full.getHeight(), half,
                true);
        File dir = new File(context.getFilesDir(), "screenshots");
        assertTrue(dir.isDirectory() || dir.mkdirs());
        try (FileOutputStream out = new FileOutputStream(new File(dir, name + ".jpg"))) {
            small.copy(Bitmap.Config.ARGB_8888, false)
                    .compress(Bitmap.CompressFormat.JPEG, 85, out);
        }
    }
}
