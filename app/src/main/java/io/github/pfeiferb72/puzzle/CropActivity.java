package io.github.pfeiferb72.puzzle;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.AutoCompleteTextView;
import android.widget.Button;
import android.widget.TextView;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.contract.ActivityResultContract;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.appbar.MaterialToolbar;
import com.google.android.material.snackbar.Snackbar;
import com.google.android.material.textfield.TextInputLayout;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Schneidet entweder das Puzzlebild oder ein einzelnes Teil zu und entzerrt es. */
public final class CropActivity extends AppCompatActivity {

    private static final String EXTRA_URI = "uri";
    private static final String EXTRA_PIECE = "piece";
    private static final String EXTRA_INSET = "inset";
    private static final String KEY_CORNERS = "corners";
    private static final int[] USUAL_COUNTS = {100, 200, 300, 500, 1000, 1500, 2000, 3000, 5000};

    static final class Request {
        final Uri uri;
        final boolean piece;
        final float inset;

        Request(Uri uri, boolean piece, float inset) {
            this.uri = uri;
            this.piece = piece;
            this.inset = inset;
        }
    }

    /** Ergebnis: Das zugeschnittene Bild wurde gespeichert. */
    static final class Contract extends ActivityResultContract<Request, Boolean> {
        @NonNull
        @Override
        public Intent createIntent(@NonNull Context context, Request request) {
            return new Intent(context, CropActivity.class)
                    .putExtra(EXTRA_URI, request.uri.toString())
                    .putExtra(EXTRA_PIECE, request.piece)
                    .putExtra(EXTRA_INSET, request.inset)
                    .setData(request.uri)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        }

        @Override
        public Boolean parseResult(int resultCode, @Nullable Intent intent) {
            return resultCode == Activity.RESULT_OK;
        }
    }

    static File croppedPiece(Context context) {
        return ImageFiles.cameraFile(context, "teil-zuschnitt");
    }

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private boolean piece;
    private Bitmap picture;
    private CropView crop;
    private TextInputLayout countLayout;
    private AutoCompleteTextView count;
    private Button done;

    @Override
    protected void onCreate(@Nullable Bundle saved) {
        EdgeToEdge.enable(this);
        super.onCreate(saved);
        setContentView(R.layout.activity_crop);
        Insets.apply(findViewById(R.id.root));
        piece = getIntent().getBooleanExtra(EXTRA_PIECE, false);
        crop = findViewById(R.id.crop);
        countLayout = findViewById(R.id.count_layout);
        count = findViewById(R.id.count);
        done = findViewById(R.id.done);
        MaterialToolbar toolbar = findViewById(R.id.toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());
        if (piece) {
            toolbar.setTitle(R.string.crop_title_piece);
            ((TextView) findViewById(R.id.hint)).setText(R.string.crop_hint_piece);
            done.setText(R.string.crop_done_piece);
            countLayout.setVisibility(View.GONE);
        } else {
            Integer[] counts = new Integer[USUAL_COUNTS.length];
            for (int i = 0; i < counts.length; i++) {
                counts[i] = USUAL_COUNTS[i];
            }
            count.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_list_item_1, counts));
            if (saved == null) {
                count.setText(String.valueOf(new PuzzleStore(this).pieces()), false);
            }
        }
        done.setEnabled(false);
        done.setOnClickListener(v -> finishCrop());
        loadPicture(saved == null ? null : saved.getFloatArray(KEY_CORNERS));
    }

    @Override
    protected void onSaveInstanceState(@NonNull Bundle out) {
        super.onSaveInstanceState(out);
        if (picture != null) {
            out.putFloatArray(KEY_CORNERS, crop.getCorners());
        }
    }

    private void loadPicture(@Nullable float[] corners) {
        Uri uri = Uri.parse(getIntent().getStringExtra(EXTRA_URI));
        float inset = getIntent().getFloatExtra(EXTRA_INSET, 0);
        worker.execute(() -> {
            try {
                Bitmap bitmap = ImageFiles.load(this, uri, PuzzleModel.PICTURE_SIZE);
                runOnUiThread(() -> {
                    picture = bitmap;
                    crop.setPicture(bitmap, inset);
                    crop.setCorners(corners);
                    done.setEnabled(true);
                });
            } catch (IOException | OutOfMemoryError e) {
                Log.e("Puzzle", "Bild nicht lesbar", e);
                runOnUiThread(() -> show(R.string.error_load));
            }
        });
    }

    private void finishCrop() {
        int pieces = 0;
        if (!piece) {
            pieces = PuzzleStore.parsePieces(count.getText());
            if (pieces == 0) {
                countLayout.setError(getString(R.string.crop_count_error, PuzzleStore.MIN_PIECES,
                        PuzzleStore.MAX_PIECES));
                return;
            }
            countLayout.setError(null);
        }
        if (!crop.isValid()) {
            show(R.string.crop_invalid);
            return;
        }
        done.setEnabled(false);
        float[] corners = crop.getCorners();
        int wanted = pieces;
        worker.execute(() -> {
            try {
                save(corners, wanted);
                runOnUiThread(() -> {
                    setResult(RESULT_OK);
                    finish();
                });
            } catch (IOException | RuntimeException | OutOfMemoryError e) {
                Log.e("Puzzle", "Zuschnitt fehlgeschlagen", e);
                runOnUiThread(() -> {
                    done.setEnabled(true);
                    show(R.string.error_save);
                });
            }
        });
    }

    private void save(float[] corners, int pieces) throws IOException {
        if (!OpenCVLoader.initLocal()) {
            throw new IOException("OpenCV fehlt");
        }
        Bitmap flat = flatten(picture, corners);
        if (piece) {
            ImageFiles.saveJpeg(flat, croppedPiece(this));
        } else {
            PuzzleStore store = new PuzzleStore(this);
            ImageFiles.saveJpeg(flat, store.picture());
            store.removeProgress();
            store.setPieces(pieces);
        }
    }

    /** Zieht das Viereck auf ein Rechteck mit den mittleren Seitenlängen. */
    static Bitmap flatten(Bitmap source, float[] c) {
        double width = (Math.hypot(c[2] - c[0], c[3] - c[1])
                + Math.hypot(c[4] - c[6], c[5] - c[7])) / 2;
        double height = (Math.hypot(c[6] - c[0], c[7] - c[1])
                + Math.hypot(c[4] - c[2], c[5] - c[3])) / 2;
        Size size = new Size(Math.max(16, Math.round(width)), Math.max(16, Math.round(height)));
        MatOfPoint2f from = new MatOfPoint2f(new Point(c[0], c[1]), new Point(c[2], c[3]),
                new Point(c[4], c[5]), new Point(c[6], c[7]));
        MatOfPoint2f to = new MatOfPoint2f(new Point(0, 0), new Point(size.width, 0),
                new Point(size.width, size.height), new Point(0, size.height));
        Mat matrix = Imgproc.getPerspectiveTransform(from, to);
        Mat rgba = new Mat();
        Utils.bitmapToMat(source, rgba);
        Mat flat = new Mat();
        Imgproc.warpPerspective(rgba, flat, matrix, size, Imgproc.INTER_LINEAR);
        rgba.release();
        Bitmap result = ImageFiles.toBitmap(flat);
        flat.release();
        from.release();
        to.release();
        matrix.release();
        return result;
    }

    private void show(int text) {
        Snackbar.make(crop, text, Snackbar.LENGTH_LONG).show();
    }

    @Override
    protected void onDestroy() {
        worker.shutdown();
        super.onDestroy();
    }
}
