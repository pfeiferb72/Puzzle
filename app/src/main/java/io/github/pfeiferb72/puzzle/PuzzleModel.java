package io.github.pfeiferb72.puzzle;

import android.app.Application;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.annotation.StringRes;
import androidx.lifecycle.AndroidViewModel;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import io.github.pfeiferb72.puzzle.engine.Match;
import io.github.pfeiferb72.puzzle.engine.PhotoPieces;
import io.github.pfeiferb72.puzzle.engine.Piece;
import io.github.pfeiferb72.puzzle.engine.PieceLocator;
import io.github.pfeiferb72.puzzle.engine.PieceShape;
import io.github.pfeiferb72.puzzle.engine.Progress;
import io.github.pfeiferb72.puzzle.engine.ProgressAnalyzer;
import io.github.pfeiferb72.puzzle.engine.Reference;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Hält das Puzzle im Speicher und rechnet im Hintergrund.
 *
 * <p>Alle Felder der Erkennung gehören dem Hintergrund-Thread. Die Oberfläche sieht nur
 * unveränderliche {@link State}-Objekte.
 */
public final class PuzzleModel extends AndroidViewModel {

    private static final String TAG = "Puzzle";
    /** So viele Schaltflächen hat die Oberfläche. */
    private static final int MAX_SUGGESTIONS = 3;
    /** Groß genug, dass Teile auch auf einem Foto vom ganzen Tisch noch scharf sind. */
    private static final int PIECE_SIZE = 3600;
    private static final int PROGRESS_SIZE = 2600;
    static final int PICTURE_SIZE = 3600;

    /** Ein Vorschlag, fertig zum Zeichnen. Umrisse: x0, y0, x1, y1, … */
    static final class Suggestion {
        final Match match;
        final float[] inPicture;
        final float[] inProgress;

        Suggestion(Match match, float[] inPicture, float[] inProgress) {
            this.match = match;
            this.inPicture = inPicture;
            this.inProgress = inProgress;
        }
    }

    static final class State {
        boolean loaded;
        Bitmap picture;
        Bitmap progressPhoto;
        int filledPercent;
        Bitmap piece;
        PieceShape.Kind kind = PieceShape.Kind.UNKNOWN;
        /** Letztes Foto mit Teilen und die Umrisse darin: x0, y0, x1, y1, … */
        Bitmap piecesPhoto;
        List<float[]> choices = Collections.emptyList();
        /** Es soll eines der Teile angetippt werden. */
        boolean choosing;
        List<Suggestion> suggestions = Collections.emptyList();
        int columns;
        int rows;
        @StringRes
        int busy;

        State copy() {
            State s = new State();
            s.loaded = loaded;
            s.picture = picture;
            s.progressPhoto = progressPhoto;
            s.filledPercent = filledPercent;
            s.piece = piece;
            s.kind = kind;
            s.piecesPhoto = piecesPhoto;
            s.choices = choices;
            s.choosing = choosing;
            s.suggestions = suggestions;
            s.columns = columns;
            s.rows = rows;
            return s;
        }
    }

    /** Meldung, die genau einmal gezeigt wird. */
    static final class Message {
        @StringRes
        final int text;
        final boolean offerCrop;
        private boolean taken;

        Message(int text, boolean offerCrop) {
            this.text = text;
            this.offerCrop = offerCrop;
        }

        boolean take() {
            boolean first = !taken;
            taken = true;
            return first;
        }
    }

    private interface Work {
        void run() throws IOException;
    }

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final MutableLiveData<State> live = new MutableLiveData<>(new State());
    private final MutableLiveData<Message> messages = new MutableLiveData<>();
    private final PuzzleStore store;

    // Auswahl der Oberfläche; liegt hier, damit sie das Drehen des Handys überlebt.
    List<Suggestion> seen = Collections.emptyList();
    int selected;
    boolean showProgress;

    private State state = new State();
    private Reference reference;
    private Progress progress;
    private Piece piece;
    private PhotoPieces pieces;

    public PuzzleModel(@NonNull Application application) {
        super(application);
        store = new PuzzleStore(application);
        reload();
    }

    LiveData<State> state() {
        return live;
    }

    LiveData<Message> messages() {
        return messages;
    }

    /** Liest Vorlage und Stand neu ein, etwa nach dem Start oder einem neuen Zuschnitt. */
    void reload() {
        submit(R.string.busy_loading, R.string.error_load, () -> {
            if (!OpenCVLoader.initLocal()) {
                throw new IOException("OpenCV fehlt");
            }
            dropPiece();
            dropPiecesPhoto();
            dropProgress();
            reference = null;
            state = new State();
            if (store.hasPuzzle()) {
                Bitmap picture = load(Uri.fromFile(store.picture()), PICTURE_SIZE);
                Mat bgr = ImageFiles.toBgr(picture);
                reference = new Reference(bgr, store.pieces());
                bgr.release();
                state.picture = picture;
                state.columns = reference.columns;
                state.rows = reference.rows;
                state.loaded = true;
                publish(R.string.busy_loading);
                reference.prepare();
                if (store.progress().isFile()) {
                    Bitmap photo = load(Uri.fromFile(store.progress()), PROGRESS_SIZE);
                    if (!align(photo)) {
                        store.removeProgress();
                    }
                }
            }
            state.loaded = true;
        });
    }

    void setPieces(int pieces) {
        store.setPieces(pieces);
        reload();
    }

    void findPiece(Uri uri) {
        submit(R.string.busy_piece, R.string.error_search, () -> {
            if (reference == null) {
                return;
            }
            dropPiece();
            dropPiecesPhoto();
            publish(R.string.busy_piece);
            Bitmap photo = load(uri, PIECE_SIZE);
            Mat bgr = ImageFiles.toBgr(photo);
            try {
                findAll(photo, bgr);
                long start = SystemClock.elapsedRealtime();
                piece = pieces.single(bgr);
                Log.i(TAG, "Messwert: Freistellen " + (SystemClock.elapsedRealtime() - start)
                        + " ms");
            } finally {
                bgr.release();
            }
            if (piece == null) {
                state.choosing = true;
                if (pieces.size() == 0) {
                    messages.postValue(new Message(R.string.error_no_piece, true));
                }
                return;
            }
            locate();
        });
    }

    /** Sucht den Platz des Teils, das an dieser Stelle im letzten Foto liegt (Fotopixel). */
    void choosePiece(float x, float y) {
        submit(R.string.busy_piece, R.string.error_search, () -> {
            if (reference == null || pieces == null || !state.choosing) {
                return;
            }
            Mat bgr = ImageFiles.toBgr(state.piecesPhoto);
            Piece chosen;
            try {
                int index = pieces.at(x, y);
                chosen = index >= 0 ? pieces.cut(bgr, index) : pieces.cutAt(bgr, x, y);
            } finally {
                bgr.release();
            }
            if (chosen == null) {
                messages.postValue(new Message(R.string.error_no_piece_here, false));
                return;
            }
            dropPiece();
            piece = chosen;
            locate();
            state.choosing = false;
        });
    }

    private void findAll(Bitmap photo, Mat bgr) {
        long start = SystemClock.elapsedRealtime();
        pieces = PhotoPieces.find(bgr);
        Log.i(TAG, "Messwert: Teile finden " + (SystemClock.elapsedRealtime() - start) + " ms, "
                + pieces.size() + " Teile");
        state.piecesPhoto = photo;
        state.choices = outlines(pieces);
    }

    /**
     * Zeigt das letzte Foto, um ein Teil darin auszuwählen. Ohne Teilefoto ist es das Foto vom
     * Stand, denn darauf liegen meist auch lose Teile.
     */
    void startChoosing() {
        submit(R.string.busy_pieces, R.string.error_search, () -> {
            if (state.piecesPhoto == null && state.progressPhoto != null) {
                Mat bgr = ImageFiles.toBgr(state.progressPhoto);
                try {
                    findAll(state.progressPhoto, bgr);
                } finally {
                    bgr.release();
                }
            }
            state.choosing = state.piecesPhoto != null;
        });
    }

    void stopChoosing() {
        worker.execute(() -> {
            state.choosing = false;
            publish(0);
        });
    }

    private static List<float[]> outlines(PhotoPieces pieces) {
        List<float[]> result = new ArrayList<>();
        for (int i = 0; i < pieces.size(); i++) {
            List<Point> outline = pieces.outline(i);
            float[] values = new float[2 * outline.size()];
            for (int k = 0; k < outline.size(); k++) {
                values[2 * k] = (float) outline.get(k).x;
                values[2 * k + 1] = (float) outline.get(k).y;
            }
            result.add(values);
        }
        return result;
    }

    void setProgress(Uri uri) {
        submit(R.string.busy_progress, R.string.error_load, () -> {
            if (reference == null) {
                return;
            }
            Bitmap photo = load(uri, PROGRESS_SIZE);
            if (!align(photo)) {
                messages.postValue(new Message(R.string.error_no_progress, false));
                return;
            }
            // Ausgewählt wird immer im neuesten Foto.
            dropPiecesPhoto();
            ImageFiles.saveJpeg(photo, store.progress());
            if (piece != null) {
                locate();
            }
        });
    }

    void removeProgress() {
        submit(R.string.busy_progress, R.string.error_load, () -> {
            store.removeProgress();
            if (state.piecesPhoto == state.progressPhoto) {
                dropPiecesPhoto();
            }
            dropProgress();
            if (piece != null) {
                locate();
            }
        });
    }

    /** Behält bei Misserfolg den alten Stand. */
    private boolean align(Bitmap photo) {
        Mat bgr = ImageFiles.toBgr(photo);
        long start = SystemClock.elapsedRealtime();
        Progress found = ProgressAnalyzer.analyze(bgr, reference);
        Log.i(TAG, "Messwert: Stand auswerten " + (SystemClock.elapsedRealtime() - start) + " ms");
        bgr.release();
        if (found == null) {
            return false;
        }
        dropProgress();
        progress = found;
        state.progressPhoto = photo;
        state.filledPercent = (int) Math.round(found.filledShare * 100);
        return true;
    }

    private void locate() {
        long start = SystemClock.elapsedRealtime();
        PieceLocator locator = new PieceLocator(reference);
        List<Match> matches = locator.locate(piece, progress, MAX_SUGGESTIONS);
        Log.i(TAG, "Messwert: Platzsuche " + (SystemClock.elapsedRealtime() - start) + " ms ("
                + locator.timings() + ")");
        List<Suggestion> suggestions = new ArrayList<>();
        for (Match match : matches) {
            int n = piece.outline.size();
            float[] inPicture = new float[2 * n];
            float[] inProgress = progress == null ? null : new float[2 * n];
            for (int i = 0; i < n; i++) {
                double[] p = match.toReference(piece, reference, piece.outline.get(i).x,
                        piece.outline.get(i).y);
                inPicture[2 * i] = (float) p[0];
                inPicture[2 * i + 1] = (float) p[1];
                if (inProgress != null) {
                    double[] q = progress.toPhoto(p[0], p[1]);
                    inProgress[2 * i] = (float) q[0];
                    inProgress[2 * i + 1] = (float) q[1];
                }
            }
            suggestions.add(new Suggestion(match, inPicture, inProgress));
        }
        state.suggestions = suggestions;
        state.piece = cutOut(piece);
        state.kind = piece.shape.kind;
    }

    private static Bitmap cutOut(Piece piece) {
        Mat rgba = new Mat();
        Imgproc.cvtColor(piece.bgr, rgba, Imgproc.COLOR_BGR2RGBA);
        Core.insertChannel(piece.mask, rgba, 3);
        Mat small = new Mat();
        double scale = Math.min(1, 320.0 / Math.max(rgba.cols(), rgba.rows()));
        Imgproc.resize(rgba, small, new Size(), scale, scale, Imgproc.INTER_AREA);
        Bitmap bitmap = Bitmap.createBitmap(small.cols(), small.rows(), Bitmap.Config.ARGB_8888);
        // Android erwartet die Farben mit der Deckkraft multipliziert.
        Utils.matToBitmap(small, bitmap, true);
        rgba.release();
        small.release();
        return bitmap;
    }

    private Bitmap load(Uri uri, int size) throws IOException {
        return ImageFiles.load(getApplication(), uri, size);
    }

    private void dropPiece() {
        if (piece != null) {
            piece.release();
            piece = null;
        }
        state.piece = null;
        state.kind = PieceShape.Kind.UNKNOWN;
        state.suggestions = Collections.emptyList();
    }

    private void dropPiecesPhoto() {
        if (pieces != null) {
            pieces.release();
            pieces = null;
        }
        state.piecesPhoto = null;
        state.choices = Collections.emptyList();
        state.choosing = false;
    }

    private void dropProgress() {
        if (progress != null) {
            progress.release();
            progress = null;
        }
        state.progressPhoto = null;
        state.filledPercent = 0;
    }

    private void submit(@StringRes int busy, @StringRes int failure, Work work) {
        worker.execute(() -> {
            publish(busy);
            try {
                work.run();
            } catch (IOException | RuntimeException | OutOfMemoryError e) {
                Log.e(TAG, "Verarbeitung fehlgeschlagen", e);
                messages.postValue(new Message(failure, false));
            }
            publish(0);
        });
    }

    private void publish(@StringRes int busy) {
        State snapshot = state.copy();
        snapshot.busy = busy;
        live.postValue(snapshot);
    }

    @Override
    protected void onCleared() {
        worker.execute(() -> {
            dropPiece();
            dropPiecesPhoto();
            dropProgress();
        });
        worker.shutdown();
    }
}
