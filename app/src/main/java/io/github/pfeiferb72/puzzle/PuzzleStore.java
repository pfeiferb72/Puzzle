package io.github.pfeiferb72.puzzle;

import android.content.Context;
import android.content.SharedPreferences;

import java.io.File;

/** Merkt sich Vorlage, Teilezahl und letzten Stand über App-Neustarts hinweg. */
final class PuzzleStore {

    static final int MIN_PIECES = 20;
    static final int MAX_PIECES = 10000;
    static final int DEFAULT_PIECES = 1000;

    private static final String KEY_PIECES = "pieces";

    private final File directory;
    private final SharedPreferences preferences;

    PuzzleStore(Context context) {
        directory = context.getFilesDir();
        preferences = context.getSharedPreferences("puzzle", Context.MODE_PRIVATE);
    }

    File picture() {
        return new File(directory, "vorlage.jpg");
    }

    File progress() {
        return new File(directory, "stand.jpg");
    }

    boolean hasPuzzle() {
        return picture().isFile();
    }

    int pieces() {
        return preferences.getInt(KEY_PIECES, DEFAULT_PIECES);
    }

    void setPieces(int pieces) {
        preferences.edit().putInt(KEY_PIECES, pieces).apply();
    }

    void removeProgress() {
        //noinspection ResultOfMethodCallIgnored
        progress().delete();
    }

    /** Liest eine Teilezahl; 0, wenn sie unbrauchbar ist. */
    static int parsePieces(CharSequence text) {
        try {
            int value = Integer.parseInt(text.toString().trim());
            return value >= MIN_PIECES && value <= MAX_PIECES ? value : 0;
        } catch (NumberFormatException e) {
            return 0;
        }
    }
}
