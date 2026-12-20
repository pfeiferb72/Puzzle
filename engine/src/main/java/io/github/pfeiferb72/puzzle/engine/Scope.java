package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Mat;

import java.util.ArrayList;
import java.util.List;

/**
 * Gibt Zwischenbilder am Blockende frei. Der Garbage Collector kennt die Größe der nativen
 * Speicherblöcke nicht und käme auf dem Handy zu spät.
 */
final class Scope implements AutoCloseable {

    private final List<Mat> mats = new ArrayList<>();

    Mat mat() {
        return add(new Mat());
    }

    <T extends Mat> T add(T mat) {
        mats.add(mat);
        return mat;
    }

    @Override
    public void close() {
        for (Mat mat : mats) {
            mat.release();
        }
    }
}
