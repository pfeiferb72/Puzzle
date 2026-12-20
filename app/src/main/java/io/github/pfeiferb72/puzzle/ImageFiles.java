package io.github.pfeiferb72.puzzle;

import android.content.ContentResolver;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.net.Uri;

import androidx.core.content.FileProvider;
import androidx.exifinterface.media.ExifInterface;

import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

/** Laden, Speichern und Umwandeln von Bildern. */
final class ImageFiles {

    private ImageFiles() {
    }

    /** Zieldatei für die Kamera-App. Fester Name: Er überlebt, wenn Android die App beendet. */
    static File cameraFile(Context context, String name) {
        File dir = new File(context.getCacheDir(), "camera");
        //noinspection ResultOfMethodCallIgnored
        dir.mkdirs();
        return new File(dir, name + ".jpg");
    }

    static Uri shareable(Context context, File file) {
        return FileProvider.getUriForFile(context, context.getPackageName() + ".files", file);
    }

    /** Lädt ein Bild aufrecht und höchstens {@code maxSize} Pixel lang. */
    static Bitmap load(Context context, Uri uri, int maxSize) throws IOException {
        ContentResolver resolver = context.getContentResolver();
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        try (InputStream in = open(resolver, uri)) {
            BitmapFactory.decodeStream(in, null, options);
        }
        int longest = Math.max(options.outWidth, options.outHeight);
        if (longest <= 0) {
            throw new IOException("Kein lesbares Bild: " + uri);
        }
        options.inJustDecodeBounds = false;
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        options.inSampleSize = 1;
        while (longest / (options.inSampleSize * 2) >= maxSize) {
            options.inSampleSize *= 2;
        }
        Bitmap bitmap;
        try (InputStream in = open(resolver, uri)) {
            bitmap = BitmapFactory.decodeStream(in, null, options);
        }
        if (bitmap == null) {
            throw new IOException("Kein lesbares Bild: " + uri);
        }

        Matrix matrix = new Matrix();
        float scale = Math.min(1f,
                (float) maxSize / Math.max(bitmap.getWidth(), bitmap.getHeight()));
        matrix.postScale(scale, scale);
        try (InputStream in = open(resolver, uri)) {
            ExifInterface exif = new ExifInterface(in);
            if (exif.isFlipped()) {
                matrix.postScale(-1, 1);
            }
            matrix.postRotate(exif.getRotationDegrees());
        } catch (IOException e) {
            // Ohne lesbare Ausrichtung gilt das Bild als aufrecht.
        }
        if (matrix.isIdentity()) {
            return bitmap;
        }
        Bitmap upright = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(),
                matrix, true);
        if (upright != bitmap) {
            bitmap.recycle();
        }
        return upright;
    }

    private static InputStream open(ContentResolver resolver, Uri uri) throws IOException {
        InputStream in;
        try {
            in = resolver.openInputStream(uri);
        } catch (SecurityException e) {
            throw new IOException(e);
        }
        if (in == null) {
            throw new IOException("Nicht lesbar: " + uri);
        }
        return in;
    }

    /** Schreibt über eine Zwischendatei, damit nie ein halbes Bild liegen bleibt. */
    static void saveJpeg(Bitmap bitmap, File target) throws IOException {
        File part = new File(target.getPath() + ".part");
        try (FileOutputStream out = new FileOutputStream(part)) {
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)) {
                throw new IOException("JPEG konnte nicht geschrieben werden");
            }
        }
        if (!part.renameTo(target)) {
            throw new IOException("Umbenennen fehlgeschlagen: " + target);
        }
    }

    static Mat toBgr(Bitmap bitmap) {
        Mat rgba = new Mat();
        Utils.bitmapToMat(bitmap, rgba);
        Mat bgr = new Mat();
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR);
        rgba.release();
        return bgr;
    }

    static Bitmap toBitmap(Mat rgba) {
        Bitmap bitmap = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888);
        Utils.matToBitmap(rgba, bitmap);
        return bitmap;
    }
}
