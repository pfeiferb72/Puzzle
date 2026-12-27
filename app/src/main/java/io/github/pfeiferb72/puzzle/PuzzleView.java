package io.github.pfeiferb72.puzzle;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.content.ContextCompat;
import androidx.interpolator.view.animation.FastOutSlowInInterpolator;

import java.util.ArrayList;
import java.util.List;

/** Zoombares Bild; markierte Plätze leuchten, der Rest wird abgedunkelt. */
public final class PuzzleView extends View {

    private static final float MAX_ZOOM = 12f;
    /** So viel Platz bekommt ein Teil nach dem Heranfahren, als Anteil der Ansicht. */
    private static final float FOCUS_SHARE = 0.2f;
    /** Kleinere Teile (dp) bekommen zusätzlich einen Ring. */
    private static final float SMALL_PIECE = 32;

    private final Paint bitmapPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Paint shadePaint = new Paint();
    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint casingPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density = getResources().getDisplayMetrics().density;

    /** Bildpixel -> Ansicht. */
    private final Matrix matrix = new Matrix();
    private final RectF bounds = new RectF();
    private final List<Path> markers = new ArrayList<>();
    private final Path drawn = new Path();
    private final Path shade = new Path();
    private final float[] values = new float[9];

    private final ScaleGestureDetector scaleDetector;
    private final GestureDetector gestureDetector;

    /** Meldet Antippen in Bildpixeln. */
    interface OnPick {
        void picked(float x, float y);
    }

    private Bitmap bitmap;
    /** Alle Umrisse stehen gleichberechtigt zur Wahl, keiner ist hervorgehoben. */
    private boolean choosing;
    private OnPick onPick;
    private int selected;
    private ValueAnimator animator;

    public PuzzleView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        int marker = ContextCompat.getColor(context, R.color.marker);
        shadePaint.setColor(Color.argb(150, 0, 0, 0));
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeJoin(Paint.Join.ROUND);
        linePaint.setColor(marker);
        casingPaint.setStyle(Paint.Style.STROKE);
        casingPaint.setStrokeJoin(Paint.Join.ROUND);
        casingPaint.setColor(Color.BLACK);

        scaleDetector = new ScaleGestureDetector(context,
                new ScaleGestureDetector.SimpleOnScaleGestureListener() {
                    @Override
                    public boolean onScale(@NonNull ScaleGestureDetector detector) {
                        zoomBy(detector.getScaleFactor(), detector.getFocusX(),
                                detector.getFocusY());
                        return true;
                    }
                });
        gestureDetector = new GestureDetector(context,
                new GestureDetector.SimpleOnGestureListener() {
                    @Override
                    public boolean onDown(@NonNull MotionEvent e) {
                        stopAnimation();
                        return true;
                    }

                    @Override
                    public boolean onScroll(@Nullable MotionEvent start, @NonNull MotionEvent now,
                            float dx, float dy) {
                        matrix.postTranslate(-dx, -dy);
                        keepInside(matrix);
                        invalidate();
                        return true;
                    }

                    @Override
                    public boolean onDoubleTap(@NonNull MotionEvent e) {
                        if (scaleOf(matrix) > fitScale() * 1.2f) {
                            animateTo(fitMatrix());
                        } else {
                            Matrix target = new Matrix(matrix);
                            target.postScale(3, 3, e.getX(), e.getY());
                            keepInside(target);
                            animateTo(target);
                        }
                        return true;
                    }

                    @Override
                    public boolean onSingleTapConfirmed(@NonNull MotionEvent e) {
                        pick(e.getX(), e.getY());
                        return performClick();
                    }
                });
    }

    /** Zeigt ein Bild. Ein anderes Bild setzt den Zoom zurück. */
    void setPicture(@Nullable Bitmap next) {
        if (next == bitmap) {
            return;
        }
        bitmap = next;
        markers.clear();
        stopAnimation();
        resetZoom();
    }

    void setOnPick(OnPick listener) {
        onPick = listener;
    }

    private void pick(float x, float y) {
        Matrix back = new Matrix();
        if (!choosing || onPick == null || bitmap == null || !matrix.invert(back)) {
            return;
        }
        float[] at = {x, y};
        back.mapPoints(at);
        if (at[0] >= 0 && at[1] >= 0 && at[0] < bitmap.getWidth() && at[1] < bitmap.getHeight()) {
            onPick.picked(at[0], at[1]);
        }
    }

    /** Umrisse zum Antippen. */
    void setChoices(List<float[]> outlines) {
        setMarkers(outlines, 0);
        choosing = true;
    }

    /** @param outlines je Vorschlag x0, y0, x1, y1, … in Bildpixeln */
    void setMarkers(List<float[]> outlines, int selectedIndex) {
        choosing = false;
        markers.clear();
        for (float[] outline : outlines) {
            Path path = new Path();
            path.moveTo(outline[0], outline[1]);
            for (int i = 2; i + 1 < outline.length; i += 2) {
                path.lineTo(outline[i], outline[i + 1]);
            }
            path.close();
            markers.add(path);
        }
        selected = selectedIndex;
        invalidate();
    }

    /** Fährt an den gewählten Platz heran, lässt aber genug Umgebung zur Orientierung. */
    void focusSelected() {
        if (selected >= markers.size() || bitmap == null || getWidth() == 0) {
            return;
        }
        RectF box = new RectF();
        markers.get(selected).computeBounds(box, true);
        float target = Math.min(getWidth(), getHeight()) * FOCUS_SHARE
                / Math.max(1, Math.max(box.width(), box.height()));
        float scale = Math.max(fitScale(), Math.min(target, fitScale() * MAX_ZOOM));
        Matrix next = new Matrix();
        next.setScale(scale, scale);
        next.postTranslate(getWidth() / 2f - box.centerX() * scale,
                getHeight() / 2f - box.centerY() * scale);
        keepInside(next);
        animateTo(next);
    }

    void showAll() {
        if (bitmap != null && getWidth() > 0) {
            animateTo(fitMatrix());
        }
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        super.onSizeChanged(w, h, oldW, oldH);
        if (oldW == 0 || oldH == 0 || markers.isEmpty()) {
            resetZoom();
        } else {
            matrix.postTranslate((w - oldW) / 2f, (h - oldH) / 2f);
            keepInside(matrix);
        }
    }

    private void resetZoom() {
        matrix.set(fitMatrix());
        invalidate();
    }

    private float fitScale() {
        if (bitmap == null || getWidth() == 0 || getHeight() == 0) {
            return 1;
        }
        float margin = 16 * density;
        return Math.max(0.001f, Math.min((getWidth() - margin) / bitmap.getWidth(),
                (getHeight() - margin) / bitmap.getHeight()));
    }

    private Matrix fitMatrix() {
        Matrix m = new Matrix();
        if (bitmap != null) {
            float scale = fitScale();
            m.setScale(scale, scale);
            m.postTranslate((getWidth() - bitmap.getWidth() * scale) / 2,
                    (getHeight() - bitmap.getHeight() * scale) / 2);
        }
        return m;
    }

    private float scaleOf(Matrix m) {
        m.getValues(values);
        return values[Matrix.MSCALE_X];
    }

    private void zoomBy(float factor, float x, float y) {
        if (bitmap == null) {
            return;
        }
        stopAnimation();
        float now = scaleOf(matrix);
        float next = Math.max(fitScale(), Math.min(now * factor, fitScale() * MAX_ZOOM));
        matrix.postScale(next / now, next / now, x, y);
        keepInside(matrix);
        invalidate();
    }

    /** Kein Leerraum am Rand, solange das Bild größer ist als die Ansicht. */
    private void keepInside(Matrix m) {
        if (bitmap == null) {
            return;
        }
        bounds.set(0, 0, bitmap.getWidth(), bitmap.getHeight());
        m.mapRect(bounds);
        m.postTranslate(correction(bounds.left, bounds.right, getWidth()),
                correction(bounds.top, bounds.bottom, getHeight()));
    }

    private static float correction(float low, float high, float size) {
        if (high - low <= size) {
            return (size - low - high) / 2;
        }
        if (low > 0) {
            return -low;
        }
        return high < size ? size - high : 0;
    }

    private void animateTo(Matrix target) {
        stopAnimation();
        if (!ValueAnimator.areAnimatorsEnabled()) {
            matrix.set(target);
            invalidate();
            return;
        }
        float[] from = new float[9];
        float[] to = new float[9];
        matrix.getValues(from);
        target.getValues(to);
        animator = ValueAnimator.ofFloat(0, 1).setDuration(450);
        animator.setInterpolator(new FastOutSlowInInterpolator());
        animator.addUpdateListener(a -> {
            float t = (float) a.getAnimatedValue();
            float[] now = new float[9];
            for (int i = 0; i < 9; i++) {
                now[i] = from[i] + (to[i] - from[i]) * t;
            }
            matrix.setValues(now);
            invalidate();
        });
        animator.start();
    }

    private void stopAnimation() {
        if (animator != null) {
            animator.cancel();
            animator = null;
        }
    }

    @Override
    protected void onDetachedFromWindow() {
        stopAnimation();
        super.onDetachedFromWindow();
    }

    @Override
    protected void onDraw(@NonNull Canvas canvas) {
        super.onDraw(canvas);
        if (bitmap == null) {
            return;
        }
        canvas.drawBitmap(bitmap, matrix, bitmapPaint);
        if (choosing) {
            for (Path marker : markers) {
                drawMarker(canvas, marker, 2.5f * density);
            }
            return;
        }
        if (selected >= markers.size()) {
            return;
        }

        bounds.set(0, 0, bitmap.getWidth(), bitmap.getHeight());
        matrix.mapRect(bounds);
        shade.reset();
        shade.setFillType(Path.FillType.EVEN_ODD);
        shade.addRect(bounds, Path.Direction.CW);
        markers.get(selected).transform(matrix, drawn);
        shade.addPath(drawn);
        canvas.drawPath(shade, shadePaint);

        for (int i = 0; i < markers.size(); i++) {
            if (i != selected) {
                drawMarker(canvas, markers.get(i), 1.5f * density);
            }
        }
        drawMarker(canvas, markers.get(selected), 4 * density);
        drawn.computeBounds(bounds, true);
        float size = Math.max(bounds.width(), bounds.height());
        if (size < SMALL_PIECE * density) {
            // Herausgezoomt ist der Umriss winzig; ein Ring zeigt, wo er liegt.
            float radius = Math.max(size, 0.6f * SMALL_PIECE * density);
            setLineWidth(2.5f * density);
            canvas.drawCircle(bounds.centerX(), bounds.centerY(), radius, casingPaint);
            canvas.drawCircle(bounds.centerX(), bounds.centerY(), radius, linePaint);
        }
    }

    /** Bei kleinen Teilen wird die Linie dünner, sonst läuft der Umriss zu. */
    private void drawMarker(Canvas canvas, Path marker, float width) {
        marker.transform(matrix, drawn);
        drawn.computeBounds(bounds, true);
        float size = Math.max(bounds.width(), bounds.height());
        setLineWidth(Math.min(width, 0.04f * size));
        canvas.drawPath(drawn, casingPaint);
        canvas.drawPath(drawn, linePaint);
    }

    private void setLineWidth(float width) {
        linePaint.setStrokeWidth(width);
        casingPaint.setStrokeWidth(width + Math.min(3 * density, width));
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (bitmap == null) {
            return super.onTouchEvent(event);
        }
        scaleDetector.onTouchEvent(event);
        if (!scaleDetector.isInProgress()) {
            gestureDetector.onTouchEvent(event);
        }
        return true;
    }

    @Override
    public boolean performClick() {
        return super.performClick();
    }
}
