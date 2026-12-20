package io.github.pfeiferb72.puzzle;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.content.ContextCompat;

/** Bild mit vier verschiebbaren Ecken und Lupe unter dem Finger. */
public final class CropView extends View {

    private static final float LUPE_ZOOM = 2.5f;

    private final Paint bitmapPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Paint shadePaint = new Paint();
    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint casingPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint handlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density = getResources().getDisplayMetrics().density;

    private final Matrix toView = new Matrix();
    private final Matrix toBitmap = new Matrix();
    private final Matrix lupe = new Matrix();
    private final Path quad = new Path();
    private final Path shade = new Path();
    private final Path circle = new Path();
    private final RectF box = new RectF();

    private Bitmap bitmap;
    /** Ecken in Bildpixeln: links oben, rechts oben, rechts unten, links unten. */
    private float[] corners = new float[8];
    private int dragged = -1;
    private float offsetX;
    private float offsetY;

    public CropView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        shadePaint.setColor(Color.argb(140, 0, 0, 0));
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(2 * density);
        linePaint.setColor(ContextCompat.getColor(context, R.color.marker));
        casingPaint.setStyle(Paint.Style.STROKE);
        casingPaint.setStrokeWidth(4 * density);
        casingPaint.setColor(Color.BLACK);
        handlePaint.setColor(ContextCompat.getColor(context, R.color.marker));
    }

    /** @param inset Abstand der Ecken vom Bildrand, als Anteil der Seitenlänge */
    void setPicture(Bitmap picture, float inset) {
        bitmap = picture;
        float x = picture.getWidth() * inset;
        float y = picture.getHeight() * inset;
        float right = picture.getWidth() - x;
        float bottom = picture.getHeight() - y;
        corners = new float[]{x, y, right, y, right, bottom, x, bottom};
        layoutPicture();
    }

    float[] getCorners() {
        return corners.clone();
    }

    void setCorners(float[] next) {
        if (next != null && next.length == 8) {
            corners = next.clone();
            invalidate();
        }
    }

    /** Konvex und nicht winzig? */
    boolean isValid() {
        if (bitmap == null) {
            return false;
        }
        double area = 0;
        for (int i = 0; i < 4; i++) {
            float ax = corners[2 * i];
            float ay = corners[2 * i + 1];
            float bx = corners[(2 * i + 2) % 8];
            float by = corners[(2 * i + 3) % 8];
            float cx = corners[(2 * i + 4) % 8];
            float cy = corners[(2 * i + 5) % 8];
            if ((bx - ax) * (cy - by) - (by - ay) * (cx - bx) <= 0) {
                return false;
            }
            area += (ax * by - bx * ay) / 2;
        }
        return area > 0.002 * bitmap.getWidth() * bitmap.getHeight();
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        super.onSizeChanged(w, h, oldW, oldH);
        layoutPicture();
    }

    private void layoutPicture() {
        if (bitmap == null || getWidth() == 0 || getHeight() == 0) {
            return;
        }
        float margin = 24 * density;
        float scale = Math.max(0.001f, Math.min((getWidth() - 2 * margin) / bitmap.getWidth(),
                (getHeight() - 2 * margin) / bitmap.getHeight()));
        toView.setScale(scale, scale);
        toView.postTranslate((getWidth() - bitmap.getWidth() * scale) / 2,
                (getHeight() - bitmap.getHeight() * scale) / 2);
        toView.invert(toBitmap);
        invalidate();
    }

    @Override
    protected void onDraw(@NonNull Canvas canvas) {
        super.onDraw(canvas);
        if (bitmap == null) {
            return;
        }
        canvas.drawBitmap(bitmap, toView, bitmapPaint);
        float[] p = corners.clone();
        toView.mapPoints(p);
        quad.reset();
        quad.moveTo(p[0], p[1]);
        quad.lineTo(p[2], p[3]);
        quad.lineTo(p[4], p[5]);
        quad.lineTo(p[6], p[7]);
        quad.close();

        box.set(0, 0, bitmap.getWidth(), bitmap.getHeight());
        toView.mapRect(box);
        shade.reset();
        shade.setFillType(Path.FillType.EVEN_ODD);
        shade.addRect(box, Path.Direction.CW);
        shade.addPath(quad);
        canvas.drawPath(shade, shadePaint);
        canvas.drawPath(quad, casingPaint);
        canvas.drawPath(quad, linePaint);
        for (int i = 0; i < 4; i++) {
            if (i != dragged) {
                canvas.drawCircle(p[2 * i], p[2 * i + 1], 11 * density, casingPaint);
                canvas.drawCircle(p[2 * i], p[2 * i + 1], 11 * density, handlePaint);
            }
        }
        if (dragged >= 0) {
            drawLupe(canvas, p[2 * dragged], p[2 * dragged + 1]);
        }
    }

    private void drawLupe(Canvas canvas, float x, float y) {
        float radius = 60 * density;
        float margin = radius + 8 * density;
        float cx = x < getWidth() / 2f ? getWidth() - margin : margin;
        float cy = margin;
        circle.reset();
        circle.addCircle(cx, cy, radius, Path.Direction.CW);
        canvas.save();
        canvas.clipPath(circle);
        canvas.drawColor(Color.DKGRAY);
        lupe.set(toView);
        lupe.postScale(LUPE_ZOOM, LUPE_ZOOM, x, y);
        lupe.postTranslate(cx - x, cy - y);
        canvas.drawBitmap(bitmap, lupe, bitmapPaint);
        canvas.translate(cx - x, cy - y);
        canvas.scale(LUPE_ZOOM, LUPE_ZOOM, x, y);
        canvas.drawPath(quad, linePaint);
        canvas.restore();
        canvas.drawPath(circle, casingPaint);
        canvas.drawPath(circle, linePaint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (bitmap == null) {
            return false;
        }
        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                dragged = nearestCorner(event.getX(), event.getY());
                if (dragged < 0) {
                    return false;
                }
                getParent().requestDisallowInterceptTouchEvent(true);
                invalidate();
                return true;
            case MotionEvent.ACTION_MOVE:
                if (dragged >= 0) {
                    float[] p = {event.getX() + offsetX, event.getY() + offsetY};
                    toBitmap.mapPoints(p);
                    corners[2 * dragged] = Math.max(0, Math.min(bitmap.getWidth(), p[0]));
                    corners[2 * dragged + 1] = Math.max(0, Math.min(bitmap.getHeight(), p[1]));
                    invalidate();
                }
                return true;
            case MotionEvent.ACTION_UP:
                performClick();
                dragged = -1;
                invalidate();
                return true;
            case MotionEvent.ACTION_CANCEL:
                dragged = -1;
                invalidate();
                return true;
            default:
                return true;
        }
    }

    private int nearestCorner(float x, float y) {
        float[] p = corners.clone();
        toView.mapPoints(p);
        int best = -1;
        double bestDistance = 64 * density;
        for (int i = 0; i < 4; i++) {
            double d = Math.hypot(p[2 * i] - x, p[2 * i + 1] - y);
            if (d < bestDistance) {
                bestDistance = d;
                best = i;
                offsetX = p[2 * i] - x;
                offsetY = p[2 * i + 1] - y;
            }
        }
        return best;
    }

    @Override
    public boolean performClick() {
        return super.performClick();
    }
}
