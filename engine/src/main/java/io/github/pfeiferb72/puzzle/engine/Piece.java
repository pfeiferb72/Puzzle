package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;

import java.util.List;

/** Ein freigestelltes Puzzleteil: eng zugeschnittenes Bild plus Maske. */
public final class Piece {

    /** Ausschnitt des Fotos, BGR, 8 Bit. */
    public final Mat bgr;

    /** 255 auf dem Teil, 0 im Hintergrund; gleiche Größe wie {@link #bgr}. */
    public final Mat mask;

    /** Umriss in Koordinaten von {@link #bgr}. */
    public final List<Point> outline;

    /** Fläche des Teils in Pixeln von {@link #bgr}. */
    public final double area;

    /** Wo es im Foto liegt (Fotopixel), falls bekannt; sonst {@code null}. */
    Rect place;

    /** Achsen und Art: Innen-, Rand- oder Eckteil. */
    public final PieceShape shape;

    Piece(Mat bgr, Mat mask, List<Point> outline, double area) {
        this.bgr = bgr;
        this.mask = mask;
        this.outline = outline;
        this.area = area;
        this.shape = PieceShape.of(outline, area);
    }

    /** Mittelpunkt des Ausschnitts; um diesen Punkt wird gedreht. */
    public Point center() {
        return new Point((bgr.cols() - 1) / 2.0, (bgr.rows() - 1) / 2.0);
    }

    public void release() {
        bgr.release();
        mask.release();
    }
}
