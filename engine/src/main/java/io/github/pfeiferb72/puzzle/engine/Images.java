package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.List;

/** Kleine Bildhilfen, die mehrere Schritte brauchen. */
final class Images {

    private Images() {
    }

    /** Verkleinert so, dass die längere Seite höchstens {@code max} misst; vergrößert nie. */
    static Mat limitSize(Mat src, int max) {
        int longest = Math.max(src.cols(), src.rows());
        if (longest <= max) {
            return src.clone();
        }
        return scale(src, (double) max / longest);
    }

    static Mat scale(Mat src, double factor) {
        Mat dst = new Mat();
        Size size = new Size(Math.max(1, Math.round(src.cols() * factor)),
                Math.max(1, Math.round(src.rows() * factor)));
        Imgproc.resize(src, dst, size, 0, 0,
                factor < 1 ? Imgproc.INTER_AREA : Imgproc.INTER_LINEAR);
        return dst;
    }

    static Mat toLabFloat(Mat bgr) {
        Mat lab = new Mat();
        Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab);
        lab.convertTo(lab, CvType.CV_32FC3);
        return lab;
    }

    /** Farbabstand jedes Pixels zu einer festen Farbe; Helligkeit mit eigenem Gewicht. */
    static Mat colorDistance(Mat lab, double[] color, double lightnessWeight) {
        Mat diff = new Mat();
        Core.subtract(lab, new Scalar(color[0], color[1], color[2]), diff);
        Core.multiply(diff, new Scalar(lightnessWeight, 1, 1), diff);
        Core.multiply(diff, diff, diff);
        Mat sum = sumChannels(diff);
        Core.sqrt(sum, sum);
        diff.release();
        return sum;
    }

    static Mat sumChannels(Mat src) {
        List<Mat> channels = new ArrayList<>();
        Core.split(src, channels);
        Mat sum = channels.get(0);
        for (int i = 1; i < channels.size(); i++) {
            Core.add(sum, channels.get(i), sum);
            channels.get(i).release();
        }
        return sum;
    }
}
