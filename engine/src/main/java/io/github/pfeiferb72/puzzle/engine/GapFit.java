package io.github.pfeiferb72.puzzle.engine;

import org.opencv.core.Point;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Vergleicht Nasen und Löcher eines Teils mit den Lücken im bisherigen Puzzle.
 *
 * <p>Knapp innerhalb des Umrisses muss der Tisch zu sehen sein. Knapp außerhalb liegt je Seite
 * entweder durchgehend ein Nachbarteil oder nichts. Eine Seite mit Nachbar, bei der beides genau
 * am Umriss wechselt, spricht für den Platz; eine Nase, die auf ein Nachbarteil träfe, dagegen.
 */
final class GapFit {

    /** Höchster Zuschlag, wenn alle vier Seiten passen. */
    private static final double FITTING = 0.3;

    /** Höchster Abzug, wenn dort schon etwas liegt; das wiegt schwerer als eine zufällige Passung. */
    private static final double BLOCKED = 0.8;

    private static final int POINTS = 96;
    /** Abstand der Prüfpunkte vom Umriss, als Anteil der Teilseite. */
    private static final double OFFSET = 0.06;
    /** Ab dieser Übereinstimmung spricht eine Seite für den Platz. */
    private static final double NEUTRAL = 0.6;
    private static final int SCAN_FIRST = 250;
    private static final int SCAN_KEEP = 60;

    private final GapMap map;
    private final Reference reference;
    /** Punkte relativ zur Mitte, in mittleren Teilseiten: innen x, y, außen x, y. */
    private final double[] points = new double[4 * POINTS];
    private final int[] side = new int[POINTS];
    /** Größe, bei der das Viereck des Teils genau eine Zelle füllt. */
    final double scale;

    GapFit(Piece piece, GapMap map, Reference reference) {
        this.map = map;
        this.reference = reference;
        List<Point> outline = piece.outline;
        int n = outline.size();
        double unit = Math.sqrt(piece.area);
        scale = unit / piece.shape.body;
        double[] length = new double[n + 1];
        double cx = 0;
        double cy = 0;
        double area = 0;
        for (int i = 0; i < n; i++) {
            Point a = outline.get(i);
            Point b = outline.get((i + 1) % n);
            length[i + 1] = length[i] + Math.hypot(b.x - a.x, b.y - a.y);
            double cross = a.x * b.y - b.x * a.y;
            area += cross / 2;
            cx += (a.x + b.x) * cross / 6;
            cy += (a.y + b.y) * cross / 6;
        }
        cx /= area;
        cy /= area;
        double direction = Math.signum(area);
        Point center = piece.center();
        double axis = Math.toRadians(piece.shape.axis);
        double reach = length[n] * 0.012;
        for (int k = 0; k < POINTS; k++) {
            double at = (k + 0.5) / POINTS * length[n];
            Point p = along(outline, length, at);
            Point before = along(outline, length, at - reach);
            Point after = along(outline, length, at + reach);
            double tx = after.x - before.x;
            double ty = after.y - before.y;
            double norm = Math.max(1e-6, Math.hypot(tx, ty));
            // Außennormale; y zeigt im Bild nach unten.
            double nx = direction * ty / norm;
            double ny = -direction * tx / norm;
            double px = (p.x - center.x) / unit;
            double py = (p.y - center.y) / unit;
            points[4 * k] = px - OFFSET * nx;
            points[4 * k + 1] = py - OFFSET * ny;
            points[4 * k + 2] = px + OFFSET * nx;
            points[4 * k + 3] = py + OFFSET * ny;
            double angle = Math.atan2(p.y - cy, p.x - cx) - axis;
            side[k] = (int) ((Math.round(angle / (Math.PI / 2)) % 4 + 4) % 4);
        }
    }

    private static Point along(List<Point> outline, double[] length, double at) {
        int n = outline.size();
        double total = length[n];
        at = (at % total + total) % total;
        int i = java.util.Arrays.binarySearch(length, at);
        if (i < 0) {
            i = -i - 2;
        }
        i = Math.min(i, n - 1);
        Point a = outline.get(i);
        Point b = outline.get((i + 1) % n);
        double span = length[i + 1] - length[i];
        double t = span < 1e-9 ? 0 : (at - length[i]) / span;
        return new Point(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
    }

    /** Ergebnis an einer Stelle. */
    static final class Fit {
        /** −1 bis 1. */
        final double value;
        /** Seiten, an denen Nase oder Loch zum Nachbarn passt. */
        final int sides;

        Fit(double value, int sides) {
            this.value = value;
            this.sides = sides;
        }

        double points() {
            return value * (value > 0 ? FITTING : BLOCKED);
        }
    }

    /** Beste Passung rund um einen Treffer; Fotos sind nie ganz genau ausgerichtet. */
    Fit near(PieceLocator.Candidate c) {
        return best(c).fit;
    }

    private Placement best(PieceLocator.Candidate c) {
        double step = 0.04 * reference.pieceSide;
        Placement best = null;
        for (int a = -1; a <= 1; a++) {
            for (int s = -1; s <= 1; s++) {
                double angle = c.angle + 2.5 * a;
                double scale = c.scale * (1 + 0.045 * s);
                double[] turned = turned(angle, scale);
                for (int dy = -3; dy <= 3; dy++) {
                    for (int dx = -3; dx <= 3; dx++) {
                        double x = c.x + dx * step;
                        double y = c.y + dy * step;
                        Fit fit = at(turned, x, y, 1);
                        if (best == null || fit.value > best.fit.value) {
                            best = new Placement(fit, x, y, angle, scale);
                        }
                    }
                }
            }
        }
        return best;
    }

    private static final class Placement {
        final Fit fit;
        final double x;
        final double y;
        final double angle;
        final double scale;

        Placement(Fit fit, double x, double y, double angle, double scale) {
            this.fit = fit;
            this.x = x;
            this.y = y;
            this.angle = angle;
            this.scale = scale;
        }
    }

    /** Sucht das ganze Puzzle nach Lücken ab, in die der Umriss passt. */
    List<PieceLocator.Candidate> scan(PieceLocator.Rules rules) {
        double step = Math.max(1 / map.scale, 0.09 * reference.pieceSide);
        int columns = (int) (reference.width / step);
        int rows = (int) (reference.height / step);
        double[][] turned = new double[4][];
        for (int k = 0; k < 4; k++) {
            turned[k] = turned(rules.angle(k), scale);
        }
        List<PieceLocator.Candidate> pool = IntStream.range(0, rows).parallel().mapToObj(r -> {
            List<PieceLocator.Candidate> found = new ArrayList<>();
            double y = (r + 0.5) * step;
            for (int c = 0; c < columns; c++) {
                double x = (c + 0.5) * step;
                if (!gapWithNeighbour(x, y)) {
                    continue;
                }
                for (int k = 0; k < 4; k++) {
                    Fit fit = at(turned[k], x, y, 2);
                    if (fit.sides > 0) {
                        found.add(new PieceLocator.Candidate(x, y, rules.angle(k), scale,
                                fit.value - rules.get(k).penalty(x, y)));
                    }
                }
            }
            return found;
        }).flatMap(List::stream).collect(Collectors.toCollection(ArrayList::new));
        double radius = reference.pieceSide * 0.35;
        List<PieceLocator.Candidate> better = PieceLocator.distinct(pool, SCAN_FIRST, radius, 40)
                .parallelStream().map(c -> {
                    Placement p = best(c);
                    return new PieceLocator.Candidate(p.x, p.y, p.angle, p.scale, p.fit.value
                            - rules.forAngle(p.angle).penalty(p.x, p.y));
                }).collect(Collectors.toCollection(ArrayList::new));
        return PieceLocator.distinct(better, SCAN_KEEP, radius, 40);
    }

    /** In der Mitte frei, und in Reichweite liegt schon etwas. */
    private boolean gapWithNeighbour(double x, double y) {
        if (map.at(x, y) > 0.2) {
            return false;
        }
        double inner = 0.25 * reference.pieceSide;
        double outer = 0.62 * reference.pieceSide;
        double sum = map.at(x - inner, y) + map.at(x + inner, y) + map.at(x, y - inner)
                + map.at(x, y + inner);
        if (sum > 0.5) {
            return false;
        }
        for (int i = -1; i <= 1; i++) {
            double along = i * inner;
            if (map.at(x + along, y - outer) > 0.3 || map.at(x + along, y + outer) > 0.3
                    || map.at(x - outer, y + along) > 0.3 || map.at(x + outer, y + along) > 0.3) {
                return true;
            }
        }
        return false;
    }

    private double[] turned(double angle, double scale) {
        double a = Math.toRadians(-angle);
        double c = Math.cos(a) * scale * reference.pieceSide;
        double s = Math.sin(a) * scale * reference.pieceSide;
        double[] result = new double[points.length];
        for (int i = 0; i < points.length; i += 2) {
            result[i] = points[i] * c - points[i + 1] * s;
            result[i + 1] = points[i] * s + points[i + 1] * c;
        }
        return result;
    }

    private Fit at(double[] turned, double x, double y, int stride) {
        double[] inside = new double[4];
        double[] outside = new double[4];
        double[] blocked = new double[4];
        int[] count = new int[4];
        for (int k = 0; k < POINTS; k += stride) {
            double in = map.at(x + turned[4 * k], y + turned[4 * k + 1]);
            double out = map.at(x + turned[4 * k + 2], y + turned[4 * k + 3]);
            int j = side[k];
            inside[j] += in;
            outside[j] += out;
            blocked[j] += Math.max(0, in) + Math.max(0, out);
            count[j]++;
        }
        double sum = 0;
        int sides = 0;
        for (int j = 0; j < 4; j++) {
            if (count[j] == 0) {
                continue;
            }
            double match = (outside[j] - inside[j]) / (2 * count[j]);
            double occupied = Math.max(-1, (match - NEUTRAL) / (1 - NEUTRAL));
            double free = -Math.min(1, 1.5 * blocked[j] / count[j]);
            if (occupied > free && occupied > 0) {
                sides++;
            }
            sum += Math.max(occupied, free);
        }
        return new Fit(sum / 4, sides);
    }
}
