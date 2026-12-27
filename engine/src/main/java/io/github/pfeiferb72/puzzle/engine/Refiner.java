package io.github.pfeiferb72.puzzle.engine;

/**
 * Rechnet einzelne Treffer in höherer Auflösung nach.
 *
 * <p>Bewusst reines Java: Viele winzige OpenCV-Aufrufe kosten auf dem Handy mehr Zeit für
 * Speicherverwaltung als fürs Rechnen.
 */
final class Refiner {

    interface Stencils {
        Stencil get(double angle, double scale);
    }

    private final Reference.FineLevel level;
    private final Progress progress;
    private final Stencils stencils;
    private final PieceLocator.Rules rules;

    Refiner(Reference.FineLevel level, Progress progress, PieceLocator.Rules rules,
            Stencils stencils) {
        this.level = level;
        this.progress = progress;
        this.rules = rules;
        this.stencils = stencils;
    }

    /** Verbessert einen Treffer zuerst grob, dann mit halber Schrittweite. */
    PieceLocator.Candidate climb(PieceLocator.Candidate c, double angleStep, double scaleStep,
            int radius) {
        PieceLocator.Candidate best = null;
        PieceLocator.Candidate start = c;
        for (int pass = 0; pass < 2; pass++) {
            for (int a = -1; a <= 1; a++) {
                for (int s = -1; s <= 1; s++) {
                    if (pass == 1 && a == 0 && s == 0) {
                        continue;
                    }
                    PieceLocator.Candidate tried = tryAt(start, start.angle + a * angleStep,
                            start.scale * (1 + s * scaleStep), pass == 0 ? radius : 2);
                    if (tried != null && (best == null || tried.score > best.score)) {
                        best = tried;
                    }
                }
            }
            if (best == null) {
                return null;
            }
            start = best;
            angleStep /= 2;
            scaleStep /= 2;
        }
        return best;
    }

    /** Nur nachrechnen, ohne Drehung und Größe zu ändern. */
    PieceLocator.Candidate check(PieceLocator.Candidate c, int radius) {
        return tryAt(c, c.angle, c.scale, radius);
    }

    private PieceLocator.Candidate tryAt(PieceLocator.Candidate around, double angle, double scale,
            int radius) {
        if (!rules.allowsScale(scale) || rules.skew(angle) > PieceLocator.MAX_SKEW) {
            return null;
        }
        BorderRule rule = rules.forAngle(angle);
        Stencil t = stencils.get(angle, scale);
        if (t.count < 20) {
            return null;
        }
        int cx = (int) Math.round(around.x * level.scale + level.pad - t.anchorX);
        int cy = (int) Math.round(around.y * level.scale + level.pad - t.anchorY);
        int x1 = Math.min(level.width - t.width, cx + radius);
        int y1 = Math.min(level.height - t.height, cy + radius);
        double misfit = rules.scaleError(scale);
        double sizePenalty = PieceLocator.SCALE_PENALTY * misfit * misfit;
        double best = Double.NEGATIVE_INFINITY;
        int bestX = 0;
        int bestY = 0;
        for (int y = Math.max(0, cy - radius); y <= y1; y++) {
            for (int x = Math.max(0, cx - radius); x <= x1; x++) {
                double penalty = rule.penalty((x + t.anchorX - level.pad) / level.scale,
                        (y + t.anchorY - level.pad) / level.scale);
                if (penalty >= BorderRule.FORBIDDEN) {
                    continue;
                }
                double score = score(t, x, y) - penalty - sizePenalty;
                if (score > best) {
                    best = score;
                    bestX = x;
                    bestY = y;
                }
            }
        }
        if (best == Double.NEGATIVE_INFINITY) {
            return null;
        }
        return new PieceLocator.Candidate(
                (bestX + t.anchorX - level.pad) / level.scale,
                (bestY + t.anchorY - level.pad) / level.scale, angle, scale, best);
    }

    private double score(Stencil t, int x, int y) {
        byte[] lab = level.lab;
        int[] offset = t.offset;
        float[] values = t.values;
        int base = y * level.width + x;
        int n = t.count;
        float[] first = t.slope.first;
        float[] second = t.slope.second;
        float product = 0;
        float sumFirst = 0;
        float sumSecond = 0;
        int sumL = 0;
        int sumA = 0;
        int sumB = 0;
        long squareL = 0;
        long squareAb = 0;
        for (int i = 0, v = 0; i < n; i++, v += 3) {
            int p = 3 * (base + offset[i]);
            int l = lab[p] & 0xff;
            int a = lab[p + 1] & 0xff;
            int b = lab[p + 2] & 0xff;
            product += values[v] * l + values[v + 1] * a + values[v + 2] * b;
            sumFirst += first[i] * l;
            sumSecond += second[i] * l;
            sumL += l;
            sumA += a;
            sumB += b;
            squareL += l * l;
            squareAb += a * a + b * b;
        }
        double w = Reference.COLOR_WEIGHT;
        double meanL = (double) sumL / n;
        double meanA = (double) sumA / n;
        double meanB = (double) sumB / n;
        double variance = Math.max(0, (double) squareL / n - meanL * meanL)
                + w * w * Math.max(0, (double) squareAb / n - meanA * meanA - meanB * meanB);

        double floor = PieceLocator.contrastFloor;
        double slopeA = sumFirst / n;
        double slopeB = sumSecond / n;
        double ownA = Slope.toward(t.slope.a, slopeA, t.slopeTolerance);
        double ownB = Slope.toward(t.slope.b, slopeB, t.slopeTolerance);
        double covariance = product / n + ownA * slopeA + ownB * slopeB;
        double similarity = (2.0 * covariance + floor)
                / (t.variance + ownA * ownA + ownB * ownB + variance + floor);

        double dl = (meanL - t.mean[0]) * PieceLocator.lightnessWeight;
        double da = meanA * w - t.mean[1];
        double db = meanB * w - t.mean[2];
        double color = Math.min(1, Math.sqrt(dl * dl + da * da + db * db)
                / PieceLocator.colorRange);
        double score = similarity - PieceLocator.colorPenalty * color;
        if (progress != null) {
            score -= PieceLocator.occupiedPenalty * progress.filledAt(
                    (x + t.width / 2.0 - level.pad) / (level.width - 2.0 * level.pad),
                    (y + t.height / 2.0 - level.pad) / (level.height - 2.0 * level.pad));
        }
        return score;
    }
}
