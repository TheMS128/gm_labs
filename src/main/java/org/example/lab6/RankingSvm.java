package org.example.lab6;

import org.example.lab6.models.Pair;
import org.example.utils.models.Point;

import java.util.Comparator;
import java.util.List;

import static java.lang.IO.println;

public class RankingSvm {

    private final double alpha;
    private final int iterations;
    private double w0 = 0, w1 = 1, w2 = 1;

    public RankingSvm(double alpha, int iterations) {
        this.alpha = alpha;
        this.iterations = iterations;
    }

    public double w0() {
        return w0;
    }

    public double w1() {
        return w1;
    }

    public double w2() {
        return w2;
    }

    public double f(Point d) {
        return w0 + w1 * d.x() + w2 * d.y();
    }

    public Comparator<Point> comparator() {
        return (p, q) -> Double.compare(0, f(p.minus(q)));
    }

    public static List<Pair> pairs(List<Point> points, Comparator<Point> relevance) {
        return points.stream()
                .flatMap(p -> points.stream()
                        .filter(q -> relevance.compare(p, q) != 0)
                        .map(q -> new Pair(p.minus(q), relevance.compare(p, q) < 0 ? 1 : -1)))
                .toList();
    }

    public double hingeLoss(List<Pair> pairs) {
        return pairs.stream()
                .mapToDouble(pair -> Math.max(0, 1 - pair.y() * f(pair.difference())))
                .sum();
    }

    public void fit(List<Point> train, Comparator<Point> relevance) {
        List<Pair> pairs = pairs(train, relevance);
        for (int it = 1; it <= iterations; it++) {
            List<Pair> active = pairs.stream()
                    .filter(pair -> pair.y() * f(pair.difference()) <= 1)
                    .toList();
            double dw0 = -active.stream()
                    .mapToDouble(Pair::y)
                    .sum();
            double dw1 = -active.stream()
                    .mapToDouble(pair -> pair.difference().x() * pair.y())
                    .sum();
            double dw2 = -active.stream()
                    .mapToDouble(pair -> pair.difference().y() * pair.y())
                    .sum();

            w0 -= alpha * dw0;
            w1 -= alpha * dw1;
            w2 -= alpha * dw2;

            if (it == 1 || it % Math.max(1, iterations / 10) == 0) {
                println("итерация %5d:  w0 = %.6f,  w1 = %.6f,  w2 = %.6f,  HingeLoss = %.4f".formatted(
                        it, w0, w1, w2, hingeLoss(pairs)));
            }
        }
    }
}
