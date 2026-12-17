package org.example.lab6;

import org.example.utils.Console;
import org.example.utils.Dataset;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.models.Point;
import org.example.utils.models.Sample;

import java.util.Comparator;
import java.util.List;
import java.util.stream.IntStream;

import static java.lang.IO.println;

public class Main {

    static final int N = 100;
    static final int M = 80;
    static final double AB_MIN = 1, AB_MAX = 10;
    static final double X_MIN = 0, X_MAX = 5;
    static final double MU = 0, SIGMA = 0.3;

    static final long SEED = 42;
    static final double ALPHA = 0.00001;
    static final int ITERATIONS = 1000000;

    static void main() {
        Console.useUtf8();
        var rng = new Lcg(SEED);

        double a = rng.uniform(AB_MIN, AB_MAX);
        double b = rng.uniform(AB_MIN, AB_MAX);
        List<Point> points = Dataset.points(N, X_MIN, X_MAX, x -> a * x + b + rng.normal(MU, SIGMA));
        Sample<Point> sample = Dataset.split(points, M, rng);

        Comparator<Point> relevance = Comparator.comparingDouble(p -> distanceToLine(p, a, b));

        println("a = %.4f,  b = %.4f".formatted(a, b));
        var model = new RankingSvm(ALPHA, ITERATIONS);
        model.fit(sample.train(), relevance);
        println("Компаратор: f(x) = %.6f %+.6f·x1 %+.6f·x2".formatted(model.w0(), model.w1(), model.w2()));

        List<Point> byModel = sample.test().stream()
                .sorted(model.comparator())
                .toList();
        List<Point> byDistance = sample.test().stream()
                .sorted(relevance)
                .toList();

        println();
        println("место  по компаратору            расстояние   по критерию               расстояние");
        IntStream.range(0, byModel.size())
                .forEach(i -> println("%5d  %-24s  %10.4f   %-24s  %10.4f".formatted(
                        i + 1,
                        byModel.get(i), distanceToLine(byModel.get(i), a, b),
                        byDistance.get(i), distanceToLine(byDistance.get(i), a, b))));
        println();
        println("Доля верно упорядоченных пар на обучающей = %.4f".formatted(
                Metrics.concordance(sample.train().stream().sorted(model.comparator()).toList(), relevance)));
        println("Доля верно упорядоченных пар на тестовой  = %.4f".formatted(
                Metrics.concordance(byModel, relevance)));
    }

    private static double distanceToLine(Point p, double a, double b) {
        return Math.abs(a * p.x() - p.y() + b) / Math.sqrt(a * a + 1);
    }
}
