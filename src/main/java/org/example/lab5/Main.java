package org.example.lab5;

import org.example.utils.Console;
import org.example.utils.Dataset;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.Plot;
import org.example.utils.models.Point;

import java.io.File;
import java.util.List;
import java.util.stream.Stream;

import static java.lang.IO.println;

public class Main {

    static final int N1 = 33, N2 = 33, N3 = 34;
    static final double AB_MIN = 2, AB_MAX = 8;
    static final double SHIFT = 2;
    static final double MU = 0, SIGMA = 0.3;

    static final long SEED = 42;
    static final int K = 3;

    static void main() {
        Console.useUtf8();
        var rng = new Lcg(SEED);

        double a = rng.uniform(AB_MIN, AB_MAX);
        double b = rng.uniform(AB_MIN, AB_MAX);
        List<Point> truth = List.of(
                new Point(a, b),
                new Point(a - SHIFT, b),
                new Point(a - SHIFT, b + SHIFT));
        List<Point> points = Stream.of(
                        Dataset.cloud(N1, truth.get(0), () -> rng.normal(MU, SIGMA)),
                        Dataset.cloud(N2, truth.get(1), () -> rng.normal(MU, SIGMA)),
                        Dataset.cloud(N3, truth.get(2), () -> rng.normal(MU, SIGMA)))
                .flatMap(List::stream)
                .toList();

        println("a = %.4f,  b = %.4f".formatted(a, b));
        println("Истинные центры:   " + truth);

        var model = new KMeans(K, rng);
        model.fit(points);

        println("Найденные центры:  " + model.centers());
        println("Точек в кластерах: " + model.groups().stream().map(List::size).toList());
        println("Коэффициент силуэта = %.6f".formatted(Metrics.silhouette(model.groups())));

        Plot.clustering(model.groups(), model.centers(), new File("kmeans.png"));
    }
}
