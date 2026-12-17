package org.example.lab7;

import org.example.lab7.models.Gaussian;
import org.example.utils.Console;
import org.example.utils.Dataset;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.Plot;
import org.example.utils.models.LabeledPoint;
import org.example.utils.models.Sample;

import java.io.File;
import java.util.List;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static java.lang.IO.println;

public class Main {

    static final int N1 = 33, N2 = 33, N3 = 34;
    static final int M = 80;
    static final double AB_MIN = 1, AB_MAX = 10;
    static final double C_MIN = 1, C_MAX = 2;
    static final double MU = 0, SIGMA = 0.3;

    static final long SEED = 42;

    static void main() {
        Console.useUtf8();
        var rng = new Lcg(SEED);

        double a = rng.uniform(AB_MIN, AB_MAX);
        double b = rng.uniform(AB_MIN, AB_MAX);
        double c = rng.uniform(C_MIN, C_MAX);
        List<LabeledPoint> points = Stream.of(
                        IntStream.rangeClosed(1, N1)
                                .mapToObj(i -> parabola(a + sign(i) * rng.uniform(), a, b + c, 1, rng)),
                        IntStream.rangeClosed(1, N2)
                                .mapToObj(_ -> parabola(a - rng.uniform(), a, b - c, 2, rng)),
                        IntStream.rangeClosed(1, N3)
                                .mapToObj(_ -> parabola(a + rng.uniform(), a, b - c, 3, rng)))
                .flatMap(s -> s)
                .toList();
        Sample<LabeledPoint> sample = Dataset.split(points, M, rng);

        println("a = %.4f,  b = %.4f,  c = %.4f".formatted(a, b, c));
        var model = new QuadraticDiscriminant();
        model.fit(sample.train());

        model.classes()
                .forEach(g -> println("класс %d:  μ = %s,  cov = %s,  det cov = %.8f,  P = %.4f".formatted(
                        g.k(), g.mean(), g.covariance(), g.covariance().det(), g.prior())));
        println();
        List<Gaussian> classes = model.classes();
        IntStream.range(0, classes.size())
                .forEach(i -> IntStream.range(i + 1, classes.size())
                        .forEach(j -> println("линия %d–%d:  %s".formatted(
                                classes.get(i).k(), classes.get(j).k(),
                                model.boundary(classes.get(i), classes.get(j))))));
        println();
        println("Accuracy на обучающей = %.4f".formatted(
                Metrics.accuracy(p -> model.classify(p.point()), sample.train())));
        println("Accuracy на тестовой  = %.4f".formatted(
                Metrics.accuracy(p -> model.classify(p.point()), sample.test())));

        Plot.discriminant(sample.train(), sample.test(), model::classify, new File("qda.png"));
    }

    private static int sign(int i) {
        return i % 2 == 0 ? 1 : -1;
    }

    private static LabeledPoint parabola(double x, double a, double shift, int k, Lcg rng) {
        return new LabeledPoint(x, (x - a) * (x - a) + shift + rng.normal(MU, SIGMA), k);
    }
}
