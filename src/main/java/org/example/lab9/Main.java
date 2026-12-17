package org.example.lab9;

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
    static final int HIDDEN = 2;
    static final int CLASSES = 3;
    static final double ALPHA = 0.1;
    static final int EPOCHS = 10000;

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
        println("Сеть: нейронов скрытого слоя %d, классов %d, темп обучения %.3f, эпох %d".formatted(
                HIDDEN, CLASSES, ALPHA, EPOCHS));

        var model = new NeuralNetwork(HIDDEN, CLASSES, ALPHA, EPOCHS, rng);
        model.fit(sample.train());

        println();
        println("x' = (x − %.4f) / %.4f,  y' = (y − %.4f) / %.4f".formatted(
                model.xRange().min(), model.xRange().max() - model.xRange().min(),
                model.yRange().min(), model.yRange().max() - model.yRange().min()));
        IntStream.range(0, HIDDEN)
                .forEach(k -> println("h%d = σ(%.4f %+.4f·x' %+.4f·y')".formatted(
                        k + 1, model.w()[k][0], model.w()[k][1], model.w()[k][2])));
        IntStream.range(0, CLASSES)
                .forEach(k -> println("S%d = %.4f%s".formatted(k + 1, model.v()[k][0], IntStream.rangeClosed(1, HIDDEN)
                        .mapToObj(j -> " %+.4f·h%d".formatted(model.v()[k][j], j))
                        .reduce("", String::concat))));
        println();
        println("Accuracy на обучающей = %.4f".formatted(
                Metrics.accuracy(p -> model.classify(p.point()), sample.train())));
        println("Accuracy на тестовой  = %.4f".formatted(
                Metrics.accuracy(p -> model.classify(p.point()), sample.test())));

        Plot.discriminant(sample.train(), sample.test(), model::classify, new File("network9.png"));
    }

    private static int sign(int i) {
        return i % 2 == 0 ? 1 : -1;
    }

    private static LabeledPoint parabola(double x, double a, double shift, int k, Lcg rng) {
        return new LabeledPoint(x, (x - a) * (x - a) + shift + rng.normal(MU, SIGMA), k);
    }
}
