package org.example.lab8;

import org.example.utils.Console;
import org.example.utils.Dataset;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.Plot;
import org.example.utils.models.Point3D;
import org.example.utils.models.Sample;

import java.io.File;
import java.util.List;
import java.util.stream.IntStream;

import static java.lang.IO.println;

public class Main {

    static final int GRID = 10;
    static final int M = 80;
    static final double XY_MIN = 0, XY_MAX = 1;
    static final double MU = 0, SIGMA = 0.3;

    static final long SEED = 42;
    static final int HIDDEN = 2;
    static final double ALPHA = 0.01;
    static final int EPOCHS = 100000;

    static void main() {
        Console.useUtf8();
        var rng = new Lcg(SEED);

        int number = (int) rng.uniform(1, Surface.values().length + 1);
        Surface f = Surface.values()[number - 1];
        List<Point3D> points = Dataset.grid(GRID, XY_MIN, XY_MAX)
                .boxed()
                .flatMap(x -> Dataset.grid(GRID, XY_MIN, XY_MAX)
                        .mapToObj(y -> new Point3D(x, y, f.applyAsDouble(x, y) + rng.normal(MU, SIGMA))))
                .toList();
        Sample<Point3D> sample = Dataset.split(points, M, rng);

        println("N = %d,  f(x, y) = %s".formatted(number, f.formula()));
        println("Сеть: нейронов скрытого слоя %d, темп обучения %.3f, эпох %d".formatted(HIDDEN, ALPHA, EPOCHS));

        var model = new NeuralNetwork(HIDDEN, ALPHA, EPOCHS, rng);
        model.fit(sample.train());

        println();
        println("o = %.4f %s".formatted(model.v()[0], IntStream.rangeClosed(1, HIDDEN)
                .mapToObj(k -> "%+.4f·h%d".formatted(model.v()[k], k))
                .reduce("", (a, b) -> a + " " + b)
                .strip()));
        IntStream.range(0, HIDDEN)
                .forEach(k -> println("h%-2d = σ(%.4f %+.4f·x %+.4f·y)".formatted(
                        k + 1, model.w()[k][0], model.w()[k][1], model.w()[k][2])));
        println();
        println("RMSE на обучающей = %.6f".formatted(Metrics.rmse(model::predict, sample.train())));
        println("RMSE на тестовой  = %.6f".formatted(Metrics.rmse(model::predict, sample.test())));
        println("RMSE функции f на тестовой = %.6f".formatted(Metrics.rmse(f, sample.test())));

        Plot.surface(sample.train(), sample.test(), model::predict, new File("network.png"));
    }
}
