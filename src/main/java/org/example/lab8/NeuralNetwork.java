package org.example.lab8;

import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.models.Point3D;

import java.util.List;
import java.util.stream.DoubleStream;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static java.lang.IO.println;

public class NeuralNetwork {

    private final int hidden;
    private final double alpha;
    private final int epochs;
    private final double[][] w;
    private final double[] v;

    public NeuralNetwork(int hidden, double alpha, int epochs, Lcg rng) {
        this.hidden = hidden;
        this.alpha = alpha;
        this.epochs = epochs;
        this.w = Stream.generate(() -> DoubleStream.generate(rng::uniform)
                        .limit(3)
                        .toArray())
                .limit(hidden)
                .toArray(double[][]::new);
        this.v = DoubleStream.generate(rng::uniform)
                .limit(hidden + 1)
                .toArray();
    }

    public double[][] w() {
        return w;
    }

    public double[] v() {
        return v;
    }

    public double predict(double x, double y) {
        return output(hiddenLayer(new double[]{1, x, y}));
    }

    public void fit(List<Point3D> train) {
        for (int epoch = 1; epoch <= epochs; epoch++) {
            train.forEach(this::step);
            if (epoch == 1 || epoch % (epochs / 10) == 0) {
                println("эпоха %6d:  RMSE на обучающей = %.6f".formatted(
                        epoch, Metrics.rmse(this::predict, train)));
            }
        }
    }

    private void step(Point3D p) {
        double[] input = {1, p.x(), p.y()};
        double[] h = hiddenLayer(input);
        double o = output(h);

        double deltaOut = -2 * (p.z() - o);
        IntStream.rangeClosed(0, hidden)
                .forEach(j -> v[j] -= alpha * deltaOut * h[j]);

        IntStream.range(0, hidden)
                .forEach(k -> {
                    double delta = h[k + 1] * (1 - h[k + 1]) * deltaOut * v[k + 1];
                    IntStream.range(0, input.length)
                            .forEach(j -> w[k][j] -= alpha * delta * input[j]);
                });
    }

    private double[] hiddenLayer(double[] input) {
        return IntStream.rangeClosed(0, hidden)
                .mapToDouble(k -> k == 0 ? 1 : sigmoid(dot(w[k - 1], input)))
                .toArray();
    }

    private double output(double[] h) {
        return dot(v, h);
    }

    private static double dot(double[] a, double[] b) {
        return IntStream.range(0, a.length)
                .mapToDouble(j -> a[j] * b[j])
                .sum();
    }

    private static double sigmoid(double s) {
        return 1 / (1 + Math.exp(-s));
    }
}
