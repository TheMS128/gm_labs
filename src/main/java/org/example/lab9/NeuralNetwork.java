package org.example.lab9;

import org.example.lab9.models.Range;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.models.LabeledPoint;
import org.example.utils.models.Point;

import java.util.List;
import java.util.stream.DoubleStream;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static java.lang.IO.println;

public class NeuralNetwork {

    private final int hidden;
    private final int classes;
    private final double alpha;
    private final int epochs;
    private final double[][] w;
    private final double[][] v;
    private Range xRange, yRange;

    public NeuralNetwork(int hidden, int classes, double alpha, int epochs, Lcg rng) {
        this.hidden = hidden;
        this.classes = classes;
        this.alpha = alpha;
        this.epochs = epochs;
        this.w = randomMatrix(hidden, 3, rng);
        this.v = randomMatrix(classes, hidden + 1, rng);
    }

    public double[][] w() {
        return w;
    }

    public double[][] v() {
        return v;
    }

    public Range xRange() {
        return xRange;
    }

    public Range yRange() {
        return yRange;
    }

    public double[] predict(Point p) {
        return outputLayer(hiddenLayer(input(p)));
    }

    public int classify(Point p) {
        double[] o = predict(p);
        return IntStream.range(0, classes)
                .reduce((best, k) -> o[k] > o[best] ? k : best)
                .orElseThrow() + 1;
    }

    public double loss(List<LabeledPoint> points) {
        return points.stream()
                .mapToDouble(p -> {
                    double[] o = predict(p.point());
                    return IntStream.range(0, classes)
                            .mapToDouble(k -> (target(p, k) - o[k]) * (target(p, k) - o[k]))
                            .sum();
                })
                .sum();
    }

    public void fit(List<LabeledPoint> train) {
        xRange = Range.of(train, LabeledPoint::x);
        yRange = Range.of(train, LabeledPoint::y);
        for (int epoch = 1; epoch <= epochs; epoch++) {
            train.forEach(this::step);
            if (epoch == 1 || epoch % Math.max(1, epochs / 10) == 0) {
                println("эпоха %6d:  ошибка = %.6f,  Accuracy на обучающей = %.4f".formatted(
                        epoch, loss(train), Metrics.accuracy(p -> classify(p.point()), train)));
            }
        }
    }

    private void step(LabeledPoint p) {
        double[] input = input(p.point());
        double[] h = hiddenLayer(input);
        double[] o = outputLayer(h);

        double[] deltaOut = IntStream.range(0, classes)
                .mapToDouble(k -> -2 * (target(p, k) - o[k]) * o[k] * (1 - o[k]))
                .toArray();
        IntStream.range(0, classes)
                .forEach(k -> IntStream.rangeClosed(0, hidden)
                        .forEach(j -> v[k][j] -= alpha * deltaOut[k] * h[j]));

        IntStream.range(0, hidden)
                .forEach(k -> {
                    double delta = h[k + 1] * (1 - h[k + 1]) * IntStream.range(0, classes)
                            .mapToDouble(l -> deltaOut[l] * v[l][k + 1])
                            .sum();
                    IntStream.range(0, input.length)
                            .forEach(j -> w[k][j] -= alpha * delta * input[j]);
                });
    }

    private double[] input(Point p) {
        return new double[]{1, xRange.normalize(p.x()), yRange.normalize(p.y())};
    }

    private double[] hiddenLayer(double[] input) {
        return IntStream.rangeClosed(0, hidden)
                .mapToDouble(k -> k == 0 ? 1 : sigmoid(dot(w[k - 1], input)))
                .toArray();
    }

    private double[] outputLayer(double[] h) {
        double[] e = IntStream.range(0, classes)
                .mapToDouble(k -> Math.exp(dot(v[k], h)))
                .toArray();
        double sum = DoubleStream.of(e).sum();
        return DoubleStream.of(e)
                .map(ek -> ek / sum)
                .toArray();
    }

    private static double target(LabeledPoint p, int k) {
        return p.k() == k + 1 ? 1 : 0;
    }

    private static double dot(double[] a, double[] b) {
        return IntStream.range(0, a.length)
                .mapToDouble(j -> a[j] * b[j])
                .sum();
    }

    private static double sigmoid(double s) {
        return 1 / (1 + Math.exp(-s));
    }

    private static double[][] randomMatrix(int rows, int cols, Lcg rng) {
        return Stream.generate(() -> DoubleStream.generate(rng::uniform)
                        .limit(cols)
                        .toArray())
                .limit(rows)
                .toArray(double[][]::new);
    }
}
