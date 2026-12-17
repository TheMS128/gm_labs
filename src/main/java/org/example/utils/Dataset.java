package org.example.utils;

import org.example.utils.models.Point;
import org.example.utils.models.Sample;

import java.util.Comparator;
import java.util.List;
import java.util.function.DoubleSupplier;
import java.util.function.DoubleUnaryOperator;
import java.util.stream.DoubleStream;
import java.util.stream.IntStream;
import java.util.stream.Stream;

public class Dataset {

    public static DoubleStream grid(int n, double xMin, double xMax) {
        double step = (xMax - xMin) / (n - 1);
        return IntStream.range(0, n)
                .mapToDouble(i -> xMin + i * step);
    }

    public static List<Point> points(int n, double xMin, double xMax, DoubleUnaryOperator y) {
        return grid(n, xMin, xMax)
                .mapToObj(x -> new Point(x, y.applyAsDouble(x)))
                .toList();
    }

    public static List<Point> cloud(int n, Point center, DoubleSupplier noise) {
        return Stream.generate(() -> new Point(center.x() + noise.getAsDouble(), center.y() + noise.getAsDouble()))
                .limit(n)
                .toList();
    }

    public static <T> Sample<T> split(List<T> points, int m, Lcg rng) {
        int n = points.size();
        List<Double> lot = DoubleStream.generate(rng::uniform)
                .limit(n)
                .boxed()
                .toList();
        List<T> shuffled = IntStream.range(0, n)
                .boxed()
                .sorted(Comparator.comparingDouble(lot::get))
                .map(points::get)
                .toList();
        return new Sample<>(shuffled.subList(0, m), shuffled.subList(m, n));
    }
}
