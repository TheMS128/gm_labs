package org.example.utils;

import org.example.utils.models.LabeledPoint;
import org.example.utils.models.Point;
import org.example.utils.models.Point3D;

import java.util.Comparator;
import java.util.List;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.ToDoubleFunction;
import java.util.function.ToIntFunction;
import java.util.stream.IntStream;

public class Metrics {

    public static double mse(DoubleUnaryOperator model, List<Point> points) {
        return points.stream()
                .mapToDouble(p -> model.applyAsDouble(p.x()) - p.y())
                .map(e -> e * e)
                .average()
                .orElse(0);
    }

    public static double rmse(DoubleUnaryOperator model, List<Point> points) {
        return Math.sqrt(mse(model, points));
    }

    public static double rmse(DoubleBinaryOperator model, List<Point3D> points) {
        return Math.sqrt(points.stream()
                .mapToDouble(p -> model.applyAsDouble(p.x(), p.y()) - p.z())
                .map(e -> e * e)
                .average()
                .orElse(0));
    }

    public static double bce(ToDoubleFunction<LabeledPoint> probability, List<LabeledPoint> points) {
        return points.stream()
                .mapToDouble(p -> p.k() == 1
                        ? -Math.log(probability.applyAsDouble(p))
                        : -Math.log(1 - probability.applyAsDouble(p)))
                .sum();
    }

    public static double accuracy(ToIntFunction<LabeledPoint> classify, List<LabeledPoint> points) {
        return points.stream()
                .mapToInt(p -> classify.applyAsInt(p) == p.k() ? 1 : 0)
                .average()
                .orElse(0);
    }

    public static <T> double concordance(List<T> order, Comparator<? super T> criterion) {
        int n = order.size();
        return IntStream.range(0, n)
                .boxed()
                .flatMap(i -> IntStream.range(i + 1, n)
                        .mapToObj(j -> criterion.compare(order.get(i), order.get(j)) <= 0))
                .mapToInt(agrees -> agrees ? 1 : 0)
                .average()
                .orElse(0);
    }

    public static double silhouette(List<List<Point>> clusters) {
        return clusters.stream()
                .flatMapToDouble(own -> own.stream()
                        .mapToDouble(p -> silhouette(p, own, clusters)))
                .average()
                .orElse(0);
    }

    public static double silhouette(Point p, List<Point> own, List<List<Point>> clusters) {
        if (own.size() < 2) {
            return 0;
        }
        double a = own.stream()
                .mapToDouble(p::distance)
                .sum() / (own.size() - 1);
        double b = clusters.stream()
                .filter(other -> other != own && !other.isEmpty())
                .mapToDouble(other -> other.stream()
                        .mapToDouble(p::distance)
                        .average()
                        .orElseThrow())
                .min()
                .orElse(0);
        return (b - a) / Math.max(a, b);
    }
}
