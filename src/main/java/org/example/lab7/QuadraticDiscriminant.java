package org.example.lab7;

import org.example.lab7.models.Conic;
import org.example.lab7.models.Gaussian;
import org.example.lab7.models.Matrix;
import org.example.utils.models.LabeledPoint;
import org.example.utils.models.Point;

import java.util.Comparator;
import java.util.List;
import java.util.TreeMap;
import java.util.function.ToDoubleFunction;
import java.util.stream.Collectors;

public class QuadraticDiscriminant {

    private List<Gaussian> classes = List.of();

    public List<Gaussian> classes() {
        return classes;
    }

    public void fit(List<LabeledPoint> train) {
        classes = train.stream()
                .collect(Collectors.groupingBy(LabeledPoint::k, TreeMap::new, Collectors.toList()))
                .entrySet()
                .stream()
                .map(entry -> gaussian(entry.getKey(), entry.getValue(), train.size()))
                .toList();
    }

    public int classify(Point p) {
        return classes.stream()
                .max(Comparator.comparingDouble(g -> g.discriminant().value(p)))
                .orElseThrow()
                .k();
    }

    public Conic boundary(Gaussian i, Gaussian j) {
        return i.discriminant()
                .minus(j.discriminant());
    }

    private static Gaussian gaussian(int k, List<LabeledPoint> points, int total) {
        Point mean = new Point(average(points, LabeledPoint::x), average(points, LabeledPoint::y));
        double xx = average(points, p -> (p.x() - mean.x()) * (p.x() - mean.x()));
        double xy = average(points, p -> (p.x() - mean.x()) * (p.y() - mean.y()));
        double yy = average(points, p -> (p.y() - mean.y()) * (p.y() - mean.y()));
        return new Gaussian(k, mean, new Matrix(xx, xy, xy, yy), (double) points.size() / total);
    }

    private static double average(List<LabeledPoint> points, ToDoubleFunction<LabeledPoint> value) {
        return points.stream()
                .mapToDouble(value)
                .average()
                .orElseThrow();
    }
}
