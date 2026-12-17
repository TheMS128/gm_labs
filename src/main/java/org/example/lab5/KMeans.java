package org.example.lab5;

import org.example.lab5.models.Cluster;
import org.example.utils.Lcg;
import org.example.utils.Metrics;
import org.example.utils.models.Point;

import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static java.lang.IO.println;

public class KMeans {

    private final int k;
    private final Lcg rng;
    private List<Cluster> clusters = List.of();

    public KMeans(int k, Lcg rng) {
        this.k = k;
        this.rng = rng;
    }

    public List<Point> centers() {
        return clusters.stream()
                .map(Cluster::center)
                .toList();
    }

    public List<List<Point>> groups() {
        return clusters.stream()
                .map(Cluster::points)
                .toList();
    }

    public static Point centroid(List<Point> points) {
        double x = points.stream()
                .mapToDouble(Point::x)
                .average()
                .orElseThrow();
        double y = points.stream()
                .mapToDouble(Point::y)
                .average()
                .orElseThrow();
        return new Point(x, y);
    }

    public static int nearest(Point p, List<Point> centers) {
        return IntStream.range(0, centers.size())
                .boxed()
                .min(Comparator.comparingDouble(j -> p.distance(centers.get(j))))
                .orElseThrow();
    }

    public static List<Cluster> assign(List<Point> points, List<Point> centers) {
        Map<Integer, List<Point>> groups = points.stream()
                .collect(Collectors.groupingBy(p -> nearest(p, centers)));
        return IntStream.range(0, centers.size())
                .mapToObj(j -> groups.getOrDefault(j, List.of()))
                .map(group -> new Cluster(centroid(group), group))
                .toList();
    }

    public void fit(List<Point> points) {
        List<Point> previous = Stream.generate(() -> (int) rng.uniform(0, points.size()))
                .distinct()
                .limit(k)
                .map(points::get)
                .toList();
        println("начальные центры:  " + previous);

        for (int it = 1; ; it++) {
            clusters = assign(points, previous);
            println("итерация %2d:  силуэт = %.6f,  центры %s".formatted(
                    it, Metrics.silhouette(groups()), centers()));
            if (centers().equals(previous)) {
                return;
            }
            previous = centers();
        }
    }
}
