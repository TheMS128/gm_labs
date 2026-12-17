package org.example.utils;

import org.example.utils.models.LabeledPoint;
import org.example.utils.models.Point;
import org.example.utils.models.Point3D;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.List;
import java.util.Comparator;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.ToIntFunction;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static java.awt.Color.*;
import static java.awt.image.BufferedImage.TYPE_INT_RGB;

public class Plot {

    private static final int SIZE = 1000;
    private static final int PAD = 50;
    private static final List<Color> CLUSTER_COLORS = List.of(BLUE, ORANGE, new Color(0, 150, 0));

    private static final int MESH = 20;
    private static final double HEIGHT = 1.2;
    private static final double SCALE = (SIZE - 2 * PAD - 80) / (1 + HEIGHT);

    private static double xMin, xMax, yMin, yMax, zMin, zMax;

    public static void regression(List<Point> train, List<Point> test,
                                  DoubleUnaryOperator model, File file) {
        var img = canvas(Stream.concat(train.stream(), test.stream()).toList());
        var g = img.createGraphics();

        drawPoints(g, train, BLUE);
        drawPoints(g, test, ORANGE);
        drawLine(g, model);
        drawLegend(g, "линия регрессии");

        write(img, file);
    }

    public static void classification(List<LabeledPoint> train, List<LabeledPoint> test,
                                      DoubleUnaryOperator line, File file) {
        var img = canvas(Stream.concat(train.stream(), test.stream())
                .map(p -> new Point(p.x(), p.y()))
                .toList());
        var g = img.createGraphics();

        g.setStroke(new BasicStroke(2));
        drawMarks(g, train, BLUE);
        drawMarks(g, test, ORANGE);
        drawLine(g, line);
        drawLegend(g, "разделяющая линия");

        g.setColor(BLACK);
        drawMark(g, PAD + 15, PAD + 76, 1);
        g.drawString("k = 1", PAD + 30, PAD + 80);
        drawMark(g, PAD + 15, PAD + 96, 0);
        g.drawString("k = 0", PAD + 30, PAD + 100);

        write(img, file);
    }

    public static void clustering(List<List<Point>> clusters, List<Point> centers, File file) {
        var img = canvas(clusters.stream()
                .flatMap(List::stream)
                .toList());
        var g = img.createGraphics();

        g.setStroke(new BasicStroke(2));
        IntStream.range(0, clusters.size())
                .forEach(j -> clusters.get(j)
                        .forEach(p -> drawSymbol(g, px(p.x()), py(p.y()), j)));
        g.setColor(BLACK);
        centers.forEach(c -> g.fillRect(px(c.x()) - 6, py(c.y()) - 6, 12, 12));

        IntStream.range(0, clusters.size())
                .forEach(j -> {
                    drawSymbol(g, PAD + 15, PAD + 16 + 20 * j, j);
                    g.drawString("кластер %d".formatted(j + 1), PAD + 30, PAD + 20 + 20 * j);
                });
        int y = PAD + 20 + 20 * clusters.size();
        g.setColor(BLACK);
        g.fillRect(PAD + 10, y - 10, 10, 10);
        g.drawString("центр кластера", PAD + 30, y);

        write(img, file);
    }

    public static void discriminant(List<LabeledPoint> train, List<LabeledPoint> test,
                                    ToIntFunction<Point> classify, File file) {
        var img = canvas(Stream.concat(train.stream(), test.stream())
                .map(LabeledPoint::point)
                .toList());
        var g = img.createGraphics();

        int[][] region = IntStream.rangeClosed(PAD, SIZE - PAD)
                .mapToObj(row -> IntStream.rangeClosed(PAD, SIZE - PAD)
                        .map(col -> classify.applyAsInt(new Point(x(col), y(row))))
                        .toArray())
                .toArray(int[][]::new);
        g.setColor(RED);
        IntStream.range(0, region.length - 1)
                .forEach(r -> IntStream.range(0, region.length - 1)
                        .filter(c -> region[r][c] != region[r][c + 1] || region[r][c] != region[r + 1][c])
                        .forEach(c -> g.fillRect(PAD + c, PAD + r, 2, 2)));

        g.setStroke(new BasicStroke(2));
        Stream.concat(train.stream(), test.stream())
                .forEach(p -> drawSymbol(g, px(p.x()), py(p.y()), p.k() - 1));
        g.setColor(BLACK);
        test.forEach(p -> g.drawRect(px(p.x()) - 8, py(p.y()) - 8, 16, 16));

        g.setColor(WHITE);
        g.fillRect(PAD + 1, PAD + 1, 160, 112);
        IntStream.rangeClosed(1, 3)
                .forEach(k -> {
                    drawSymbol(g, PAD + 15, PAD - 4 + 20 * k, k - 1);
                    g.drawString("k = %d".formatted(k), PAD + 30, PAD + 20 * k);
                });
        g.setColor(BLACK);
        g.drawRect(PAD + 7, PAD + 72, 16, 16);
        g.drawString("тестовая точка", PAD + 30, PAD + 85);
        g.setColor(RED);
        g.drawString("разделяющие линии", PAD + 30, PAD + 105);

        write(img, file);
    }

    public static void surface(List<Point3D> train, List<Point3D> test,
                               DoubleBinaryOperator model, File file) {
        List<Point3D> points = Stream.concat(train.stream(), test.stream())
                .toList();
        List<Point3D> mesh = IntStream.rangeClosed(0, MESH)
                .boxed()
                .flatMap(i -> IntStream.rangeClosed(0, MESH)
                        .mapToObj(j -> new Point3D(i / (double) MESH, j / (double) MESH, 0)))
                .map(p -> new Point3D(p.x(), p.y(), model.applyAsDouble(p.x(), p.y())))
                .toList();
        var all = Stream.concat(points.stream(), mesh.stream())
                .toList();
        xMin = all.stream().mapToDouble(Point3D::x).min().orElseThrow();
        xMax = all.stream().mapToDouble(Point3D::x).max().orElseThrow();
        yMin = all.stream().mapToDouble(Point3D::y).min().orElseThrow();
        yMax = all.stream().mapToDouble(Point3D::y).max().orElseThrow();
        zMin = all.stream().mapToDouble(Point3D::z).min().orElseThrow();
        zMax = all.stream().mapToDouble(Point3D::z).max().orElseThrow();

        var img = new BufferedImage(SIZE, SIZE, TYPE_INT_RGB);
        var g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setColor(WHITE);
        g.fillRect(0, 0, SIZE, SIZE);

        g.setColor(GRAY);
        drawSegment(g, new Point3D(xMin, yMin, zMin), new Point3D(xMax, yMin, zMin));
        drawSegment(g, new Point3D(xMin, yMin, zMin), new Point3D(xMin, yMax, zMin));
        drawSegment(g, new Point3D(xMax, yMin, zMin), new Point3D(xMax, yMax, zMin));
        drawSegment(g, new Point3D(xMin, yMax, zMin), new Point3D(xMax, yMax, zMin));
        drawSegment(g, new Point3D(xMin, yMin, zMin), new Point3D(xMin, yMin, zMax));
        g.setColor(BLACK);
        drawLabel(g, new Point3D(xMax, yMin, zMin), "x = %.1f".formatted(xMax), 10, 15);
        drawLabel(g, new Point3D(xMin, yMax, zMin), "y = %.1f".formatted(yMax), -60, 15);
        drawLabel(g, new Point3D(xMin, yMin, zMin), "z = %.1f".formatted(zMin), -60, 0);
        drawLabel(g, new Point3D(xMin, yMin, zMax), "z = %.1f".formatted(zMax), 8, 0);

        g.setColor(RED);
        IntStream.rangeClosed(0, MESH)
                .forEach(i -> {
                    drawMeshLine(g, IntStream.rangeClosed(0, MESH)
                            .mapToObj(j -> mesh.get(i * (MESH + 1) + j))
                            .toList());
                    drawMeshLine(g, IntStream.rangeClosed(0, MESH)
                            .mapToObj(j -> mesh.get(j * (MESH + 1) + i))
                            .toList());
                });

        points.stream()
                .sorted(Comparator.comparingDouble(Plot::depth))
                .forEach(p -> {
                    g.setColor(GRAY);
                    drawSegment(g, p, new Point3D(p.x(), p.y(), model.applyAsDouble(p.x(), p.y())));
                    g.setColor(test.contains(p) ? ORANGE : BLUE);
                    g.fillOval(sx(p) - 5, sy(p) - 5, 10, 10);
                });

        drawLegend(g, "регрессионная поверхность");
        write(img, file);
    }

    private static double depth(Point3D p) {
        return (p.x() - xMin) / (xMax - xMin) + (p.y() - yMin) / (yMax - yMin);
    }

    private static int sx(Point3D p) {
        double u = (p.x() - xMin) / (xMax - xMin);
        double v = (p.y() - yMin) / (yMax - yMin);
        return (int) (SIZE / 2.0 + (u - v) * Math.sqrt(3) / 2 * SCALE);
    }

    private static int sy(Point3D p) {
        double u = (p.x() - xMin) / (xMax - xMin);
        double v = (p.y() - yMin) / (yMax - yMin);
        double t = (p.z() - zMin) / (zMax - zMin);
        return (int) (PAD + 80 + ((u + v) / 2 - HEIGHT * t + HEIGHT) * SCALE);
    }

    private static void drawSegment(Graphics2D g, Point3D a, Point3D b) {
        g.drawLine(sx(a), sy(a), sx(b), sy(b));
    }

    private static void drawLabel(Graphics2D g, Point3D p, String text, int dx, int dy) {
        g.drawString(text, sx(p) + dx, sy(p) + dy);
    }

    private static void drawMeshLine(Graphics2D g, List<Point3D> line) {
        g.drawPolyline(line.stream().mapToInt(Plot::sx).toArray(),
                line.stream().mapToInt(Plot::sy).toArray(), line.size());
    }

    private static BufferedImage canvas(List<Point> points) {
        xMin = points.stream()
                .mapToDouble(Point::x)
                .min()
                .orElseThrow();
        xMax = points.stream()
                .mapToDouble(Point::x)
                .max()
                .orElseThrow();
        yMin = points.stream()
                .mapToDouble(Point::y)
                .min()
                .orElseThrow();
        yMax = points.stream()
                .mapToDouble(Point::y)
                .max()
                .orElseThrow();

        var img = new BufferedImage(SIZE, SIZE, TYPE_INT_RGB);
        var g = img.createGraphics();
        g.setColor(WHITE);
        g.fillRect(0, 0, SIZE, SIZE);

        g.setColor(BLACK);
        g.drawRect(PAD, PAD, SIZE - 2 * PAD, SIZE - 2 * PAD);
        g.drawString("x = %.1f".formatted(xMin), PAD, SIZE - PAD + 20);
        g.drawString("x = %.1f".formatted(xMax), SIZE - PAD - 50, SIZE - PAD + 20);
        g.drawString("y = %.1f".formatted(yMin), 5, SIZE - PAD);
        g.drawString("y = %.1f".formatted(yMax), 5, PAD + 10);
        return img;
    }

    private static void drawPoints(Graphics2D g, List<Point> points, Color color) {
        g.setColor(color);
        points.forEach(p -> g.fillOval(px(p.x()) - 4, py(p.y()) - 4, 8, 8));
    }

    private static void drawMarks(Graphics2D g, List<LabeledPoint> points, Color color) {
        g.setColor(color);
        points.forEach(p -> drawMark(g, px(p.x()), py(p.y()), p.k()));
    }

    private static void drawMark(Graphics2D g, int cx, int cy, int k) {
        if (k == 1) {
            g.drawOval(cx - 4, cy - 4, 8, 8);
        } else {
            g.drawLine(cx - 4, cy - 4, cx + 4, cy + 4);
            g.drawLine(cx - 4, cy + 4, cx + 4, cy - 4);
        }
    }

    private static void drawSymbol(Graphics2D g, int cx, int cy, int j) {
        g.setColor(CLUSTER_COLORS.get(j % CLUSTER_COLORS.size()));
        switch (j % 3) {
            case 0 -> g.drawOval(cx - 4, cy - 4, 8, 8);
            case 1 -> {
                g.drawLine(cx - 4, cy - 4, cx + 4, cy + 4);
                g.drawLine(cx - 4, cy + 4, cx + 4, cy - 4);
            }
            default -> g.drawPolygon(new int[]{cx, cx - 5, cx + 5}, new int[]{cy - 5, cy + 4, cy + 4}, 3);
        }
    }

    private static void drawLine(Graphics2D g, DoubleUnaryOperator f) {
        int[] cols = IntStream.rangeClosed(PAD, SIZE - PAD)
                .toArray();
        int[] rows = Arrays.stream(cols)
                .map(col -> py(f.applyAsDouble(x(col))))
                .toArray();
        g.setColor(RED);
        g.drawPolyline(cols, rows, cols.length);
    }

    private static void drawLegend(Graphics2D g, String line) {
        g.setColor(BLUE);
        g.drawString("обучающая выборка", PAD + 10, PAD + 20);
        g.setColor(ORANGE);
        g.drawString("тестовая выборка", PAD + 10, PAD + 40);
        g.setColor(RED);
        g.drawString(line, PAD + 10, PAD + 60);
    }

    private static void write(BufferedImage img, File file) {
        try {
            ImageIO.write(img, "png", file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static double x(int col) {
        return xMin + (double) (col - PAD) / (SIZE - 2 * PAD) * (xMax - xMin);
    }

    private static double y(int row) {
        return yMin + (double) (SIZE - PAD - row) / (SIZE - 2 * PAD) * (yMax - yMin);
    }

    private static int px(double x) {
        return (int) (PAD + (x - xMin) / (xMax - xMin) * (SIZE - 2 * PAD));
    }

    private static int py(double y) {
        return (int) (SIZE - PAD - (y - yMin) / (yMax - yMin) * (SIZE - 2 * PAD));
    }
}
