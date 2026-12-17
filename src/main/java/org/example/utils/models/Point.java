package org.example.utils.models;

public record Point(double x, double y) {

    public Point minus(Point other) {
        return new Point(x - other.x, y - other.y);
    }

    public double distance(Point other) {
        return Math.sqrt((x - other.x) * (x - other.x) + (y - other.y) * (y - other.y));
    }

    @Override
    public String toString() {
        return "(%.4f; %.4f)".formatted(x, y);
    }
}
