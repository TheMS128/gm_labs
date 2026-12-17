package org.example.utils.models;

public record LabeledPoint(double x, double y, int k) {

    public Point point() {
        return new Point(x, y);
    }
}
