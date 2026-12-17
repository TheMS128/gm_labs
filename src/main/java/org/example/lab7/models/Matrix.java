package org.example.lab7.models;

public record Matrix(double a, double b, double c, double d) {

    public double det() {
        return a * d - b * c;
    }

    public Matrix inverse() {
        double det = det();
        return new Matrix(d / det, -b / det, -c / det, a / det);
    }

    @Override
    public String toString() {
        return "((%.6f; %.6f); (%.6f; %.6f))".formatted(a, b, c, d);
    }
}
