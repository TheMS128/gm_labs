package org.example.lab7.models;

import org.example.utils.models.Point;

public record Conic(double a, double b, double c, double d, double e, double f) {

    public static Conic quadraticForm(Point mean, Matrix s) {
        double mx = mean.x(), my = mean.y();
        return new Conic(
                s.a(),
                s.b() + s.c(),
                s.d(),
                -2 * s.a() * mx - (s.b() + s.c()) * my,
                -(s.b() + s.c()) * mx - 2 * s.d() * my,
                s.a() * mx * mx + (s.b() + s.c()) * mx * my + s.d() * my * my);
    }

    public double value(Point p) {
        return a * p.x() * p.x() + b * p.x() * p.y() + c * p.y() * p.y() + d * p.x() + e * p.y() + f;
    }

    public Conic times(double k) {
        return new Conic(k * a, k * b, k * c, k * d, k * e, k * f);
    }

    public Conic plus(double k) {
        return new Conic(a, b, c, d, e, f + k);
    }

    public Conic minus(Conic other) {
        return new Conic(a - other.a, b - other.b, c - other.c, d - other.d, e - other.e, f - other.f);
    }

    @Override
    public String toString() {
        return "%.4f·x² %+.4f·xy %+.4f·y² %+.4f·x %+.4f·y %+.4f = 0".formatted(a, b, c, d, e, f);
    }
}
