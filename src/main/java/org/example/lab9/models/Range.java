package org.example.lab9.models;

import java.util.List;
import java.util.function.ToDoubleFunction;

public record Range(double min, double max) {

    public static <T> Range of(List<T> items, ToDoubleFunction<T> value) {
        double min = items.stream()
                .mapToDouble(value)
                .min()
                .orElseThrow();
        double max = items.stream()
                .mapToDouble(value)
                .max()
                .orElseThrow();
        return new Range(min, max);
    }

    public double normalize(double value) {
        return (value - min) / (max - min);
    }
}
