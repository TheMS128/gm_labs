package org.example.lab5.models;

import org.example.utils.models.Point;

import java.util.List;

public record Cluster(Point center, List<Point> points) {
}
