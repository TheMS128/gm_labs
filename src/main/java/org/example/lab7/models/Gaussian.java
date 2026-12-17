package org.example.lab7.models;

import org.example.utils.models.Point;

public record Gaussian(int k, Point mean, Matrix covariance, double prior) {

    public Conic discriminant() {
        return Conic.quadraticForm(mean, covariance.inverse())
                .times(-1)
                .plus(-Math.log(covariance.det()) + 2 * Math.log(prior));
    }
}
