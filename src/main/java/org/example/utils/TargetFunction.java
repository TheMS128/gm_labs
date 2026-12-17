package org.example.utils;

import java.util.function.DoubleUnaryOperator;

public enum TargetFunction implements DoubleUnaryOperator {

    SQUARE("x^2", x -> x * x),
    NEGATIVE_CUBE("-x^3", x -> -x * x * x),
    EXP("e^x", Math::exp),
    LOG("2ln(1 + x)", x -> 2 * Math.log(1 + x)),
    SIN("3sin(x)", x -> 3 * Math.sin(x));

    private final String formula;
    private final DoubleUnaryOperator f;

    TargetFunction(String formula, DoubleUnaryOperator f) {
        this.formula = formula;
        this.f = f;
    }

    public String formula() {
        return formula;
    }

    @Override
    public double applyAsDouble(double x) {
        return f.applyAsDouble(x);
    }
}
