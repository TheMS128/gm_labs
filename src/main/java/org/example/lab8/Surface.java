package org.example.lab8;

import java.util.function.DoubleBinaryOperator;

public enum Surface implements DoubleBinaryOperator {

    SUM_OF_SQUARES("x^2 + y^2", (x, y) -> x * x + y * y),
    DIFFERENCE_OF_SQUARES("x^2 - y^2", (x, y) -> x * x - y * y),
    EXP("e^(x - y)", (x, y) -> Math.exp(x - y)),
    LOG("2ln(1 + x^4 + y^4)", (x, y) -> 2 * Math.log(1 + Math.pow(x, 4) + Math.pow(y, 4))),
    SIN("3y·sin(x)", (x, y) -> 3 * y * Math.sin(x));

    private final String formula;
    private final DoubleBinaryOperator f;

    Surface(String formula, DoubleBinaryOperator f) {
        this.formula = formula;
        this.f = f;
    }

    public String formula() {
        return formula;
    }

    @Override
    public double applyAsDouble(double x, double y) {
        return f.applyAsDouble(x, y);
    }
}
