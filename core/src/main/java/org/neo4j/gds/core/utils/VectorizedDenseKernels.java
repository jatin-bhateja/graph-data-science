/*
 * Copyright (c) "Neo4j"
 * Neo4j Sweden AB [http://neo4j.com]
 *
 * This file is part of Neo4j.
 *
 * Neo4j is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
package org.neo4j.gds.core.utils;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/**
 * Dense floating-point reductions on top of the incubating Vector API.
 * <p>
 * The JIT does not auto-vectorize these loops because it must preserve the sequential order of a
 * floating-point sum. Here every lane keeps its own partial sum, so results can differ from the scalar
 * loops in the last bits. Inputs shorter than one vector use the scalar loops and match them exactly.
 * <p>
 * Must only be loaded when the {@code jdk.incubator.vector} module is resolved;
 * {@link Intersections} guards every reference to this class.
 */
final class VectorizedDenseKernels {

    private static final VectorSpecies<Float> FLOATS = FloatVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Double> DOUBLES = DoubleVector.SPECIES_PREFERRED;
    /**
     * As many floats as {@link #DOUBLES} has lanes, so they widen into exactly one double vector.
     */
    private static final VectorSpecies<Float> FLOATS_TO_WIDEN = VectorSpecies.of(
        float.class,
        VectorShape.forBitSize(DOUBLES.vectorBitSize() / 2)
    );
    private static final int FLOAT_LANES = FLOATS.length();
    private static final int DOUBLE_LANES = DOUBLES.length();

    private VectorizedDenseKernels() {}

    static boolean isSupported() {
        return FLOATS.vectorBitSize() >= 256;
    }

    static double doubleSumSquareDelta(float[] vector1, float[] vector2, int len) {
        if (len < DOUBLE_LANES) {
            return Intersections.scalarDoubleSumSquareDelta(vector1, vector2, len);
        }
        var sum0 = DoubleVector.zero(DOUBLES);
        var sum1 = DoubleVector.zero(DOUBLES);
        int i = 0;
        for (; i <= len - 2 * DOUBLE_LANES; i += 2 * DOUBLE_LANES) {
            var delta0 = widen(vector1, i).sub(widen(vector2, i));
            var delta1 = widen(vector1, i + DOUBLE_LANES).sub(widen(vector2, i + DOUBLE_LANES));
            sum0 = sum0.add(delta0.mul(delta0));
            sum1 = sum1.add(delta1.mul(delta1));
        }
        for (; i <= len - DOUBLE_LANES; i += DOUBLE_LANES) {
            var delta = widen(vector1, i).sub(widen(vector2, i));
            sum0 = sum0.add(delta.mul(delta));
        }
        double result = sum0.add(sum1).reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            double delta = (double) vector1[i] - vector2[i];
            result += delta * delta;
        }
        return result;
    }

    private static DoubleVector widen(float[] vector, int offset) {
        return (DoubleVector) FloatVector.fromArray(FLOATS_TO_WIDEN, vector, offset)
            .convertShape(VectorOperators.F2D, DOUBLES, 0);
    }

    static float cosine(float[] vector1, float[] vector2, int len) {
        if (len < FLOAT_LANES) {
            return Intersections.scalarCosine(vector1, vector2, len);
        }
        var dotProducts = FloatVector.zero(FLOATS);
        var xLengths = FloatVector.zero(FLOATS);
        var yLengths = FloatVector.zero(FLOATS);
        int i = 0;
        for (; i <= len - FLOAT_LANES; i += FLOAT_LANES) {
            var weights1 = FloatVector.fromArray(FLOATS, vector1, i);
            var weights2 = FloatVector.fromArray(FLOATS, vector2, i);
            dotProducts = dotProducts.add(weights1.mul(weights2));
            xLengths = xLengths.add(weights1.mul(weights1));
            yLengths = yLengths.add(weights2.mul(weights2));
        }
        float dotProduct = dotProducts.reduceLanes(VectorOperators.ADD);
        float xLength = xLengths.reduceLanes(VectorOperators.ADD);
        float yLength = yLengths.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            float weight1 = vector1[i];
            float weight2 = vector2[i];
            dotProduct += weight1 * weight2;
            xLength += weight1 * weight1;
            yLength += weight2 * weight2;
        }
        return (float) (dotProduct / Math.sqrt(xLength * yLength));
    }

    static double cosine(double[] vector1, double[] vector2, int len) {
        if (len < DOUBLE_LANES) {
            return Intersections.scalarCosine(vector1, vector2, len);
        }
        var dotProducts = DoubleVector.zero(DOUBLES);
        var xLengths = DoubleVector.zero(DOUBLES);
        var yLengths = DoubleVector.zero(DOUBLES);
        int i = 0;
        for (; i <= len - DOUBLE_LANES; i += DOUBLE_LANES) {
            var weights1 = DoubleVector.fromArray(DOUBLES, vector1, i);
            var weights2 = DoubleVector.fromArray(DOUBLES, vector2, i);
            dotProducts = dotProducts.add(weights1.mul(weights2));
            xLengths = xLengths.add(weights1.mul(weights1));
            yLengths = yLengths.add(weights2.mul(weights2));
        }
        double dotProduct = dotProducts.reduceLanes(VectorOperators.ADD);
        double xLength = xLengths.reduceLanes(VectorOperators.ADD);
        double yLength = yLengths.reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            double weight1 = vector1[i];
            double weight2 = vector2[i];
            dotProduct += weight1 * weight2;
            xLength += weight1 * weight1;
            yLength += weight2 * weight2;
        }
        return dotProduct / Math.sqrt(xLength * yLength);
    }
}
