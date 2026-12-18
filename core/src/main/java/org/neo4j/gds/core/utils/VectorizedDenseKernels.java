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
    private static final int FLOAT_LANES = FLOATS.length();
    private static final int DOUBLE_LANES = DOUBLES.length();

    private VectorizedDenseKernels() {}

    static boolean isSupported() {
        return FLOATS.vectorBitSize() >= 256;
    }

    static float sumSquareDelta(float[] vector1, float[] vector2, int len) {
        if (len < FLOAT_LANES) {
            return Intersections.scalarSumSquareDelta(vector1, vector2, len);
        }
        var sum0 = FloatVector.zero(FLOATS);
        var sum1 = FloatVector.zero(FLOATS);
        int i = 0;
        for (; i <= len - 2 * FLOAT_LANES; i += 2 * FLOAT_LANES) {
            var delta0 = FloatVector.fromArray(FLOATS, vector1, i).sub(FloatVector.fromArray(FLOATS, vector2, i));
            var delta1 = FloatVector.fromArray(FLOATS, vector1, i + FLOAT_LANES)
                .sub(FloatVector.fromArray(FLOATS, vector2, i + FLOAT_LANES));
            sum0 = sum0.add(delta0.mul(delta0));
            sum1 = sum1.add(delta1.mul(delta1));
        }
        for (; i <= len - FLOAT_LANES; i += FLOAT_LANES) {
            var delta = FloatVector.fromArray(FLOATS, vector1, i).sub(FloatVector.fromArray(FLOATS, vector2, i));
            sum0 = sum0.add(delta.mul(delta));
        }
        float result = sum0.add(sum1).reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            float delta = vector1[i] - vector2[i];
            result += delta * delta;
        }
        return result;
    }

    static double sumSquareDelta(double[] vector1, double[] vector2, int len) {
        if (len < DOUBLE_LANES) {
            return Intersections.scalarSumSquareDelta(vector1, vector2, len);
        }
        var sum0 = DoubleVector.zero(DOUBLES);
        var sum1 = DoubleVector.zero(DOUBLES);
        int i = 0;
        for (; i <= len - 2 * DOUBLE_LANES; i += 2 * DOUBLE_LANES) {
            var delta0 = DoubleVector.fromArray(DOUBLES, vector1, i).sub(DoubleVector.fromArray(DOUBLES, vector2, i));
            var delta1 = DoubleVector.fromArray(DOUBLES, vector1, i + DOUBLE_LANES)
                .sub(DoubleVector.fromArray(DOUBLES, vector2, i + DOUBLE_LANES));
            sum0 = sum0.add(delta0.mul(delta0));
            sum1 = sum1.add(delta1.mul(delta1));
        }
        for (; i <= len - DOUBLE_LANES; i += DOUBLE_LANES) {
            var delta = DoubleVector.fromArray(DOUBLES, vector1, i).sub(DoubleVector.fromArray(DOUBLES, vector2, i));
            sum0 = sum0.add(delta.mul(delta));
        }
        double result = sum0.add(sum1).reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            double delta = vector1[i] - vector2[i];
            result += delta * delta;
        }
        return result;
    }
}
