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
    private static final int FLOAT_LANES = FLOATS.length();

    private VectorizedDenseKernels() {}

    static boolean isSupported() {
        return FLOATS.vectorBitSize() >= 256;
    }

    static float dotProduct(float[] vector1, float[] vector2, int len) {
        if (len < FLOAT_LANES) {
            return Intersections.scalarDotProduct(vector1, vector2, len);
        }
        var sum0 = FloatVector.zero(FLOATS);
        var sum1 = FloatVector.zero(FLOATS);
        int i = 0;
        for (; i <= len - 2 * FLOAT_LANES; i += 2 * FLOAT_LANES) {
            sum0 = sum0.add(FloatVector.fromArray(FLOATS, vector1, i).mul(FloatVector.fromArray(FLOATS, vector2, i)));
            sum1 = sum1.add(FloatVector.fromArray(FLOATS, vector1, i + FLOAT_LANES)
                .mul(FloatVector.fromArray(FLOATS, vector2, i + FLOAT_LANES)));
        }
        for (; i <= len - FLOAT_LANES; i += FLOAT_LANES) {
            sum0 = sum0.add(FloatVector.fromArray(FLOATS, vector1, i).mul(FloatVector.fromArray(FLOATS, vector2, i)));
        }
        float result = sum0.add(sum1).reduceLanes(VectorOperators.ADD);
        for (; i < len; i++) {
            result += vector1[i] * vector2[i];
        }
        return result;
    }

}
