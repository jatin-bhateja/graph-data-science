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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.SplittableRandom;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.offset;
import static org.assertj.core.api.Assumptions.assumeThat;

class VectorizedDenseKernelsTest {

    private static final int MAX_LENGTH = 300;

    @Test
    void usesVectorApiWhenModuleIsPresent() {
        boolean modulePresent = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
        assertThat(Intersections.isDenseVectorized())
            .isEqualTo(modulePresent && VectorizedDenseKernels.isSupported());
    }

    @ParameterizedTest
    @ValueSource(longs = {4, 404, 8080})
    void dotProductMatchesScalar(long seed) {
        assumeThat(Intersections.isDenseVectorized()).isTrue();
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 5_000; iteration++) {
            int len = random.nextInt(MAX_LENGTH + 1);
            var floats1 = randomFloats(random, len + random.nextInt(4));
            var floats2 = randomFloats(random, floats1.length);
            float magnitude = 0;
            for (int i = 0; i < len; i++) {
                magnitude += Math.abs(floats1[i] * floats2[i]);
            }
            assertThat(VectorizedDenseKernels.dotProduct(floats1, floats2, len))
                .isCloseTo(Intersections.scalarDotProduct(floats1, floats2, len), offset(1e-5f * magnitude));
        }
    }

    @Test
    void shortInputsMatchScalarExactly() {
        assumeThat(Intersections.isDenseVectorized()).isTrue();
        var random = new SplittableRandom(7);
        for (int len = 0; len < 8; len++) {
            var floats1 = randomFloats(random, len);
            var floats2 = randomFloats(random, len);
            assertThat(VectorizedDenseKernels.dotProduct(floats1, floats2, len))
                .isEqualTo(Intersections.scalarDotProduct(floats1, floats2, len));
        }
    }

    @Test
    void publicEntryPointUsesTheSelectedImplementation() {
        var random = new SplittableRandom(99);
        var floats1 = randomFloats(random, 128);
        var floats2 = randomFloats(random, 128);
        if (Intersections.isDenseVectorized()) {
            assertThat(Intersections.dotProduct(floats1, floats2, 128))
                .isEqualTo(VectorizedDenseKernels.dotProduct(floats1, floats2, 128));
        } else {
            assertThat(Intersections.dotProduct(floats1, floats2, 128))
                .isEqualTo(Intersections.scalarDotProduct(floats1, floats2, 128));
        }
    }

    static float[] randomFloats(SplittableRandom random, int length) {
        var values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = (float) (random.nextDouble(-1, 1) * Math.pow(10, random.nextInt(-3, 4)));
        }
        return values;
    }
}
