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
import static org.assertj.core.api.Assertions.withinPercentage;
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
    @ValueSource(longs = {1, 42, 1337})
    void sumSquareDeltaMatchesScalar(long seed) {
        assumeThat(Intersections.isDenseVectorized()).isTrue();
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 5_000; iteration++) {
            int len = random.nextInt(MAX_LENGTH + 1);
            var floats1 = randomFloats(random, len + random.nextInt(4));
            var floats2 = randomFloats(random, floats1.length);
            assertThat(VectorizedDenseKernels.sumSquareDelta(floats1, floats2, len))
                .isCloseTo(Intersections.scalarSumSquareDelta(floats1, floats2, len), withinPercentage(1e-2));

            var doubles1 = randomDoubles(random, len + random.nextInt(4));
            var doubles2 = randomDoubles(random, doubles1.length);
            assertThat(VectorizedDenseKernels.sumSquareDelta(doubles1, doubles2, len))
                .isCloseTo(Intersections.scalarSumSquareDelta(doubles1, doubles2, len), withinPercentage(1e-10));
        }
    }

    @Test
    void shortInputsMatchScalarExactly() {
        assumeThat(Intersections.isDenseVectorized()).isTrue();
        var random = new SplittableRandom(7);
        for (int len = 0; len < 8; len++) {
            var floats1 = randomFloats(random, len);
            var floats2 = randomFloats(random, len);
            assertThat(VectorizedDenseKernels.sumSquareDelta(floats1, floats2, len))
                .isEqualTo(Intersections.scalarSumSquareDelta(floats1, floats2, len));

            var doubles1 = randomDoubles(random, len);
            var doubles2 = randomDoubles(random, len);
            assertThat(VectorizedDenseKernels.sumSquareDelta(doubles1, doubles2, len))
                .isEqualTo(Intersections.scalarSumSquareDelta(doubles1, doubles2, len));
        }
    }

    @Test
    void sumSquareDeltaPropagatesNonFiniteValues() {
        assumeThat(Intersections.isDenseVectorized()).isTrue();
        for (int position : new int[]{0, 17, 63, 99}) {
            var floats1 = new float[100];
            var floats2 = new float[100];
            var doubles1 = new double[100];
            var doubles2 = new double[100];

            floats1[position] = Float.NaN;
            doubles1[position] = Double.NaN;
            assertThat(VectorizedDenseKernels.sumSquareDelta(floats1, floats2, 100)).isNaN();
            assertThat(VectorizedDenseKernels.sumSquareDelta(doubles1, doubles2, 100)).isNaN();

            floats1[position] = Float.POSITIVE_INFINITY;
            doubles1[position] = Double.POSITIVE_INFINITY;
            assertThat(VectorizedDenseKernels.sumSquareDelta(floats1, floats2, 100)).isEqualTo(Float.POSITIVE_INFINITY);
            assertThat(VectorizedDenseKernels.sumSquareDelta(doubles1, doubles2, 100)).isEqualTo(Double.POSITIVE_INFINITY);
        }
    }

    @Test
    void publicEntryPointsUseTheSelectedImplementation() {
        var random = new SplittableRandom(99);
        var floats1 = randomFloats(random, 128);
        var floats2 = randomFloats(random, 128);
        var doubles1 = randomDoubles(random, 128);
        var doubles2 = randomDoubles(random, 128);
        if (Intersections.isDenseVectorized()) {
            assertThat(Intersections.sumSquareDelta(floats1, floats2))
                .isEqualTo(VectorizedDenseKernels.sumSquareDelta(floats1, floats2, 128));
            assertThat(Intersections.sumSquareDelta(doubles1, doubles2))
                .isEqualTo(VectorizedDenseKernels.sumSquareDelta(doubles1, doubles2, 128));
        } else {
            assertThat(Intersections.sumSquareDelta(floats1, floats2))
                .isEqualTo(Intersections.scalarSumSquareDelta(floats1, floats2, 128));
            assertThat(Intersections.sumSquareDelta(doubles1, doubles2))
                .isEqualTo(Intersections.scalarSumSquareDelta(doubles1, doubles2, 128));
        }
    }

    static float[] randomFloats(SplittableRandom random, int length) {
        var values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = (float) (random.nextDouble(-1, 1) * Math.pow(10, random.nextInt(-3, 4)));
        }
        return values;
    }

    static double[] randomDoubles(SplittableRandom random, int length) {
        var values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = random.nextDouble(-1, 1) * Math.pow(10, random.nextInt(-3, 4));
        }
        return values;
    }
}
