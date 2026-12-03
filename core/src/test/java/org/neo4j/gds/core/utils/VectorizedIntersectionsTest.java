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

import java.util.Arrays;
import java.util.SplittableRandom;

import static org.assertj.core.api.Assertions.assertThat;

class VectorizedIntersectionsTest {

    @Test
    void usesVectorApiWhenModuleIsPresent() {
        boolean modulePresent = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
        assertThat(Intersections.isVectorized())
            .isEqualTo(modulePresent && VectorizedIntersections.isSupported());
    }

    @ParameterizedTest
    @ValueSource(longs = {1, 42, 1337})
    void matchesScalarOnRandomSets(long seed) {
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 20_000; iteration++) {
            int maxLength = iteration % 10 == 0 ? 2_000 : 100;
            var a = randomSortedSet(random, random.nextInt(maxLength));
            var b = overlapping(random, a, random.nextInt(maxLength));
            assertSameAsScalar(a, b);
            assertSameAsScalar(b, a);
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {7, 99})
    void matchesScalarWhenInputsContainRepeatedValues(long seed) {
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 10_000; iteration++) {
            var a = withRepeatedValues(random, randomSortedSet(random, 2 + random.nextInt(200)));
            var b = withRepeatedValues(random, overlapping(random, a, 2 + random.nextInt(200)));
            assertSameAsScalar(a, b);
            assertSameAsScalar(b, a);
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {3, 2026})
    void matchesScalarOnSkewedLengths(long seed) {
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 5_000; iteration++) {
            int shortLength = random.nextInt(40);
            int longLength = shortLength * (8 + random.nextInt(300)) + random.nextInt(50);
            var a = randomSortedSet(random, shortLength);
            var b = overlapping(random, a, longLength);
            assertSameAsScalar(a, b);
            assertSameAsScalar(b, a);
            assertSameAsScalar(withRepeatedValues(random, a), withRepeatedValues(random, b));
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {5, 1234})
    void matchesScalarOnUnsortedInputsOfComparableLength(long seed) {
        var random = new SplittableRandom(seed);
        for (int iteration = 0; iteration < 5_000; iteration++) {
            var a = random.longs(16 + random.nextInt(200), 0, 1337).toArray();
            var b = random.longs(16 + random.nextInt(200), 0, 1337).toArray();
            assertSameAsScalar(a, b);
            assertSameAsScalar(b, a);
            assertSameAsScalar(a, a.clone());
        }
    }

    @Test
    void matchesScalarForAllSmallLengths() {
        var random = new SplittableRandom(0);
        for (int lengthA = 0; lengthA <= 40; lengthA++) {
            for (int lengthB = 0; lengthB <= 40; lengthB++) {
                for (int repetition = 0; repetition < 20; repetition++) {
                    var a = randomSortedSet(random, lengthA);
                    var b = overlapping(random, a, lengthB);
                    assertSameAsScalar(a, b);
                }
            }
        }
    }

    @Test
    void handlesExtremeValues() {
        long[] a = {Long.MIN_VALUE, Long.MIN_VALUE + 1, -2, -1, 0, 1, 2, Long.MAX_VALUE - 1, Long.MAX_VALUE};
        long[] b = {Long.MIN_VALUE, -3, -1, 1, 3, 5, 7, 9, Long.MAX_VALUE};
        assertSameAsScalar(a, b);
        assertThat(Intersections.intersection3(a, b)).isEqualTo(4);
    }

    private static void assertSameAsScalar(long[] a, long[] b) {
        assertThat(Intersections.intersection3(a, b))
            .as("intersection3(%s, %s)", Arrays.toString(a), Arrays.toString(b))
            .isEqualTo(Intersections.scalarIntersection3(a, b));
        if (a.length > 0 && b.length > 0) {
            int len1 = a.length - 1;
            int len2 = b.length - 1;
            assertThat(Intersections.intersectionArraysWithLength(a, b, len1, len2))
                .as("intersectionArraysWithLength(%s, %s, %d, %d)", Arrays.toString(a), Arrays.toString(b), len1, len2)
                .isEqualTo(Intersections.scalarIntersectionArraysWithLength(a, b, len1, len2));
        }
    }

    private static long[] randomSortedSet(SplittableRandom random, int length) {
        var values = new long[length];
        long value = random.nextLong(-1_000_000, 1_000_000);
        int maxGap = random.nextBoolean() ? 3 : 1_000;
        for (int i = 0; i < length; i++) {
            value += 1 + random.nextInt(maxGap);
            values[i] = value;
        }
        return values;
    }

    /** A sorted set of the given length sharing a random fraction of its values with {@code base}. */
    private static long[] overlapping(SplittableRandom random, long[] base, int length) {
        var values = randomSortedSet(random, length);
        if (base.length > 0) {
            int shared = random.nextInt(Math.min(base.length, length) + 1);
            for (int i = 0; i < shared; i++) {
                values[random.nextInt(length)] = base[random.nextInt(base.length)];
            }
        }
        return Arrays.stream(values).sorted().distinct().toArray();
    }

    private static long[] withRepeatedValues(SplittableRandom random, long[] sorted) {
        if (sorted.length < 2) {
            return sorted;
        }
        var values = sorted.clone();
        int repeats = 1 + random.nextInt(Math.max(1, values.length / 8));
        for (int i = 0; i < repeats; i++) {
            int position = 1 + random.nextInt(values.length - 1);
            values[position] = values[position - 1];
        }
        return values;
    }
}
