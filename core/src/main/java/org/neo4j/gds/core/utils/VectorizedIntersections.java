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

import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Sorted-set intersection cardinality on top of the incubating Vector API.
 * <p>
 * Must only be loaded when the {@code jdk.incubator.vector} module is resolved;
 * {@link Intersections} guards every reference to this class.
 */
final class VectorizedIntersections {

    private static final VectorSpecies<Long> SPECIES = LongVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();

    /**
     * Above this length ratio, galloping (cost ~ shorter * log(ratio)) beats walking the longer array.
     */
    private static final int GALLOP_RATIO = 32;

    private VectorizedIntersections() {}

    static boolean isSupported() {
        return SPECIES.vectorBitSize() >= 256;
    }

    /**
     * Same result as {@link Intersections#intersectionArraysWithLength} for sorted inputs, including inputs
     * with repeated values: every kernel below counts the multiset intersection (sum of the minimum
     * multiplicities), so neither the argument order nor the kernel choice changes the result.
     * Inputs long enough for the block kernel that are not strictly increasing are handed to the scalar
     * loop in their original argument order, so they also get exactly its result.
     */
    static long intersection(long[] targets1, int len1, long[] targets2, int len2) {
        return len1 <= len2
            ? intersectionShorterFirst(targets1, len1, targets2, len2, false)
            : intersectionShorterFirst(targets2, len2, targets1, len1, true);
    }

    private static long intersectionShorterFirst(
        long[] shorter,
        int lenShorter,
        long[] longer,
        int lenLonger,
        boolean swapped
    ) {
        if (lenShorter == 0) {
            return 0;
        }
        if (lenLonger / lenShorter >= GALLOP_RATIO) {
            return gallop(shorter, lenShorter, longer, lenLonger);
        }
        if (lenShorter < LANES) {
            return scan(shorter, 0, lenShorter, longer, 0, lenLonger, 0);
        }
        if (!isStrictlyIncreasing(shorter, lenShorter) || !isStrictlyIncreasing(longer, lenLonger)) {
            return swapped
                ? Intersections.scalarIntersectionArraysWithLength(longer, shorter, lenLonger, lenShorter)
                : Intersections.scalarIntersectionArraysWithLength(shorter, longer, lenShorter, lenLonger);
        }
        return blockIntersection(shorter, lenShorter, longer, lenLonger);
    }

    /**
     * Requires strictly increasing inputs. Walks both arrays one vector block at a time; a block lying
     * entirely below the other block is skipped, otherwise all its lanes are compared against all lanes
     * of the other block and whichever block has the smaller maximum is advanced.
     */
    private static long blockIntersection(long[] a, int lenA, long[] b, int lenB) {
        int i = 0;
        int j = 0;
        long intersection = 0;
        while (i <= lenA - LANES && j <= lenB - LANES) {
            long maxA = a[i + LANES - 1];
            long maxB = b[j + LANES - 1];
            if (maxB < a[i]) {
                j += LANES;
                continue;
            }
            if (maxA < b[j]) {
                i += LANES;
                continue;
            }
            var va = LongVector.fromArray(SPECIES, a, i);
            intersection += intersectMask(va, b, j).trueCount();
            i += maxA <= maxB ? LANES : 0;
            j += maxB <= maxA ? LANES : 0;
        }
        return lenA - i < LANES
            ? scan(a, i, lenA, b, j, lenB, intersection)
            : scan(b, j, lenB, a, i, lenA, intersection);
    }

    /**
     * Lanes of {@code va} that are equal to any of b[j..j+LANES).
     */
    private static VectorMask<Long> intersectMask(LongVector va, long[] b, int j) {
        var mask = va.compare(VectorOperators.EQ, b[j]);
        for (int k = 1; k < LANES; k++) {
            mask = mask.or(va.compare(VectorOperators.EQ, b[j + k]));
        }
        return mask;
    }

    /**
     * For each value of the short a[i..lenA), advances through b[j..lenB) a whole block at a time while
     * the block's last value is smaller, then lands on the first value that is not smaller with one vector
     * compare; a match consumes that value of b.
     */
    private static long scan(long[] a, int i, int lenA, long[] b, int j, int lenB, long intersection) {
        for (; i < lenA; i++) {
            long value = a[i];
            while (j <= lenB - LANES && b[j + LANES - 1] < value) {
                j += LANES;
            }
            if (j <= lenB - LANES) {
                j += LongVector.fromArray(SPECIES, b, j).compare(VectorOperators.LT, value).trueCount();
            } else {
                while (j < lenB && b[j] < value) {
                    j++;
                }
                if (j == lenB) {
                    break;
                }
            }
            if (b[j] == value) {
                intersection++;
                j++;
            }
        }
        return intersection;
    }

    /**
     * For each value of {@code shorter}, exponential then binary search in {@code longer} for the first
     * value that is not smaller; a match consumes that value of {@code longer}.
     */
    private static long gallop(long[] shorter, int lenShorter, long[] longer, int lenLonger) {
        long intersection = 0;
        int position = 0;
        for (int i = 0; i < lenShorter && position < lenLonger; i++) {
            long value = shorter[i];
            if (longer[position] < value) {
                int low = position;
                int high = position + 1;
                int step = 1;
                while (high < lenLonger && longer[high] < value) {
                    low = high;
                    step <<= 1;
                    high = low + step;
                }
                high = Math.min(high, lenLonger);
                int first = low + 1;
                while (first < high) {
                    int mid = (first + high) >>> 1;
                    if (longer[mid] < value) {
                        first = mid + 1;
                    } else {
                        high = mid;
                    }
                }
                position = first;
                if (position == lenLonger) {
                    break;
                }
            }
            if (longer[position] == value) {
                intersection++;
                position++;
            }
        }
        return intersection;
    }

    private static boolean isStrictlyIncreasing(long[] values, int len) {
        if (len <= LANES) {
            for (int k = 0; k < len - 1; k++) {
                if (values[k] >= values[k + 1]) {
                    return false;
                }
            }
            return true;
        }
        for (int k = 0; k < len - LANES; k += LANES) {
            if (notBelowNext(values, k).anyTrue()) {
                return false;
            }
        }
        return !notBelowNext(values, len - 1 - LANES).anyTrue();
    }

    private static VectorMask<Long> notBelowNext(long[] values, int k) {
        var current = LongVector.fromArray(SPECIES, values, k);
        var next = LongVector.fromArray(SPECIES, values, k + 1);
        return current.compare(VectorOperators.GE, next);
    }
}
