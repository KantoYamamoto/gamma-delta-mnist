// Training only. Each candidate has 10 integer weights in [-64, 64].
// For each class pair, precompute the loss at all 257 possible differences.
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { OFFSET = 128, SIZE = 257 };

typedef struct {
    double slope, intercept;
} Line;

// Add multiplier * max(0, slope * t + intercept) for integer t in [-128, 128].
// Only record changes in slope and intercept, then take prefix sums below.
static void hinge(Line *diff, float slope, float intercept, float multiplier) {
    float bound = fabsf(slope) * OFFSET;
    if (intercept <= -bound) return;
    if (intercept >= bound || slope < 0) {
        diff[0].slope += slope * multiplier;
        diff[0].intercept += intercept * multiplier;
        if (intercept >= bound) return;
    }
    int start = (int)(OFFSET - intercept / slope) + 1;
    if (start >= SIZE) return;
    int sign = slope < 0 ? -1 : 1;
    diff[start].slope += sign * slope * multiplier;
    diff[start].intercept += sign * intercept * multiplier;
}

void losses(int n, int m, const uint8_t *labels, const float *scores,
            const float *column, const int8_t *book, float margin,
            float cutoff, float discount, float *loss) {
    Line diff[10][10][SIZE] = {0};
    for (int i = 0; i < n; ++i, scores += 10) {
        int t = labels[i];
        float a = column[i];
        for (int j = 0; j < 10; j++) {
            if (t == j) continue;
            float b = scores[j] - scores[t];
            if (b + margin <= -fabsf(a) * OFFSET) continue;
            Line *row = t < j ? diff[t][j] : diff[j][t];
            float slope = t < j ? a : -a;
            hinge(row, slope, b + margin, 1);
            if (discount > 0) hinge(row, slope, b - cutoff, -discount);
        }
    }

    memset(loss, 0, sizeof(float) * m);
    for (int i = 0; i < 10; ++i) {
        for (int j = i + 1; j < 10; ++j) {
            double slope = 0, intercept = 0;
            float cost[SIZE];
            for (int k = 0; k < SIZE; ++k) {
                slope += diff[i][j][k].slope;
                intercept += diff[i][j][k].intercept;
                cost[k] = slope * (k - OFFSET) + intercept;
            }
            for (int k = 0; k < m; ++k)
                loss[k] += cost[book[j * m + k] - book[i * m + k] + OFFSET];
        }
    }
}
