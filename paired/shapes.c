// Descriptor for one image. Caller provides a zeroed array of 25 x 15 floats.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static void describe(const uint8_t *image, float *output) {
    double mass = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < 784; ++i) {
        double ink = image[i], x = i % 28, y = i / 28;
        mass += ink;
        mx += ink * x;
        my += ink * y;
        xx += ink * x * x;
        xy += ink * x * y;
        yy += ink * y * y;
    }
    if (!mass) return;
    mx /= mass;
    my /= mass;
    xx = xx / mass - mx * mx;
    yy = fmax(1, yy / mass - my * my);
    xy = xy / mass - mx * my;
    double slant = xy / yy;
    double height = sqrt(yy);
    double width = sqrt(fmax(2.35 * 2.35, xx - slant * (2 * xy - slant * yy)));

    // Maximum ink encountered on each of eight rays from a background pixel.
    const int step[] = {1, 29, 28, 27, -1, -29, -28, -27};
    uint8_t ray[784][8] = {0};
    for (int k = 0; k < 8; k++) {
        for (int i = 0; i < 784; i++) {
            int j = step[k] > 0 ? 783 - i : i;
            int next = j + step[k];
            if (next < 0 || next >= 784 || abs(next % 28 - j % 28) > 1) continue;
            ray[j][k] = image[next] > ray[next][k] ? image[next] : ray[next][k];
        }
    }

    for (int i = 29; i < 755; ++i) {
        if (i % 28 == 0 || i % 28 == 27) continue;
        double y = i / 28 - my, x = i % 28 - mx - slant * y;
        double u = 2 + (x / width) * 1.4, v = 2 + (y / height) * 1.4;
        if (u < -1 || u >= 5 || v < -1 || v >= 5) continue;

        // Deskew both positions and normal vectors. Interpolate between angles.
        const uint8_t *p = image + i;
        double dx = p[1] - p[-1] + .25 * (p[-27] + p[29] - p[-29] - p[27]);
        double dy = p[28] - p[-28] + .25 * (p[27] + p[29] - p[-29] - p[-27]);
        dy = (dy + slant * dx) * height;
        dx *= width;
        double magnitude = sqrt(dx * dx + dy * dy);
        double angle = atan2(dy, dx) * 6 / 3.141592653589793;
        int bin = (int)floor(angle);
        double fraction = angle - bin;
        bin = (bin + 6) % 6;

        double background = 1 - *p / 255., vote[9] = {0};
        if (background > 0) {
            int count = 0;
            for (int k = 0; k < 8; k++) count += ray[i][k] >= 96;
            if (count >= 4) {
                double closed = count / 8.;
                vote[8] = background * pow(closed, 4);
                for (int k = 0; k < 8; k++)
                    vote[k] = background * (1 - ray[i][k] / 255.) * (closed * closed);
            }
        }
        for (int t = 0; t < 4; ++t) {
            int col = (int)floor(u) + t % 2, row = (int)floor(v) + t / 2;
            if (col < 0 || col >= 5 || row < 0 || row >= 5) continue;
            double weight = (1 - fabs(col - u)) * (1 - fabs(row - v));
            float *out = output + (row * 5 + col) * 15;
            out[bin] += weight * magnitude * (1 - fraction);
            out[(bin + 1) % 6] += weight * magnitude * fraction;
            for (int k = 0; k < 9; k++) out[k + 6] += weight * vote[k];
        }
    }
}

void features(int count, const uint8_t *images, float *out) {
    for (int i = 0; i < count; i++)
        describe(images + 784 * i, out + 375 * i);
}
