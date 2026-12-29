// Two operations used by the sketch model. No learned data or labels.
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { N = 28, GRID = 5, CELLS = 25, CHANNELS = 10, POINTS = 33 };

static float pixel(const uint8_t *p, int x, int y) {
    return x < 0 || y < 0 || x >= N || y >= N ? 0 : p[y*N+x] / 255.f;
}

// Work in coordinates where the ink is centered, horizontal shear is removed,
// and one standard deviation spans six samples on either axis.
static void normalize(const uint8_t *src, float image[N][N]) {
    float mass = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < N*N; i++) {
        float x = i % N, y = i / N, a = src[i] / 255.f;
        mass += a;
        mx += a*x;
        my += a*y;
        xx += a*x*x;
        xy += a*x*y;
        yy += a*y*y;
    }
    if (mass == 0) return;
    float cx = mx/mass, cy = my/mass;
    float sy = sqrtf(fmaxf(1, yy/mass - cy*cy));
    float slope = (xy/mass - cx*cy) / (sy*sy);
    float sx = sqrtf(fmaxf(2.1f*2.1f, xx/mass - cx*cx - slope*slope*sy*sy));
    for (int row = 0; row < N; row++) {
        float y = (row-13.5f)/6*sy + cy;
        for (int col = 0; col < N; col++) {
            float x = (col-13.5f)/6*sx + cx + slope*(y-cy);
            int i = floorf(x), j = floorf(y);
            float u = x-i, v = y-j;
            float a = (1-u)*pixel(src,i,j) + u*pixel(src,i+1,j);
            float b = (1-u)*pixel(src,i,j+1) + u*pixel(src,i+1,j+1);
            image[row][col] = fminf(1, (1-v)*a + v*b);
        }
    }
}

static void vote(float *out, float x, float y, const float *values) {
    int u = floorf(x), v = floorf(y);
    for (int row = v; row <= v+1; row++) {
        if (row < 0 || row >= GRID) continue;
        for (int col = u; col <= u+1; col++) {
            if (col < 0 || col >= GRID) continue;
            float weight = (1-fabsf(row-y)) * (1-fabsf(col-x));
            for (int k = 0; k < CHANNELS; k++)
                out[k*CELLS + row*GRID + col] += weight * values[k];
        }
    }
}

static void describe(const uint8_t *src, float *out) {
    float ink[N][N] = {0}, ray[N][N][4];
    normalize(src, ink);
    // Maximum ink encountered going left, up, right or down.
    for (int i = 0; i < N; i++) {
        float left = 0, up = 0, right = 0, down = 0;
        for (int j = 0; j < N; j++) {
            int r = N-1-j;
            ray[i][j][0] = left = fmaxf(left, ink[i][j]);
            ray[j][i][1] = up = fmaxf(up, ink[j][i]);
            ray[i][r][2] = right = fmaxf(right, ink[i][r]);
            ray[r][i][3] = down = fmaxf(down, ink[r][i]);
        }
    }
    memset(out, 0, CHANNELS*CELLS*sizeof(float));
    for (int y = 1; y < N-1; y++) {
        for (int x = 1; x < N-1; x++) {
            float dx = ink[y][x+1]-ink[y][x-1], dy = ink[y+1][x]-ink[y-1][x];
            float a = fabsf(dx), b = fabsf(dy);
            float f[CHANNELS] = {fmaxf(0,a-b), 0, fmaxf(0,b-a), 0, ink[y][x]};
            f[dx*dy < 0 ? 1 : 3] = fminf(a,b)*sqrtf(2);
            const float *q = ray[y][x];
            f[5] = (1-ink[y][x])*q[0]*q[1]*q[2]*q[3];
            for (int k = 0; k < 4; k++)
                f[6+k] = (1-q[k])*q[(k+1)%4]*q[(k+2)%4]*q[(k+3)%4];
            vote(out, (x-13.5f)/(6*.78f)+2, (y-13.5f)/(6*.78f)+2, f);
        }
    }
}

void features(int n, const uint8_t *images, float *out) {
    for (int i = 0; i < n; i++)
        describe(images + i*N*N, out + i*CHANNELS*CELLS);
}

// Antialiased round nib. Distance is measured to the closest point of a segment.
static void draw(const float *path, uint8_t *dst) {
    float left = INFINITY, right = -INFINITY, top = INFINITY, bottom = -INFINITY;
    for (int i = 0; i < POINTS; i++) {
        left = fminf(left, path[2*i]);
        right = fmaxf(right, path[2*i]);
        top = fminf(top, path[2*i+1]);
        bottom = fmaxf(bottom, path[2*i+1]);
    }
    float extent = fmaxf(1e-4f, fmaxf(right-left,bottom-top));
    float sx = 17 / fmaxf(right-left,extent*.78f);
    float sy = 17 / fmaxf(bottom-top,extent*.6f);
    float px = 0, py = 0;
    memset(dst, 0, N*N);
    for (int i = 0; i < POINTS; i++) {
        float x = 13.5f + (path[2*i]-(left+right)/2)*sx;
        float y = 13.5f + (path[2*i+1]-(top+bottom)/2)*sy;
        if (i) {
            float dx = x-px, dy = y-py;
            float denom = 1 / (dx*dx + dy*dy + 1e-8f);
            // The path stays within [5,22], so this padding stays inside 28x28.
            for (int r = (int)fminf(py,y)-2; r <= fmaxf(py,y)+2; r++) {
                for (int c = (int)fminf(px,x)-2; c <= fmaxf(px,x)+2; c++) {
                    float s = ((c-px)*dx + (r-py)*dy)*denom;
                    s = fmaxf(0, fminf(1,s));
                    float u = c-px-dx*s, v = r-py-dy*s;
                    float alpha = (1.85f-sqrtf(u*u+v*v))*255;
                    dst[r*N+c] = (uint8_t)fminf(255, fmaxf(alpha,dst[r*N+c]));
                }
            }
        }
        px = x;
        py = y;
    }
}

void render(int count, const float *paths, uint8_t *images) {
    for (int i = 0; i < count; i++) draw(paths + 2*POINTS*i, images + i*N*N);
}
