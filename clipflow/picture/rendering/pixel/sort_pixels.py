"""Stable segmented pixel sorting in one OpenCL work group per scanline."""

from ctypes import c_float

from clipflow.picture.rendering.pixel.contours import COLOR

# Two local arrays occupy 24 KiB at the longest supported line.
MAX_LENGTH = 2048
_GROUP = 128

_SORT = COLOR + """
__kernel void run(__global float4* out, int W, int H, __global const float4* p,
                  int vertical, int invert, float threshold, float amount, float keep) {
    int tid = get_local_id(0), line = get_group_id(1);
    int n = vertical ? H : W, start = vertical ? line : line*W, stride = vertical ? W : 1;
    __local ulong key[N];
    __local uint segment[N];

    // An inactive pixel starts a segment and sorts first within it.
    for (int i = tid; i < N; i += GROUP) {
        float4 pixel = i < n ? p[start + i*stride] : (float4)(0);
        float3 c = decode(pixel);
        // Keep the CPU dot product order under FP_CONTRACT OFF for stable ties.
        float luma = 0.2126f*c.x + 0.7152f*c.y + 0.0722f*c.z;
        int active = pixel.w > 0 && luma >= threshold;
        segment[i] = active ? 0 : i+1;
        uint bits = as_uint(fabs(luma));
        ulong rank = active ? 1UL + (invert ? ~bits : bits) : 0;
        key[i] = (rank << 11) | (ulong)i;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Inclusive prefix maximum of barrier positions, updating disjoint right halves.
    for (int step = 1; step < N; step *= 2) {
        for (int j = tid; j < N/2; j += GROUP) {
            int base = (j/step)*2*step + step;
            int i = base + j%step;
            segment[i] = max(segment[i], segment[base-1]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = tid; i < N; i += GROUP)
        key[i] |= (ulong)segment[i] << 44;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Bitonic network ordered by segment, brightness and original position.
    for (int span = 2; span <= N; span *= 2) {
        for (int step = span/2; step; step /= 2) {
            for (int j = tid; j < N/2; j += GROUP) {
                int i = 2*j - j%step;
                ulong a = key[i], b = key[i+step];
                if ((a > b) != ((i & span) != 0)) {
                    key[i] = b;
                    key[i+step] = a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (int i = tid; i < n; i += GROUP) {
        int src = key[i] & 2047, dest = start + i*stride;
        float4 pixel = p[dest];
        if (src != i) {
            float3 c = decode(pixel)*keep + decode(p[start + src*stride])*amount;
            pixel = encode(c, pixel.w);
        }
        out[dest] = pixel;
    }
}
"""


def render(card, picture, op):
    """Sort along the sampled axis, padding each line to a power of two."""
    amount = op.params["mix"]
    if not amount:
        return picture.data
    w, h = picture.width, picture.height
    vertical = op.axis == "y"
    length, lines = (h, w) if vertical else (w, h)
    size = max(_GROUP, 1 << (length - 1).bit_length())
    code = card._kernel(("pixel_sort", size), lambda: f"#define N {size}\n#define GROUP {_GROUP}\n" + _SORT)
    out = card.queue.buffer(w * h * 16)
    args = [out, w, h, picture.data, int(vertical), int(op.invert), c_float(op.params["threshold"])]
    card.queue.run(code, [*args, c_float(amount), c_float(1 - amount)], (_GROUP, lines), (_GROUP, 1))
    return out
