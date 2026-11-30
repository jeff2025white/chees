# Two-perspective value net. Red and black each have an accumulator.
# Squares are oriented so the viewer's back rank is row 9, and both sides
# share one embedding. A symmetric position therefore scores 0 before tempo.
# VALUE_SIDE is added only to the side about to move.
# HIDDEN must match engine/value_net.py.

cdef enum:
    VALUE_H = 128
    VALUE_NFEAT = 1261
    VALUE_SIDE = 1260


cdef float VALUE_EMBED[VALUE_NFEAT * VALUE_H]
cdef float VALUE_OUT[VALUE_H]
cdef float VALUE_BIAS
cdef bint VALUE_READY = False


cdef inline int value_psq(int sq, int viewer_black) noexcept nogil:
    cdef int row, col
    if viewer_black == 0:
        return sq
    row = sq // 9
    col = sq % 9
    return (9 - row) * 9 + col


cdef inline int value_feature(int piece, int sq, int viewer_black) noexcept nogil:
    cdef int psq, ptype, kind, friendly
    psq = value_psq(sq, viewer_black)
    ptype = (piece & 7) - 1
    if viewer_black:
        friendly = 1 if piece >= 8 else 0
    else:
        friendly = 1 if piece < 8 else 0
    if friendly:
        kind = ptype
    else:
        kind = 7 + ptype
    return kind * 90 + psq


cdef inline void value_clear(float* acc) noexcept nogil:
    cdef int h
    for h in range(VALUE_H):
        acc[h] = 0


cdef inline void value_accum(float* acc, int feat, int sign) noexcept nogil:
    cdef int h, base
    base = feat * VALUE_H
    if sign > 0:
        for h in range(VALUE_H):
            acc[h] += VALUE_EMBED[base + h]
    else:
        for h in range(VALUE_H):
            acc[h] -= VALUE_EMBED[base + h]


cdef inline void value_place(float* acc, int piece, int sq, int viewer_black, int sign) noexcept nogil:
    value_accum(acc, value_feature(piece, sq, viewer_black), sign)


cdef inline float value_dot(float* acc) noexcept nogil:
    cdef int h
    cdef float raw, x
    raw = 0
    for h in range(VALUE_H):
        x = acc[h]
        if x > 0:
            raw += x * VALUE_OUT[h]
    return raw


cdef int value_score(float* red, float* black) noexcept nogil:
    cdef float raw
    raw = value_dot(red) - value_dot(black) + VALUE_BIAS
    if raw > 8000:
        raw = 8000
    elif raw < -8000:
        raw = -8000
    if raw >= 0:
        return <int>(raw + 0.5)
    return -<int>(-raw + 0.5)
