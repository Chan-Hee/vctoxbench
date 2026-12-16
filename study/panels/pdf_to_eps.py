"""Export one unrotated figure with a matching physical artboard.
Cairo keeps vector paths and text where possible. Overlapping alpha uses local 1,200 ppi fallback.
"""

import ctypes as ct
import ctypes.util as utl
import os, sys
from pathlib import Path


def lib(name):
    return ct.CDLL(utl.find_library(name))


P, F, I, S = ct.c_void_p, ct.c_double, ct.c_int, ct.c_char_p


def signature(h, fn, r, *a):
    f = getattr(h, fn)
    f.argtypes = a
    f.restype = r
    return f


def export(src, dest):
    pop, cr, obj = lib("poppler-glib"), lib("cairo"), lib("gobject-2.0")
    load = signature(pop, "poppler_document_new_from_file", P, S, S, P)
    get = signature(pop, "poppler_document_get_page", P, P, I)
    dimensions = signature(pop, "poppler_page_get_size", None, P, ct.POINTER(F), ct.POINTER(F))
    render = signature(pop, "poppler_page_render_for_printing", None, P, P)
    make = signature(cr, "cairo_ps_surface_create", P, S, F, F)
    eps = signature(cr, "cairo_ps_surface_set_eps", None, P, I)
    res = signature(cr, "cairo_surface_set_fallback_resolution", None, P, F, F)
    context = signature(cr, "cairo_create", P, P)
    unref = signature(obj, "g_object_unref", None, P)
    doc = load(src.resolve().as_uri().encode(), None, None)
    assert doc and signature(pop, "poppler_document_get_n_pages", I, P)(doc) == 1
    page = get(doc, 0)
    w, h = F(), F()
    dimensions(page, ct.byref(w), ct.byref(h))
    dst = make(os.fsencode(dest), w.value, h.value)
    eps(dst, 1)
    res(dst, 1200.0, 1200.0)
    canvas = context(dst)
    render(page, canvas)
    signature(cr, "cairo_show_page", None, P)(canvas)
    assert signature(cr, "cairo_status", I, P)(canvas) == 0
    signature(cr, "cairo_destroy", None, P)(canvas)
    signature(cr, "cairo_surface_finish", None, P)(dst)
    assert signature(cr, "cairo_surface_status", I, P)(dst) == 0
    signature(cr, "cairo_surface_destroy", None, P)(dst)
    unref(page)
    unref(doc)
    assert dest.stat().st_size > 4096


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
