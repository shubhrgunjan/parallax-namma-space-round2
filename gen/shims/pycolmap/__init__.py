"""Stub: Depth Anything 3 imports pycolmap only for its COLMAP exporter, which Parallax never uses (no aarch64 wheel)."""


def __getattr__(name):
    raise ImportError("pycolmap is not installed (COLMAP export is not used by Parallax)")
