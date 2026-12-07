"""Decode resolved TIFF page requests without interpreting acquisition layout."""

from tifffile import TiffFile


def iter_tiff_pages(requests, *, abort_checker=None):
    """Yield (request index, image) in file batches, opening each file once."""
    pages_by_file = {}
    for result_index, (path, page) in enumerate(requests):
        pages_by_file.setdefault(path, []).append((result_index, page))

    for path, pages in pages_by_file.items():
        if abort_checker and abort_checker():
            return
        with TiffFile(path) as tif:
            for result_index, page in pages:
                if abort_checker and abort_checker():
                    return
                yield result_index, tif.pages[page].asarray()