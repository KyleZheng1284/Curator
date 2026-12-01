"""CPU witness for rendering directly from an open source PDF versus NRL's split pages."""
import argparse
from base64 import b64decode
from contextlib import closing
import gzip
from hashlib import sha256
from io import BytesIO

from PIL import Image
import json
from pathlib import Path
from time import perf_counter

import pypdfium2 as pdfium
from nemo_retriever.operators.extract.pdf.extract import _render_page_to_base64
from nemo_retriever.operators.extract.pdf.split import _split_pdf_to_single_page_bytes


def raster(doc, index):
    page = doc.get_page(index)
    try:
        output = _render_page_to_base64(page)
        encoded = b64decode(output["image_b64"])
        with Image.open(BytesIO(encoded)) as image:
            rgb = image.convert("RGB")
            return (sha256(encoded).hexdigest(), rgb.size, sha256(rgb.tobytes()).hexdigest())
    finally:
        page.close()


def compare(rows, root):
    samples = []
    for row in rows:
        source = (root / row["pdf_name"]).read_bytes()
        assert sha256(source).hexdigest() == row["pdf_sha256"]
        start = perf_counter()
        singles = _split_pdf_to_single_page_bytes(source)
        assert len(singles) == row["physical_page_count"]
        split_seconds = perf_counter() - start
        indices = sorted({0, len(singles)//2, len(singles)-1})
        with closing(pdfium.PdfDocument(source)) as original:
            for i in indices:
                with closing(pdfium.PdfDocument(singles[i])) as single:
                    expected = raster(single, 0)
                observed = raster(original, i)
                samples.append(dict(document=row["document_ordinal"], page=i+1,
                                    bytes_match=expected[0] == observed[0], pixels_match=expected[1:] == observed[1:]))
        print(f"Document {row['document_ordinal']}: {len(singles)} pages, split {split_seconds:.3f}s", flush=True)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--docs", type=int, default=32)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.manifest, "rt") as stream:
        rows = [json.loads(line) for _, line in zip(range(args.docs), stream)]
    samples = compare(rows, args.root)
    mismatches = sum(not s["bytes_match"] for s in samples)
    pixels = sum(not s["pixels_match"] for s in samples)
    args.receipt.write_text(json.dumps(dict(pages=len(samples), encoded_mismatches=mismatches, pixel_mismatches=pixels, samples=samples)))
    print(f"{mismatches}/{len(samples)} different encoded rasters; {pixels} different RGB rasters")
