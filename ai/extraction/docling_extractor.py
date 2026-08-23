# ai/extraction/docling_extractor.py
# Converts PDF to Markdown and extracts embedded figures/images.

from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import PictureItem


def extract_text(pdf_path):

    # --------------------------------------------------
    # 1. Configure PDF pipeline
    # --------------------------------------------------

    pipeline_options = PdfPipelineOptions(
        generate_picture_images=True,
        images_scale=2.0
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    # --------------------------------------------------
    # 2. Convert PDF
    # --------------------------------------------------

    result = converter.convert(pdf_path)
    doc = result.document

    # --------------------------------------------------
    # 3. Convert PDF to Markdown
    # --------------------------------------------------

    markdown = doc.export_to_markdown()

    # --------------------------------------------------
    # 4. Create image directory
    # --------------------------------------------------

    pdf_name = Path(pdf_path).stem

    image_dir = Path("storage/images") / pdf_name
    image_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 5. Extract pictures from the document
    # --------------------------------------------------

    image_count = 0
    saved_count = 0

    for item, _level in doc.iterate_items():

        if isinstance(item, PictureItem):

            image_count += 1

            print(f"PictureItem found: {image_count}")

            image_path = image_dir / f"image_{image_count}.png"

            try:
                image = item.get_image(doc)

                if image is not None:

                    image.save(image_path)

                    saved_count += 1

                    print(f"Image saved: {image_path}")

                else:

                    print(
                        f"Image {image_count}: "
                        "get_image() returned None"
                    )

            except Exception as e:

                print(
                    f"Could not save image "
                    f"{image_count}: {e}"
                )

    # --------------------------------------------------
    # 6. Print extraction summary
    # --------------------------------------------------

    print("----------------------------------------")
    print(f"Total PictureItems found: {image_count}")
    print(f"Total images actually saved: {saved_count}")
    print(f"Image directory: {image_dir}")
    print("----------------------------------------")

    # --------------------------------------------------
    # 7. Return extracted data
    # --------------------------------------------------

    return {
        "document": doc,
        "markdown": markdown,
        "image_dir": str(image_dir),
        "image_count": saved_count
    }