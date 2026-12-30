"""Optional Pillow dependency, imported only when reading pixels."""

from hashlib import sha256


def stem(sample):
    # Never use an externally supplied sample ID as a filesystem path.
    return sha256(sample.sample_id.encode()).hexdigest()[:20]


def image_for(sample):
    from PIL import Image

    with Image.open(sample.image_path) as image:
        if image.size != (sample.width, sample.height):
            raise ValueError("image dimensions differ from the manifest")
        return image.convert("RGB")
