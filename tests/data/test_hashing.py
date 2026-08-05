from PIL import Image

from leakaudit.data.hashing import dataset_digest, dhash_image, sha256_file


def _make_image(path, fill, size=(32, 32)):
    Image.new("RGB", size, color=fill).save(path)


def test_sha256_file_is_deterministic_and_content_sensitive(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    _make_image(a, (10, 20, 30))
    _make_image(b, (200, 200, 200))

    assert sha256_file(a) == sha256_file(a)
    assert sha256_file(a) != sha256_file(b)


def test_sha256_file_matches_for_byte_identical_files(tmp_path):
    a = tmp_path / "a.jpg"
    _make_image(a, (10, 20, 30))
    b = tmp_path / "b.jpg"
    b.write_bytes(a.read_bytes())

    assert sha256_file(a) == sha256_file(b)


def test_dhash_image_flags_visually_identical_images_as_equal(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    _make_image(a, (128, 64, 32))
    _make_image(b, (128, 64, 32))

    with Image.open(a) as im_a, Image.open(b) as im_b:
        assert dhash_image(im_a) == dhash_image(im_b)


def test_dhash_image_distinguishes_visually_different_images(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.new("RGB", (32, 32), color=(0, 0, 0))
    grad_a = Image.new("RGB", (32, 32))
    grad_b = Image.new("RGB", (32, 32))
    for x in range(32):
        for y in range(32):
            grad_a.putpixel((x, y), (x * 8, y * 8, 0))
            grad_b.putpixel((x, y), (255 - x * 8, 255 - y * 8, 255))
    grad_a.save(a)
    grad_b.save(b)

    with Image.open(a) as im_a, Image.open(b) as im_b:
        assert dhash_image(im_a) != dhash_image(im_b)


def test_dataset_digest_is_order_independent_and_content_sensitive():
    hashes = [("b.jpg", "hash_b"), ("a.jpg", "hash_a")]
    reordered = [("a.jpg", "hash_a"), ("b.jpg", "hash_b")]
    changed = [("a.jpg", "hash_a_DIFFERENT"), ("b.jpg", "hash_b")]

    assert dataset_digest(hashes) == dataset_digest(reordered)
    assert dataset_digest(hashes) != dataset_digest(changed)
