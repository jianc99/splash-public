import base64
import gc
import hashlib
import io
import json
import random
import struct
import threading
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import (
    FOREVER,
    FakeRuntime,
    HarnessTestCase,
    ImagePadTokenizer,
    Plan,
    TemplateTokenizer,
    anthropic_body,
    chat_body,
    document_block,
    no_signed_thinking,
    pdf_bytes,
    png_data_url,
    render_pdf,
    response_events,
    responses_body,
)
from server import chat_messages, chat_templates, documents, errors, images
from server import protocol as native_wire
from server import server as api
from server.chat_format import QWEN
from server.dialects import anthropic as anthropic_dialect
from server.dialects import responses as responses_dialect


def png_bytes(width, height, color=(200, 30, 30)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def photo_bytes(width, height, **save):
    """A JPEG of smooth colours and fine stripes, as a photo has both."""
    import numpy as np
    from PIL import Image

    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    red = 127 + 100 * np.sin(2 * np.pi * (3 * x + 2 * y)) * np.cos(10 * np.pi * y)
    green = 255 * x * (1 - y) + 20 * np.sin(80 * np.pi * x)
    blue = 255 * (1 - x) * y + 20 * np.cos(60 * np.pi * y)
    rgb = np.stack(np.broadcast_arrays(red, green, blue), -1)
    buffer = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(
        buffer, "JPEG", quality=90, **save
    )
    return buffer.getvalue()


def with_header_size(payload, height, width):
    """An image whose header gives it height and width, its data unchanged:
    what Pillow reads when it opens it, without decoding. A JPEG's frame
    header (SOFn) holds them, a PNG's IHDR with its CRC."""
    if payload.startswith(b"\x89PNG"):
        header = struct.pack(">II", width, height) + payload[24:29]
        crc = struct.pack(">I", zlib.crc32(b"IHDR" + header))
        return payload[:16] + header + crc + payload[33:]
    position = 2
    while payload[position + 1] not in set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}:
        position += 2 + int.from_bytes(payload[position + 2 : position + 4], "big")
    size = struct.pack(">HH", height, width)
    return payload[: position + 5] + size + payload[position + 9 :]


def psnr(first, second):
    """The peak signal-to-noise ratio of two images' bytes, in dB."""
    import numpy as np

    first, second = (
        np.frombuffer(pixels, np.uint8).astype(np.float64) for pixels in (first, second)
    )
    return 10 * np.log10(255**2 / np.mean((first - second) ** 2))


class SmartResizeTest(unittest.TestCase):
    def test_sides_stay_patch_and_merge_aligned_inside_the_budget(self):
        for height, width in ((100, 300), (10_000, 300), (17, 3_000), (3000, 4000)):
            resized_height, resized_width = images.smart_resize(
                height, width, images.MAX_PIXELS
            )
            self.assertEqual(resized_height % 32, 0)
            self.assertEqual(resized_width % 32, 0)
            self.assertGreaterEqual(resized_height * resized_width, images.MIN_PIXELS)
            self.assertLessEqual(resized_height * resized_width, images.MAX_PIXELS)

    def test_small_images_are_upscaled_to_the_minimum_budget(self):
        self.assertEqual(images.smart_resize(64, 64, images.MAX_PIXELS), (256, 256))

    def test_serving_cap_bounds_large_images(self):
        height, width = images.smart_resize(2880, 1800, 1_000_000)
        self.assertLessEqual(height * width, 1_000_000)
        self.assertAlmostEqual(height / width, 2880 / 1800, delta=0.1)

    def test_extreme_aspect_ratio_is_rejected(self):
        with self.assertRaises(images.ImageError):
            images.smart_resize(10, 3000, images.MAX_PIXELS)

    def test_alignment_never_exceeds_a_small_serving_cap(self):
        rng = random.Random(42)
        shapes = [(1, 100), (100, 1), (1, 200), (200, 1)]
        shapes += [(rng.randint(1, 10000), rng.randint(1, 10000)) for _ in range(300)]
        for shape in shapes:
            if max(shape) / min(shape) > 200:
                continue
            for cap in (images.MIN_PIXELS, 70000, 100000, images.MAX_PIXELS):
                with self.subTest(shape=shape, cap=cap):
                    height, width = images.smart_resize(*shape, cap)
                    self.assertGreaterEqual(min(height, width), images.FACTOR)
                    self.assertEqual(height % images.FACTOR, 0)
                    self.assertEqual(width % images.FACTOR, 0)
                    self.assertLessEqual(height * width, cap)


class PrepareTest(unittest.TestCase):
    def test_prepare_returns_grid_pixels_and_content_digest(self):
        prepared = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        # 64x64 upscales to the 256x256 minimum: a 16x16 patch grid.
        self.assertEqual((prepared.grid_height, prepared.grid_width), (16, 16))
        self.assertEqual(prepared.tokens, 64)
        self.assertEqual(len(prepared.pixels), 256 * 256 * 3)
        self.assertEqual(prepared.pixels[:3], bytes((200, 30, 30)))
        digest = hashlib.sha256(struct.pack("<II", 16, 16) + prepared.pixels).digest()
        self.assertEqual(
            (prepared.digest_lo, prepared.digest_hi),
            struct.unpack_from("<QQ", digest),
        )

    def test_digest_depends_on_content_not_encoding(self):
        red = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        red_again = images.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        blue = images.prepare(png_bytes(64, 64, (30, 30, 200)), images.MAX_PIXELS)
        self.assertEqual(
            (red.digest_lo, red.digest_hi), (red_again.digest_lo, red_again.digest_hi)
        )
        self.assertNotEqual(
            (red.digest_lo, red.digest_hi), (blue.digest_lo, blue.digest_hi)
        )

    def test_undecodable_payload_is_an_image_error(self):
        with self.assertRaises(images.ImageError):
            images.prepare(b"not an image", images.MAX_PIXELS)

    def test_source_limit_and_aspect_ratio_are_checked_before_decode(self):
        from PIL import Image

        normal = png_bytes(64, 64)
        wide = png_bytes(201, 1)
        with mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64):
            self.assertEqual(images.prepare(normal).tokens, 64)
        with mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64 - 1):
            with mock.patch.object(Image.Image, "convert") as convert:
                with self.assertRaisesRegex(images.ImageError, "source image exceeds"):
                    images.prepare(normal)
                convert.assert_not_called()
        with mock.patch.object(Image.Image, "convert") as convert:
            with self.assertRaisesRegex(images.ImageError, "aspect ratio"):
                images.prepare(wide)
            convert.assert_not_called()

    def test_a_jpeg_of_more_scans_than_the_bound_is_refused_before_decode(self):
        from PIL import Image, ImageFile

        # A progressive JPEG that restarts every 8 blocks, with its last scan
        # repeated, each repeat another pass of the decoder over every block.
        buffer = io.BytesIO()
        Image.new("L", (64, 64), 128).save(
            buffer, "JPEG", progressive=True, restart_marker_blocks=8
        )
        encoded = buffer.getvalue()
        last = encoded[encoded.rindex(b"\xff\xda") : -2]

        def repeated(scans):
            extra = last * (scans - encoded.count(b"\xff\xda"))
            return encoded[:-2] + extra + b"\xff\xd9"

        # Scans' bytes inside a segment, as an EXIF thumbnail's, or after the
        # image, as a motion photo's video, are not the image's scans.
        hidden = last * images.MAX_JPEG_SCANS
        length = (len(hidden) + 2).to_bytes(2, "big")
        carrying = encoded[:2] + b"\xff\xfe" + length + hidden + encoded[2:] + hidden
        # A reserved code has no length: in a scan whose data starts with one,
        # libjpeg passes over it at the first restart and reads the scans after.
        header = last[: 2 + int.from_bytes(last[2:4], "big")]
        reserved = encoded[:-2] + header + b"\xff\x02" + length + hidden + b"\xff\xd9"
        for prepare, tokens in ((images.prepare, 64), (images.prepare_inkling, 4)):
            with self.subTest(prepare=prepare.__name__):
                self.assertEqual(
                    prepare(repeated(images.MAX_JPEG_SCANS)).tokens, tokens
                )
                self.assertEqual(prepare(carrying).tokens, tokens)
                for crafted in (repeated(images.MAX_JPEG_SCANS + 1), reserved):
                    with mock.patch.object(ImageFile.ImageFile, "load") as load:
                        with self.assertRaises(images.ImageError) as refused:
                            prepare(crafted)
                        load.assert_not_called()
                    self.assertEqual(str(refused.exception), images.UNPROCESSABLE)

    def test_a_jpeg_past_the_source_limit_decodes_reduced_to_its_own_grid(self):
        # A 48 MP photo, past MAX_SOURCE_PIXELS: each preparation decodes it
        # at half its size, the smallest of a half, a quarter or an eighth
        # still at least the size it is resized to, which is its own sides',
        # as for any image, so its grid is too. Its pixels are those of the
        # whole decode resized, within 40 dB (57 here); turned upright by its
        # tag, its grid turns. A JPEG at the limit decodes whole.
        from PIL import Image, JpegImagePlugin

        payload = photo_bytes(8000, 6000)
        tag = Image.Exif()
        tag[0x0112] = 6
        turned = photo_bytes(8000, 6000, exif=tag)
        with Image.open(io.BytesIO(payload)) as decoded:
            whole = decoded.convert("RGB")
        resize = Image.Image.resize
        for prepare, size, resample in (
            (images.prepare, images.smart_resize, Image.Resampling.BICUBIC),
            (images.prepare_inkling, images.inkling_size, Image.Resampling.BILINEAR),
        ):
            with self.subTest(prepare=prepare.__name__):
                decoded = []

                def resizing(image, *args, **kwargs):
                    decoded.append(image.size)
                    return resize(image, *args, **kwargs)

                with mock.patch.object(Image.Image, "resize", resizing):
                    prepared = prepare(payload)
                    upright = prepare(turned)
                self.assertEqual(decoded, [(4000, 3000), (3000, 4000)])
                height, width = size(6000, 8000, images.MAX_PIXELS)
                reference = whole.resize((width, height), resample)
                if prepare is images.prepare:
                    self.assertEqual(
                        (prepared.grid_height, prepared.grid_width),
                        (height // 16, width // 16),
                    )
                else:
                    self.assertEqual(
                        (prepared.content_height, prepared.content_width),
                        (height, width),
                    )
                    canvas = Image.new(
                        "RGB", (prepared.grid_width * 20, prepared.grid_height * 20)
                    )
                    canvas.paste(reference, (0, 0))
                    reference = canvas
                self.assertGreater(psnr(prepared.pixels, reference.tobytes()), 40)
                self.assertEqual(
                    (upright.grid_height, upright.grid_width),
                    (prepared.grid_width, prepared.grid_height),
                )
                small = photo_bytes(64, 64)
                with (
                    mock.patch.object(images, "MAX_SOURCE_PIXELS", 64 * 64),
                    mock.patch.object(JpegImagePlugin.JpegImageFile, "draft") as draft,
                ):
                    prepare(small)
                draft.assert_not_called()

    def test_a_source_past_its_format_s_pixel_limit_is_refused_before_decode(self):
        # A PNG past MAX_SOURCE_PIXELS is refused naming its limit and a
        # JPEG's. A JPEG past MAX_JPEG_SOURCE_PIXELS is refused by Pillow's
        # decompression bomb check at 300 MP, in Anthropic's words, and by
        # its own limit where Pillow checks none. Neither is decoded.
        from PIL import Image, ImageFile

        png = with_header_size(png_bytes(64, 64), 6000, 8000)
        jpeg = with_header_size(photo_bytes(64, 64), 15000, 20000)
        for prepare in (images.prepare, images.prepare_inkling):
            with (
                self.subTest(prepare=prepare.__name__),
                mock.patch.object(ImageFile.ImageFile, "load") as load,
            ):
                for payload, message, pillow_limit in (
                    (
                        png,
                        "source image exceeds the pixel limit: 48000000 pixels > "
                        "33554432 for a PNG image, 67108864 for a JPEG",
                        Image.MAX_IMAGE_PIXELS,
                    ),
                    (jpeg, images.UNPROCESSABLE, Image.MAX_IMAGE_PIXELS),
                    (
                        jpeg,
                        "source image exceeds the pixel limit: 300000000 pixels > "
                        "67108864 for a JPEG image",
                        None,
                    ),
                ):
                    with (
                        mock.patch.object(Image, "MAX_IMAGE_PIXELS", pillow_limit),
                        self.assertRaises(images.ImageError) as refused,
                    ):
                        prepare(payload)
                    self.assertEqual(str(refused.exception), message)
                load.assert_not_called()

    def test_a_jpeg_past_the_source_limit_takes_the_scans_of_one_at_it(self):
        # Its decoder passes over every block once a scan, at its full size:
        # a 64 MiP JPEG takes 50 scans, half of one's at MAX_SOURCE_PIXELS,
        # and is refused past them before it is decoded.
        from PIL import Image, ImageFile

        buffer = io.BytesIO()
        Image.new("L", (64, 64), 128).save(buffer, "JPEG", progressive=True)
        encoded = buffer.getvalue()
        last = encoded[encoded.rindex(b"\xff\xda") : -2]

        def scans(count):
            extra = last * (count - encoded.count(b"\xff\xda"))
            payload = encoded[:-2] + extra + b"\xff\xd9"
            return with_header_size(payload, 8192, 8192)

        for prepare in (images.prepare, images.prepare_inkling):
            for count, decodes in ((50, True), (51, False)):
                with (
                    self.subTest(prepare=prepare.__name__, scans=count),
                    mock.patch.object(ImageFile.ImageFile, "load") as load,
                ):
                    # The load does nothing, which fails the conversion.
                    with self.assertRaises(images.ImageError) as refused:
                        prepare(scans(count))
                    self.assertEqual(str(refused.exception), images.UNPROCESSABLE)
                    self.assertEqual(load.called, decodes)

    def test_a_multi_picture_jpeg_past_the_source_limit_decodes_as_its_picture(self):
        # A phone's Ultra HDR photo is a multi-picture JPEG (MPO), which
        # Pillow opens as such: its picture, and a gain map after it. Past
        # MAX_SOURCE_PIXELS it decodes reduced as a JPEG of its picture does,
        # to the same grid and pixels.
        from PIL import Image

        with Image.open(io.BytesIO(photo_bytes(8000, 6000))) as decoded:
            picture = decoded.convert("RGB")
        jpeg, mpo = io.BytesIO(), io.BytesIO()
        picture.save(jpeg, "JPEG", quality=90)
        gain_map = picture.resize((500, 375))
        picture.save(mpo, "MPO", quality=90, save_all=True, append_images=[gain_map])
        with Image.open(mpo) as opened:
            self.assertEqual((opened.format, opened.n_frames), ("MPO", 2))
        for prepare in (images.prepare, images.prepare_inkling):
            with self.subTest(prepare=prepare.__name__):
                self.assertEqual(prepare(mpo.getvalue()), prepare(jpeg.getvalue()))

    def test_exif_orientation_is_applied_before_resizing(self):
        from PIL import Image

        def prepared(image, exif=None):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", **({"exif": exif} if exif else {}))
            image = images.prepare(buffer.getvalue(), images.MAX_PIXELS)
            return image.grid_height, image.grid_width, image.digest_lo

        stored = Image.new("RGB", (80, 40), (30, 30, 200))
        stored.paste((200, 30, 30), (0, 0, 80, 1))
        # Orientation 6 displays the stored image turned a quarter clockwise.
        tag = Image.Exif()
        tag[0x0112] = 6
        upright = stored.transpose(Image.Transpose.ROTATE_270)
        self.assertEqual(prepared(stored, tag), prepared(upright))
        # A malformed tag leaves the image as stored instead of failing it.
        malformed = b"Exif\x00\x00not a tiff header"
        self.assertEqual(prepared(stored, malformed), prepared(stored))

    def test_a_jpeg_decoded_reduced_to_a_square_turns_by_its_tag(self):
        # A JPEG past the source limit decodes reduced: 512x511 at half its
        # size is 256x256, square where its own sides are not. Turned a
        # quarter by its tag, its grid turns with its sides, as the upright
        # photo's does; the square decode hid the turn.
        from PIL import Image, JpegImagePlugin

        tag = Image.Exif()
        tag[0x0112] = 6
        stored = photo_bytes(512, 511, exif=tag.tobytes())
        upright = photo_bytes(511, 512)
        self.enterContext(mock.patch.object(images, "MAX_SOURCE_PIXELS", 256 * 256))
        decoded = []
        draft = JpegImagePlugin.JpegImageFile.draft

        def drafted(image, *args):
            result = draft(image, *args)
            decoded.append(image.size)
            return result

        with mock.patch.object(JpegImagePlugin.JpegImageFile, "draft", drafted):
            turned = images.prepare(stored, images.MIN_PIXELS)
        self.assertEqual(decoded, [(256, 256)])
        expected = images.prepare(upright, images.MIN_PIXELS)
        self.assertEqual(
            (turned.grid_height, turned.grid_width),
            (expected.grid_height, expected.grid_width),
        )
        self.assertEqual(
            (turned.grid_height, turned.grid_width), (256 // 16, 224 // 16)
        )

    def test_transparent_pixels_are_composited_onto_white(self):
        from PIL import Image

        # Opaque black on the top half, transparent pixels storing black below.
        rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        rgba.paste((0, 0, 0, 255), (0, 0, 256, 128))
        palette = Image.new("P", (256, 256), 0)
        palette.putpalette([0, 0, 0, 0, 0, 0])
        palette.paste(1, (0, 0, 256, 128))
        expected = bytes(256 * 128 * 3) + b"\xff" * (256 * 128 * 3)
        for image, encoding, params in (
            (rgba, "PNG", {}),
            (rgba.convert("LA"), "PNG", {}),
            (palette, "PNG", {"transparency": 0}),
            (palette, "GIF", {"transparency": 0}),
        ):
            with self.subTest(mode=image.mode, encoding=encoding):
                buffer = io.BytesIO()
                image.save(buffer, format=encoding, **params)
                prepared = images.prepare(buffer.getvalue(), images.MAX_PIXELS)
                self.assertEqual(prepared.pixels, expected)

    def test_small_image_preparation_obeys_cap_after_upscale(self):
        prepared = images.prepare(png_bytes(1, 100), images.MIN_PIXELS)
        self.assertLessEqual(len(prepared.pixels), 3 * images.MIN_PIXELS)


class DataUrlTest(unittest.TestCase):
    def test_base64_data_urls_decode_and_others_are_rejected(self):
        payload = png_bytes(64, 64)
        url = "data:image/png;base64," + base64.b64encode(payload).decode()
        self.assertEqual(images.decode_data_url(url), payload)
        # Wrapped at 76 columns as `base64` on Linux writes it, unpadded or
        # URL-safe, the same bytes.
        encoded = base64.b64encode(payload).decode()
        wrapped = "\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76))
        for variant in (
            wrapped + "\n",
            wrapped.replace("\n", "\r\n"),
            encoded.rstrip("="),
            base64.urlsafe_b64encode(payload).decode(),
        ):
            with self.subTest(variant=variant[-8:]):
                self.assertEqual(
                    images.decode_data_url("data:image/png;base64," + variant), payload
                )
        for invalid in (
            "https://example.com/x.png",
            "data:image/png,rawbytes",
            "data:image/png;base64,not*base64",
            "data:image/png;base64,abcde",
            None,
        ):
            with self.subTest(url=invalid):
                with self.assertRaises(images.ImageError):
                    images.decode_data_url(invalid)


class ImageCacheTest(unittest.TestCase):
    def test_request_budget_counts_repeated_images_and_all_live_batches(self):
        self.enterContext(mock.patch.object(images.ImageCache, "BUDGET_BYTES", 0))
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 12)
        )
        cache = images.ImageCache()
        image = images.PreparedImage(2, 2, b"abcd", 0, 0)
        first, second = cache.request_batch(), cache.request_batch()
        first.append(image)
        first.append(image)
        second.append(image)
        self.assertEqual(cache.stats()["request_bytes"], 12)
        with self.assertRaises(images.ImageCapacityError):
            second.append(image)
        self.assertEqual(cache.stats()["request_bytes"], 12)
        holder = first
        del first
        self.assertEqual(cache.stats()["request_bytes"], 12)
        del holder
        self.assertEqual(cache.stats()["request_bytes"], 4)
        second.append(image)
        del second
        self.assertEqual(cache.stats()["request_bytes"], 0)

    def test_request_budget_is_returned_after_exception_and_cyclic_owner(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 4)
        )
        cache = images.ImageCache()

        def prepare_then_fail():
            batch = cache.request_batch()
            batch.append(images.PreparedImage(2, 2, b"abcd", 0, 0))
            batch.owner = batch  # A cycle only the cycle collector frees.
            raise images.ImageError("injected render failure")

        with self.assertRaises(images.ImageError):
            prepare_then_fail()
        with cache._lock:
            gc.collect()
        self.assertEqual(cache.stats()["request_bytes"], 0)

    def test_concurrent_request_batches_do_not_oversell_image_budget(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 12)
        )
        cache = images.ImageCache()
        batches = [cache.request_batch() for _ in range(16)]

        def append(batch):
            try:
                batch.append(images.PreparedImage(2, 2, b"abcd", 0, 0))
                return True
            except images.ImageCapacityError:
                return False

        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertEqual(sum(executor.map(append, batches)), 3)
        self.assertEqual(cache.stats()["request_bytes"], 12)
        batches.clear()
        self.assertEqual(cache.stats()["request_bytes"], 0)

    def test_cache_reuses_prepared_images_and_evicts_by_bytes(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "BUDGET_BYTES", 2 * 256 * 256 * 3)
        )
        cache = images.ImageCache()
        first = cache.prepare(png_bytes(64, 64), images.MAX_PIXELS)
        self.assertIs(cache.prepare(png_bytes(64, 64), images.MAX_PIXELS), first)
        self.assertEqual(cache.stats()["entries"], 1)
        cache.prepare(png_bytes(64, 64, (0, 200, 0)), images.MAX_PIXELS)
        cache.prepare(png_bytes(64, 64, (0, 0, 200)), images.MAX_PIXELS)
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertLessEqual(cache.stats()["bytes"], cache.BUDGET_BYTES)
        # A different serving cap is a different preparation.
        cache.prepare(png_bytes(64, 64), 65_536)
        self.assertEqual(cache.stats()["entries"], 2)

    def test_the_cache_describes_images_after_their_pixels_go(self):
        self.enterContext(
            mock.patch.object(images.ImageCache, "BUDGET_BYTES", 256 * 256 * 3)
        )
        self.enterContext(mock.patch.object(images.ImageCache, "DESCRIPTIONS", 2))
        cache = images.ImageCache()
        payloads = [png_bytes(64, 64, (0, 0, blue)) for blue in (100, 150, 200)]
        keys = [cache.key(payload, images.MAX_PIXELS) for payload in payloads]
        self.assertIsNone(cache.described(keys[0]))
        first = cache.prepare(payloads[0], images.MAX_PIXELS, keys[0])
        cache.prepare(payloads[1], images.MAX_PIXELS)
        # The first's pixels went for the second's; its description stays.
        self.assertEqual(cache.stats()["entries"], 1)
        self.assertEqual(cache.described(keys[0]), replace(first, pixels=b""))
        cache.prepare(payloads[2], images.MAX_PIXELS)
        self.assertIsNone(cache.described(keys[1]))
        self.assertIsNotNone(cache.described(keys[0]))

    def test_sent_images_are_the_latest_engines_by_salt(self):
        sent = images.SentImages()
        self.enterContext(mock.patch.object(images.SentImages, "CAPACITY", 2))
        red, green, blue = (
            images.prepare(png_bytes(64, 64, color), images.MAX_PIXELS)
            for color in ((200, 0, 0), (0, 200, 0), (0, 0, 200))
        )
        sent.add(0, 0, [red, green])
        self.assertTrue(sent.holds(0, 0, red))
        self.assertFalse(sent.holds(0, 7, red))
        self.assertFalse(sent.holds(1, 0, red))
        # The least recently used goes past the capacity.
        sent.add(0, 0, [blue])
        self.assertEqual(
            [sent.holds(0, 0, image) for image in (red, green, blue)],
            [True, False, True],
        )
        sent.forget(0, [red])
        self.assertFalse(sent.holds(0, 0, red))
        # A restarted engine was sent none of them; a late answer of the
        # engine before adds nothing.
        sent.add(1, 0, [green])
        sent.add(0, 0, [red])
        self.assertEqual((sent.count(0), sent.count(1)), (0, 1))
        self.assertTrue(sent.holds(1, 0, green))
        self.assertFalse(sent.holds(1, 0, blue))


class Qwen4ImageTokenizer(TemplateTokenizer, ImagePadTokenizer):
    """Renders Qwen4-35B-A3B's template, whose image placeholders it encodes
    as ImagePadTokenizer does."""

    def __init__(self):
        super().__init__(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures/chat_templates/qwen4.jinja"
            ).read_text()
        )


def image_message(url=None):
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this?"},
            {
                "type": "image_url",
                "image_url": {"url": url or png_data_url()},
            },
        ],
    }


class ScreenshotTokenizer(ImagePadTokenizer):
    """Renders as ImagePadTokenizer does, with a turn's text after its
    images: they end past the last KV page before the generation prompt."""

    def __call__(self, text, **kwargs):
        ids = super().__call__(text, **kwargs)["input_ids"]
        return {"input_ids": [*ids[:-1], *([7] * 40), ids[-1]]}


def forget_sent_images(harness):
    """As after an engine restart: the engine was sent no image, and a
    request carries every image's pixels."""
    harness.backend.sent_images = images.SentImages()


class ImageRequestTest(HarnessTestCase):
    def test_an_image_that_cannot_fit_names_the_image_options(self):
        # The vision scratch of a large image and its prompt's KV beside it
        # do not fit what a lone request may take: the client is told to
        # compact or send a smaller image, and of --max-memory and
        # --max-image-pixels, never of --max-context, which changes neither.
        native = (
            "the request's images need 551 MiB of vision scratch and image "
            "buffers, beside which the memory a lone request may take holds the "
            "KV of 41 tokens, fewer than the 66 of its tokens that take KV beside "
            "them; refused before it took any memory"
        )
        failure = api.engine_runtime.RequestFailed(
            1,
            b"capacity_exhausted",
            native.encode(),
            capacity_limit=native_wire.CapacityLimit.IMAGE_MEMORY,
            fits_tokens=40,
        )
        runtime = FakeRuntime(Plan(exception=failure), Plan(exception=failure))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(status, 400)
        error = json.loads(payload)["error"]
        self.assertEqual(error["code"], "context_length_exceeded")
        tokens = len(runtime.requests[0].frame.prompt_tokens)
        self.assertEqual(
            error["message"],
            f"prompt does not fit in this server's memory: {tokens} tokens > 40 "
            "tokens it holds for this request now; send a smaller image, or "
            "restart the server with a larger --max-memory or a smaller "
            "--max-image-pixels",
        )
        body = anthropic_body()
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_data_url().split(",", 1)[1],
                        },
                    },
                ],
            }
        ]
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 400)
        message = json.loads(payload)["error"]["message"]
        self.assertTrue(
            message.startswith(
                "prompt is too long: "
                f"{len(runtime.requests[1].frame.prompt_tokens)} tokens > 40 "
                "maximum input tokens"
            ),
            message,
        )
        for text in (error["message"], message):
            self.assertIn("--max-image-pixels", text)
            self.assertNotIn("--max-context", text)

    def test_image_parts_expand_placeholders_and_carry_spans_and_pixels(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(status, 200)
        request = runtime.requests[0].frame
        # 64x64 upscales to the 256x256 minimum: a 16x16 patch grid, 64 tokens.
        self.assertEqual(request.prompt_tokens, (101, *([50] * 64), 102))
        (span,) = request.image_spans
        self.assertEqual(
            (span.offset, span.tokens, span.grid_height, span.grid_width),
            (1, 64, 16, 16),
        )
        self.assertEqual(len(request.image_pixels), 256 * 256 * 3)
        self.assertEqual(request.image_pixels[:3], bytes((200, 30, 30)))
        digest = hashlib.sha256(
            struct.pack("<II", 16, 16) + request.image_pixels
        ).digest()
        self.assertEqual(
            (span.digest_lo, span.digest_hi), struct.unpack_from("<QQ", digest)
        )
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]], ["text", "image_url"]
        )
        # Repeats reuse the prepared image instead of decoding again.
        harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=[image_message()])
        )
        self.assertEqual(harness.app.images.stats()["entries"], 1)
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

    def screenshot_turns(self, runtime, **options):
        """A harness and a screenshot session's two turns: the second sends
        the first again, its answer and one more screenshot. The frame holds
        one screenshot's pixels, not both."""
        harness = self.harness(
            runtime, tokenizer=ScreenshotTokenizer(), max_context=4096, **options
        )
        pixel_bytes = len(images.prepare(png_bytes(64, 64)).pixels)
        self.enterContext(
            mock.patch.object(
                native_wire, "MAX_FRAME_PAYLOAD_BYTES", 3 * pixel_bytes // 2
            )
        )
        first = [image_message(png_data_url((200, 30, 30)))]
        second = [
            *first,
            {"role": "assistant", "content": "a red square"},
            image_message(png_data_url((30, 30, 200))),
        ]
        return harness, first, second

    def decodes(self, harness):
        """The images the frontend decodes from now on."""
        decoded = []
        prepare = harness.app.images._prepare

        def counted(payload, max_pixels):
            decoded.append(payload)
            return prepare(payload, max_pixels)

        self.enterContext(mock.patch.object(harness.app.images, "_prepare", counted))
        return decoded

    def image_status(self, harness):
        status = json.loads(harness.request("GET", "/status")[2])["image_cache"]
        return status["sent_images"], status["pixel_resends"]

    def test_a_request_leaves_out_the_pixels_of_images_the_engine_was_sent(self):
        # The engine answered the first turn: the second carries only the
        # new screenshot's pixels, which its frame holds, and the first's
        # span, which the engine's cached prefix covers. 1.8.0 sent both
        # again and refused the turn, as it refused a conversation past about
        # 57 Claude Code screenshots (#1089).
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness, first, second = self.screenshot_turns(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=first)
        )
        self.assertEqual(status, 200, payload)
        (sent,) = runtime.requests[0].frame.image_spans
        decoded = self.decodes(harness)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        self.assertEqual(status, 200, payload)
        frame = runtime.requests[1].frame
        old, new = frame.image_spans
        self.assertEqual((old.pixels_omitted, new.pixels_omitted), (True, False))
        self.assertEqual(replace(old, offset=sent.offset, pixels_omitted=False), sent)
        self.assertEqual(len(frame.image_pixels), new.pixel_bytes)
        # The image the engine was sent is not decoded again.
        self.assertEqual(len(decoded), 1)
        self.assertEqual(self.image_status(harness), (2, 0))

    def test_an_image_the_engine_no_longer_holds_is_sent_again_once(self):
        # The engine let the first turn's prefix go: it refuses the second
        # turn before it takes anything, and the server sends the turn again
        # with every image's pixels, from its image cache, once. The frame
        # holds both screenshots here; the turn after carries every pixel too.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime(Plan([[4]]), Plan(exception=needed), Plan([[4]]))
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        decoded = self.decodes(harness)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        self.assertEqual(status, 200, payload)
        refused, resent = runtime.requests[1].frame, runtime.requests[2].frame
        self.assertEqual(
            [span.pixels_omitted for span in refused.image_spans], [True, False]
        )
        self.assertEqual(
            resent.image_spans,
            tuple(replace(span, pixels_omitted=False) for span in refused.image_spans),
        )
        self.assertEqual(
            len(resent.image_pixels),
            sum(span.pixel_bytes for span in resent.image_spans),
        )
        self.assertEqual(
            resent.image_pixels[-len(refused.image_pixels) :], refused.image_pixels
        )
        self.assertEqual(len(decoded), 1)
        self.assertEqual(self.image_status(harness), (2, 1))
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        # A refusal again is the client's: the server sends a turn again once.
        runtime.plans[:] = [Plan(exception=needed), Plan(exception=needed)]
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        self.assertEqual(status, 503, payload)
        self.assertEqual(json.loads(payload)["error"]["code"], "image_pixels_needed")
        self.assertEqual(len(runtime.requests), 5)
        self.assertEqual(self.image_status(harness), (0, 2))

    def test_a_stream_past_the_frame_opens_only_once_its_request_starts(self):
        # A Messages stream whose retry with every screenshot would exceed the
        # frame sends no ping before the engine starts it: refused for its
        # pixels after several keepalive waits, it answers with the 400 a
        # request of them all meets, which Claude Code takes images out on,
        # not with an error event in a stream already opened with a 200.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.05))

        def blocks(messages):
            converted = []
            for message in messages:
                if isinstance(message["content"], str):
                    converted.append(message)
                    continue
                content = []
                for part in message["content"]:
                    if part["type"] != "image_url":
                        content.append(part)
                        continue
                    url = part["image_url"]["url"]
                    media_type, _, data = url.partition(";base64,")
                    source = {
                        "type": "base64",
                        "media_type": media_type.removeprefix("data:"),
                        "data": data,
                    }
                    content.append({"type": "image", "source": source})
                converted.append({"role": message["role"], "content": content})
            return converted

        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(messages=blocks(first))
        )
        self.assertEqual(status, 200, payload)
        runtime.manual = True
        answered = {}

        def stream():
            connection, response = harness.open_stream(
                "/v1/messages", anthropic_body(messages=blocks(second), stream=True)
            )
            answered["status"], answered["body"] = response.status, response.read()
            connection.close()

        streaming = threading.Thread(target=stream)
        streaming.start()
        for _ in range(500):
            if len(runtime.calls) == 2:
                break
            threading.Event().wait(0.01)
        self.assertTrue(runtime.calls[-1].request.frame.image_spans[0].pixels_omitted)
        threading.Event().wait(0.3)
        runtime.calls[-1].complete(error=needed)
        streaming.join(5)
        self.assertEqual(answered["status"], 400, answered["body"])
        message = json.loads(answered["body"])["error"]["message"]
        self.assertTrue(
            message.startswith(
                "messages.0.content.1.image: images exceed the request size limit"
            ),
            message,
        )
        self.assertEqual(len(runtime.requests), 2)

    def test_a_resend_past_the_frame_is_refused_as_a_request_past_it_is(self):
        # Neither screenshot fits beside the other in the frame: the turn sent
        # again with both is refused as 1.8.0 refused the turn, in Messages
        # naming its oldest image, which Claude Code then takes out.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime(
            Plan([[4]]), Plan(exception=needed), Plan([[4]]), Plan(exception=needed)
        )
        harness, first, second = self.screenshot_turns(runtime)
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        # Refused as the request with them all is, in its words.
        self.assertEqual(status, 400, payload)
        message = json.loads(payload)["error"]["message"]
        self.assertTrue(
            message.startswith("images exceed the request size limit"), message
        )
        self.assertEqual(len(runtime.requests), 2)

        def block(message):
            url = message["content"][1]["image_url"]["url"]
            media_type, _, data = url.partition(";base64,")
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type.removeprefix("data:"),
                    "data": data,
                },
            }

        messages = [
            {"role": "user", "content": [block(first[0])]},
            {"role": "assistant", "content": "a red square"},
            {"role": "user", "content": [block(second[2])]},
        ]
        harness.request("POST", "/v1/messages", anthropic_body(messages=messages[:1]))
        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(messages=messages)
        )
        self.assertEqual(status, 400, payload)
        message = json.loads(payload)["error"]["message"]
        self.assertTrue(
            message.startswith(
                "messages.0.content.0.image: images exceed the request size limit"
            ),
            message,
        )
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)

    def test_a_messages_turn_holds_its_data_urls_for_a_resend_not_its_messages(
        self,
    ):
        # What sends a Messages turn again holds its images' data URLs, which
        # it decodes, and where its oldest image lies, which a refusal past
        # the frame names; not the turn's messages, whose image blocks hold
        # every image's base64 again, until its output begins.
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )

        def blocks(messages):
            converted = []
            for message in messages:
                if isinstance(message["content"], str):
                    converted.append(message)
                    continue
                content = []
                for part in message["content"]:
                    if part["type"] != "image_url":
                        content.append(part)
                        continue
                    url = part["image_url"]["url"]
                    media_type, _, data = url.partition(";base64,")
                    source = {
                        "type": "base64",
                        "media_type": media_type.removeprefix("data:"),
                        "data": data,
                    }
                    content.append({"type": "image", "source": source})
                converted.append({"role": message["role"], "content": content})
            return converted

        status, _, payload = harness.request(
            "POST", "/v1/messages", anthropic_body(messages=blocks(first))
        )
        self.assertEqual(status, 200, payload)
        blocked = Plan([[4]], block=True)
        runtime.plans[:] = [blocked]
        answered = {}

        def turn():
            answered["status"] = harness.request(
                "POST", "/v1/messages", anthropic_body(messages=blocks(second))
            )[0]

        sending = threading.Thread(target=turn)
        sending.start()
        self.assertTrue(blocked.started.wait(5))
        (state,) = harness.backend.active.values()
        held, pending, seen = set(), [state.job.resend_images], set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, str):
                held.add(value)
            elif isinstance(value, partial):
                pending += [*value.args, *value.keywords.values()]
            elif isinstance(value, dict):
                pending += [*value.keys(), *value.values()]
            elif isinstance(value, (list, tuple)):
                pending += value
        blocked.release.set()
        sending.join(5)
        self.assertEqual(answered["status"], 200)
        urls = [message["content"][-1]["image_url"]["url"] for message in second[::2]]
        self.assertLessEqual(set(urls), held)
        self.assertIn("messages.0.content.1.image", held)
        for url in urls:
            self.assertNotIn(url.partition(";base64,")[2], held)

    def test_a_turn_s_last_image_goes_again_with_the_next_turn(self):
        # The engine keeps a prompt's state at its last whole KV page before
        # the generation prompt: a turn's last screenshot, which ends past it,
        # goes again with the next turn, and is left out from the one after.
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer(), max_context=4096)
        turns = [image_message(png_data_url((50 * turn, 30, 30))) for turn in (1, 2, 3)]
        for count in (1, 2, 3):
            messages = []
            for turn in turns[:count]:
                messages += [turn, {"role": "assistant", "content": "seen"}]
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(messages=messages[:-1])
            )
            self.assertEqual(status, 200, payload)
        self.assertEqual(
            [
                [span.pixels_omitted for span in request.frame.image_spans]
                for request in runtime.requests
            ],
            [[False], [False, False], [True, False, False]],
        )

    def test_an_image_a_request_repeats_carries_its_pixels_after_the_first(self):
        # The second turn's screenshot is the first's again (the screen did
        # not change), and the third turn's twice: past the prefix that holds
        # the first, each carries the pixels the first leaves out.
        runtime = FakeRuntime()
        harness, first, _ = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        again = [*first, {"role": "assistant", "content": "a red square"}, *first]
        for messages in (first, again, [*again, *again[1:]]):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(messages=messages)
            )
            self.assertEqual(status, 200, payload)
        self.assertEqual(
            [
                [span.pixels_omitted for span in request.frame.image_spans]
                for request in runtime.requests
            ],
            [[False], [True, False], [True, False, False]],
        )

    def test_a_refusal_after_the_output_began_is_retried_by_the_client(self):
        # A suspended request whose prefix went after its output began cannot
        # be sent again under the output its client has: it ends 503
        # image_pixels_needed, and its images are forgotten, so the client's
        # retry carries every pixel.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        runtime.manual = True
        job = harness.app.prepare(chat_body(messages=second), deadline=FOREVER)
        harness.backend.submit(job)
        call = runtime.calls[-1]
        self.assertTrue(call.request.frame.image_spans[0].pixels_omitted)
        call.emit(native_wire.StartEvent(call.request_id, 0, 0))
        call.emit(native_wire.TokensEvent(call.request_id, 0, (4,)))
        call.complete(error=needed)
        kinds = []
        while not kinds or kinds[-1] not in ("done", "error"):
            kind, error = job.events.get(timeout=5)
            kinds.append(kind)
        self.assertEqual(kinds, ["start", "text", "error"])
        self.assertEqual((error.status, error.code), (503, "image_pixels_needed"))
        self.assertEqual(len(runtime.requests), 2)
        self.assertEqual(self.image_status(harness), (0, 0))
        self.assertEqual(harness.backend.active, {})
        runtime.manual = False
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(messages=second)
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            [span.pixels_omitted for span in runtime.requests[-1].frame.image_spans],
            [False, False],
        )

    def test_a_request_lets_go_of_its_images_once_they_cannot_go_again(self):
        # What sends a request again holds its images' sources, its data
        # URLs: the job lets go of them once it is sent again or its output
        # begins, as it lets go of its pixels once its frame is written,
        # rather than hold them while it decodes.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        for plans in (
            [Plan([[4]], block=True)],
            [Plan(exception=needed), Plan([[4]], block=True)],
        ):
            runtime.plans[:] = plans
            job = harness.app.prepare(chat_body(messages=second), deadline=FOREVER)
            harness.backend.submit(job)
            self.assertTrue(plans[-1].started.wait(5))
            # A run that started without output may still be refused them.
            self.assertEqual(job.resend_images is None, len(plans) == 2)
            plans[-1].release.set()
            kinds = []
            while not kinds or kinds[-1] not in ("done", "error"):
                kinds.append(job.events.get(timeout=5)[0])
            self.assertEqual(kinds[-1], "done")
            self.assertIsNone(job.resend_images)

    def test_a_request_s_images_count_against_the_body_budget_while_held(self):
        # The data URLs a request that leaves pixels out holds to send it
        # again count against the request body budget for as long as it
        # holds them: until its output begins, or until its resend has taken
        # them.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        budget = harness.server.request_bodies
        sources = sum(
            len(message["content"][-1]["image_url"]["url"]) for message in second[::2]
        )
        held = Plan([[4]], block=True, after_terminal=True)
        resent = Plan([[4]], block=True)
        for plans in ([held], [Plan(exception=needed), resent]):
            runtime.plans[:] = plans
            answered = {}

            def turn(answered=answered):
                answered["status"] = harness.request(
                    "POST", "/v1/chat/completions", chat_body(messages=second)
                )[0]

            sending = threading.Thread(target=turn)
            sending.start()
            self.assertTrue(plans[-1].started.wait(5))
            if plans[-1] is held:
                # Started, without output: its images may go again.
                self.assertEqual(budget.stats()["active"], sources)
                held.release.set()
                self.assertTrue(held.terminal.wait(5))
                held.terminal_release.set()
            else:
                # Sent again: its images go no more.
                for _ in range(500):
                    if not budget.stats()["active"]:
                        break
                    threading.Event().wait(0.01)
                self.assertEqual(budget.stats()["active"], 0)
                resent.release.set()
            sending.join(5)
            self.assertEqual(answered["status"], 200)
            self.assertEqual(budget.stats()["active"], 0)

    def test_a_request_waiting_for_its_pixels_ends_with_what_ends_it(self):
        # A resend whose images fail ends the request with that error; one
        # its client cancels while it waits, and one the server closes over,
        # ends as such, and none is sent again.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        runtime.plans[:] = [Plan(exception=needed)]
        with mock.patch.object(
            harness.app,
            "_resent_images",
            side_effect=errors.APIError(400, "Could not process image"),
        ):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(messages=second)
            )
        self.assertEqual(
            (status, json.loads(payload)["error"]["message"]),
            (400, "Could not process image"),
        )
        self.assertEqual(len(runtime.requests), 2)
        self.assertEqual(harness.backend.active, {})
        for end in ("cancel", "close"):
            with self.subTest(end=end):
                harness.request(
                    "POST", "/v1/chat/completions", chat_body(messages=first)
                )
                runtime.plans[:] = [Plan(exception=needed)]
                waiting, release = threading.Event(), threading.Event()
                resend = harness.app._resent_images

                def held(*args):
                    waiting.set()
                    release.wait(5)
                    return resend(*args)

                sent = len(runtime.requests)
                with mock.patch.object(harness.app, "_resent_images", side_effect=held):
                    job = harness.app.prepare(
                        chat_body(messages=second), deadline=FOREVER
                    )
                    harness.backend.submit(job)
                    self.assertTrue(waiting.wait(5))
                    if end == "cancel":
                        harness.backend.cancel(
                            job,
                            errors.APIError(
                                504, "request timed out", "request_timeout"
                            ),
                        )
                    else:
                        harness.backend.close()
                    release.set()
                    # The fake engine starts the refused run first.
                    kind, error = job.events.get(timeout=5)
                    if kind == "start":
                        kind, error = job.events.get(timeout=5)
                self.assertEqual(kind, "error")
                self.assertEqual(error.status, 504 if end == "cancel" else 503)
                self.assertEqual(len(runtime.requests), sent + 1)
                self.assertEqual(harness.backend.active, {})

    def test_a_resend_that_cannot_start_ends_its_request_alone(self):
        # The thread that would send a refused request again cannot start
        # (the process is out of threads): the request ends with its refusal,
        # which a retry with every image's pixels answers, and the thread
        # that ends every request goes on ending the others.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        thread = threading.Thread

        class Exhausted(thread):
            def start(self):
                if self.name == "splash-image-resend":
                    raise RuntimeError("can't start new thread")
                super().start()

        runtime.plans[:] = [Plan(exception=needed)]
        with mock.patch("server.backend.threading.Thread", Exhausted):
            job = harness.app.prepare(chat_body(messages=second), deadline=FOREVER)
            harness.backend.submit(job)
            kind, error = job.events.get(timeout=5)
            if kind == "start":
                kind, error = job.events.get(timeout=5)
        self.assertEqual(
            (kind, error.status, error.code), ("error", 503, "image_pixels_needed")
        )
        self.assertEqual(len(runtime.requests), 2)
        self.assertEqual(harness.backend.resending, {})
        self.assertEqual(harness.backend.active, {})
        self.assertIsNone(job.resend_images)
        self.assertTrue(harness.backend.finalizer.is_alive())
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body()
        )
        self.assertEqual(status, 200, payload)

    def test_a_resend_waits_for_a_preparation_slot(self):
        # Sending a refused request again prepares its images, decoding those
        # the image cache let go of, as a request does: under a preparation
        # slot, which bounds how many prepare at once. It waits while every
        # slot is held, and goes once one is free.
        needed = api.engine_runtime.RequestFailed(
            2, b"image_pixels_needed", b"no pixels", retryable=True
        )
        runtime = FakeRuntime()
        harness, first, second = self.screenshot_turns(runtime)
        self.enterContext(
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1 << 20)
        )
        harness.request("POST", "/v1/chat/completions", chat_body(messages=first))
        app = harness.app
        job = app.prepare(chat_body(messages=second), deadline=FOREVER)
        held = 0
        while app.preparation_slots.acquire(blocking=False):
            held += 1
        self.assertGreater(held, 0)
        runtime.plans[:] = [Plan(exception=needed)]
        harness.backend.submit(job)
        for _ in range(500):
            if app.preparation_waiting:
                break
            threading.Event().wait(0.01)
        self.assertEqual(app.preparation_waiting, 1)
        threading.Event().wait(0.2)
        self.assertEqual(len(runtime.requests), 2)
        for _ in range(held):
            app.preparation_slots.release()
        kinds = []
        while not kinds or kinds[-1] not in ("done", "error"):
            kinds.append(job.events.get(timeout=5)[0])
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(len(runtime.requests), 3)
        self.assertEqual(app.preparation_active, 0)

    def test_only_the_engine_running_now_under_the_salt_was_sent_an_image(self):
        # A request of another cache salt, one after the engine restarted and
        # one after a cancelled request carry the image's pixels.
        runtime = FakeRuntime()
        harness, first, _ = self.screenshot_turns(runtime)

        def omitted(**fields):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(messages=first, **fields)
            )
            self.assertEqual(status, 200, payload)
            return runtime.requests[-1].frame.image_spans[0].pixels_omitted

        self.assertFalse(omitted())
        self.assertTrue(omitted())
        self.assertFalse(omitted(cache_salt="another"))
        self.assertTrue(omitted(cache_salt="another"))
        self.assertEqual(self.image_status(harness), (2, 0))
        runtime.restart_count += 1
        # /status counts the images the engine running now was sent: none.
        self.assertEqual(self.image_status(harness), (0, 0))
        self.assertFalse(omitted())
        self.assertTrue(omitted())
        forget_sent_images(harness)
        cancelled = Plan([[4]])
        cancelled.ended.set()
        runtime.plans.append(cancelled)
        self.assertFalse(omitted())
        self.assertFalse(omitted())

    def test_image_size_is_checked_before_pixel_concatenation(self):
        app = self.harness(FakeRuntime(), tokenizer=ImagePadTokenizer()).app

        class UnmaterializedPixels:
            def __len__(self):
                return native_wire.MAX_FRAME_PAYLOAD_BYTES

        # No huge buffer: trying to concatenate this sentinel raises TypeError.
        # The size guard must reject using lengths alone, before any copy.
        image = SimpleNamespace(
            tokens=4,
            pixels=UnmaterializedPixels(),
            grid_height=4,
            grid_width=4,
            digest_lo=0,
            digest_hi=0,
        )
        pad = app.tokenizer.convert_tokens_to_ids(QWEN.image_pad)
        with self.assertRaisesRegex(api.APIError, "request size limit"):
            app._expand_image_pads([pad], [image], [0])

    def test_language_only_rejects_media_before_decoding_or_rendering(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=65536, vision=False
        )
        image = png_data_url()
        pdf = base64.b64encode(pdf_bytes()).decode()
        pdf_url = "data:application/pdf;base64," + pdf
        chat = {
            "image_url": {"type": "image_url", "image_url": {"url": image}},
            "file": {
                "type": "file",
                "file": {"filename": "a.pdf", "file_data": pdf_url},
            },
        }
        responses = {
            "input_image": {"type": "input_image", "image_url": image},
            "input_file": {
                "type": "input_file",
                "filename": "a.pdf",
                "file_data": pdf_url,
            },
        }
        anthropic = {
            "image": {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image.partition(",")[2],
                },
            },
            "document": {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": pdf,
                },
            },
        }
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "look", "arguments": "{}"},
        }
        modality = {
            "image_url": "image",
            "input_image": "image",
            "image": "image",
            "file": "PDF",
            "input_file": "PDF",
            "document": "PDF",
        }
        # Every API, with each part in a user turn and in a tool result.
        cases = []
        for kind, part in chat.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": [part]},
            ]
            for path in ("/v1/chat/completions", "/apply-template"):
                for messages in ([{"role": "user", "content": [part]}], tool_result):
                    cases.append((path, kind, chat_body(messages=messages)))
        for kind, part in responses.items():
            tool_result = [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "look",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_1", "output": [part]},
            ]
            for items in ([{"role": "user", "content": [part]}], tool_result):
                cases.append(("/v1/responses", kind, responses_body(input=items)))
            # Stored history is normalized with the new input, like any item.
            history_id = f"resp_{kind}"
            harness.app.response_store.put(
                {"id": history_id}, [{"role": "user", "content": [part]}]
            )
            cases.append(
                (
                    "/v1/responses",
                    kind,
                    responses_body(input="again", previous_response_id=history_id),
                )
            )
        for kind, block in anthropic.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "look",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [block],
                        }
                    ],
                },
            ]
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                for messages in ([{"role": "user", "content": [block]}], tool_result):
                    cases.append((path, kind, anthropic_body(messages=messages)))
        with (
            mock.patch.object(
                images,
                "decode_data_url",
                wraps=images.decode_data_url,
            ) as decode,
            mock.patch.object(
                documents, "pdf_content", wraps=documents.pdf_content
            ) as render,
        ):
            for path, kind, body in cases:
                with self.subTest(path=path, kind=kind):
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 400, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["message"],
                        f"{modality[kind]} input is not supported: "
                        "this model is serving without vision",
                    )
            decode.assert_not_called()
            render.assert_not_called()
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        self._wait_for_http_active(harness.server.request_bodies, 0)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body()
        )
        self.assertEqual(status, 200, payload)

    def test_conversions_leave_media_to_message_normalization(self):
        image = png_data_url()
        document = document_block(title="Report", context="Fixture")
        anthropic = anthropic_dialect.to_chat_prompt
        responses = responses_dialect.to_chat_body
        with (
            mock.patch.object(images, "decode_data_url", side_effect=AssertionError),
            mock.patch.object(documents, "_render", side_effect=AssertionError),
        ):
            converted = {
                "responses": responses(
                    {},
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": image},
                                {"type": "input_file", "file_data": image},
                            ],
                        }
                    ],
                )[0]["messages"],
                "anthropic": anthropic(
                    {
                        "model": "m",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": image.partition(",")[2],
                                        },
                                    },
                                    document,
                                ],
                            }
                        ],
                    },
                    thinking_resolver=no_signed_thinking,
                )["messages"],
            }
        for shape, messages in converted.items():
            with self.subTest(shape=shape):
                kinds = [part["type"] for part in messages[0]["content"]]
                self.assertEqual(kinds[0], "image_url")
                self.assertEqual(kinds[-1], "file")
                with self.assertRaisesRegex(api.APIError, "^image input"):
                    chat_messages.normalize_messages(messages, vision=False)
                with self.assertRaisesRegex(api.APIError, "^PDF input"):
                    chat_messages.normalize_messages(
                        [{"role": "user", "content": messages[0]["content"][1:]}],
                        vision=False,
                    )
        # The document's PDF renders after its title and context.
        self.assertEqual(
            documents.render_files(
                chat_messages.normalize_messages(converted["anthropic"], vision=True),
                deadline=FOREVER,
                without_slot=nullcontext,
            )[0]["content"][1:],
            [
                {"type": "text", "text": "Report\n"},
                {"type": "text", "text": "Fixture\n"},
                *render_pdf(),
            ],
        )

    def test_image_count_is_checked_before_decoding(self):
        # A request carries 1,024 images, the engine's count; the 1,025th is
        # refused before any is decoded.
        app = self.harness(FakeRuntime(), tokenizer=ImagePadTokenizer()).app
        part = image_message()["content"][1]
        limit = 1024
        messages = [
            {"role": "user", "content": [part] * limit},
            {"role": "tool", "content": [part]},
        ]
        with mock.patch.object(images, "decode_data_url") as decode:
            with self.assertRaisesRegex(api.APIError, "at most 1024 images"):
                app._prepare_images(messages, FOREVER, check_context=False)
            decode.assert_not_called()
        self.assertEqual(app.images.stats()["request_bytes"], 0)
        prepared = app._prepare_images(messages[:1], FOREVER, check_context=False)
        self.assertEqual(len(prepared), limit)
        del prepared
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_image_context_is_checked_before_expanding_placeholders(self):
        app = self.harness(FakeRuntime(), tokenizer=ImagePadTokenizer()).app
        image = SimpleNamespace(
            tokens=app.max_context,
            pixels=b"",
            grid_height=16,
            grid_width=32,
            digest_lo=0,
            digest_hi=0,
        )
        pad = app.tokenizer.convert_tokens_to_ids(QWEN.image_pad)
        with self.assertRaisesRegex(api.APIError, "context window"):
            app._expand_image_pads([pad], [image], [0])

    def test_image_preparation_stops_at_aggregate_budget(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=1, pixels=b"x" * 512)
        messages = [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    }
                ]
                * 3
            }
        ]
        with (
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1024),
            mock.patch.object(app.images, "prepare", return_value=image) as prepare,
            self.assertRaisesRegex(api.APIError, "request size limit"),
        ):
            app._prepare_images(messages, FOREVER)
        self.assertEqual(prepare.call_count, 2)

    def test_image_preparation_stops_once_the_request_expires(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=1, pixels=b"x")
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        clock = [100.0]

        def prepare(*_args):
            # Each image takes a second.
            clock[0] += 1.0
            return image

        with (
            mock.patch.object(
                errors, "time", SimpleNamespace(monotonic=lambda: clock[0])
            ),
            mock.patch.object(app.images, "prepare", side_effect=prepare) as prepared,
            self.assertRaises(api.APIError) as caught,
        ):
            app._prepare_images([{"content": [part] * 3}], 100.5)
        self.assertEqual(caught.exception.status, 504)
        self.assertEqual(prepared.call_count, 1)
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_image_request_budget_is_held_by_a_prepared_request_and_recovers(self):
        app = self.harness(
            FakeRuntime(), tokenizer=ImagePadTokenizer(), max_context=1024
        ).app
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 256 * 256 * 3)
        )
        app.images = images.ImageCache()
        job = app.prepare(chat_body(messages=[image_message()]), deadline=FOREVER)
        with self.assertRaisesRegex(api.APIError, "image memory budget") as failure:
            app.prepare(chat_body(messages=[image_message()]), deadline=FOREVER)
        self.assertEqual(failure.exception.status, 503)
        del job
        self.assertEqual(app.images.stats()["request_bytes"], 0)
        job = app.prepare(chat_body(messages=[image_message()]), deadline=FOREVER)
        self.assertGreater(app.images.stats()["request_bytes"], 0)
        del job
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_an_image_request_leaves_no_charge_once_it_ends(self):
        # Qwen4's template rejects the medium effort, and none with thinking
        # off, which Splash then renders as high and as thinking off: a
        # Messages request without thinking renders so too. Jinja keeps the
        # frames of each error it raises in reference cycles, which hold the
        # request's: with the cycle collector off, as it is between its runs,
        # each such request left its image charged, and a budget of one image
        # refused the next. So did a template's refusal, and a generation
        # whose effort, set in chat_template_kwargs, the template rejected
        # for the first time.
        enabled = gc.isenabled()
        gc.disable()
        if enabled:
            self.addCleanup(gc.enable)
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 256 * 256 * 3)
        )
        # The rejections the startup probe has met, and nothing else.
        self.enterContext(mock.patch.object(chat_templates, "_REJECTED_EFFORTS", set()))
        harness = self.harness(
            FakeRuntime(), tokenizer=Qwen4ImageTokenizer(), max_context=4096
        )
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": png_data_url().split(",", 1)[1],
            },
        }
        messages = anthropic_body(messages=[{"role": "user", "content": [image]}])
        for path, ask, body, expected in (
            (
                "/v1/chat/completions",
                "medium",
                chat_body(messages=[image_message()], reasoning_effort="medium"),
                200,
            ),
            (
                "/v1/chat/completions",
                "thinking off",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"enable_thinking": False},
                ),
                200,
            ),
            ("/v1/messages", "thinking off", messages, 200),
            ("/v1/messages/count_tokens", "thinking off", messages, 200),
            (
                "/v1/chat/completions",
                "medium in chat_template_kwargs",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"reasoning_effort": "medium"},
                ),
                200,
            ),
            (
                "/v1/chat/completions",
                "a preserve_thinking the template refuses",
                chat_body(
                    messages=[image_message()],
                    chat_template_kwargs={"preserve_thinking": "x"},
                ),
                400,
            ),
        ):
            with self.subTest(path=path, ask=ask):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, expected, payload)
                self.assertEqual(harness.app.images.stats()["request_bytes"], 0)

    def test_an_image_that_cannot_be_decoded_is_refused_in_anthropic_s_words(self):
        # Half of a PNG, as a file cut short on its way: each tower's
        # preparation refuses it in the words Claude Code acts on, and a
        # Messages request that holds it gets them in a 400.
        payload = png_bytes(64, 64)
        cut = payload[: len(payload) // 2]
        for prepare in (images.prepare, images.prepare_inkling):
            with self.subTest(prepare=prepare.__name__):
                with self.assertRaises(images.ImageError) as refused:
                    prepare(cut)
                self.assertEqual(str(refused.exception), "Could not process image")
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        source = {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(cut).decode(),
        }
        status, _, body = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this?"},
                            {"type": "image", "source": source},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 400, body)
        error = json.loads(body)
        self.assertEqual(error["type"], "error")
        self.assertEqual(
            (error["error"]["type"], error["error"]["message"]),
            ("invalid_request_error", "Could not process image"),
        )
        self.assertEqual(runtime.requests, [])

    def test_anthropic_and_responses_images_reach_the_same_pipeline(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        url = png_data_url((30, 30, 200))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "before"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type.removeprefix("data:"),
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": "after"},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]],
            ["text", "image_url", "text"],
        )
        self.assertEqual(len(runtime.requests[0].frame.image_spans), 1)

        status, _, _ = harness.request(
            "POST",
            "/v1/responses",
            responses_body(
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "look"},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(runtime.requests[1].frame.image_spans), 1)
        self.assertEqual(
            runtime.requests[1].frame.image_spans, runtime.requests[0].frame.image_spans
        )

    def test_a_messages_request_past_an_image_limit_names_its_oldest(self):
        # 1,025 images, the oldest in a tool result as Claude Code's Read
        # sends one: the refusal names that block, which Claude Code then
        # replaces with a note. 1,024 are taken. The same holds past the
        # request frame's limit on the images' pixels, which the refusal
        # tells apart from the context's.
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(
            runtime, tokenizer=ImagePadTokenizer(), max_context=131072
        )
        media_type, _, data = png_data_url((30, 200, 30)).partition(";base64,")
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type.removeprefix("data:"),
                "data": data,
            },
        }

        def body(images):
            return anthropic_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "ok"}, image],
                            },
                            {"type": "text", "text": "and these"},
                            *[image] * (images - 1),
                        ],
                    },
                ]
            )

        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            with self.subTest(path=path):
                status, _, refused = harness.request("POST", path, body(1025))
                self.assertEqual(status, 400, refused)
                self.assertEqual(
                    json.loads(refused)["error"]["message"],
                    "messages.2.content.0.tool_result.content.1.image: "
                    "requests support at most 1024 images",
                )
        self.assertEqual(runtime.requests, [])
        status, _, taken = harness.request("POST", "/v1/messages", body(1024))
        self.assertEqual(status, 200, taken)
        self.assertEqual(len(runtime.requests[0].frame.image_spans), 1024)
        # The oldest in a user's own content.
        plain = anthropic_body(
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "yes"},
                {"role": "user", "content": [{"type": "text", "text": "these"}, image]},
                {"role": "assistant", "content": "seen"},
                {"role": "user", "content": [image] * 1024},
            ]
        )
        status, _, refused = harness.request("POST", "/v1/messages", plain)
        self.assertEqual(status, 400, refused)
        self.assertEqual(
            json.loads(refused)["error"]["message"],
            "messages.2.content.1.image: requests support at most 1024 images",
        )
        # Three images where the frame holds the pixels of two; two PDF pages
        # alone have no image block to name.
        forget_sent_images(harness)
        pixel_bytes = len(images.prepare(base64.b64decode(data)).pixels)
        limit = 5 * pixel_bytes // 2
        frame = (
            r"images exceed the request size limit: \d+ bytes > "
            f"{limit} bytes a request to the engine holds, mostly the images' "
            "pixels; compact the conversation or remove older images$"
        )
        with mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", limit):
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                with self.subTest(path=path):
                    status, _, refused = harness.request("POST", path, body(3))
                    self.assertEqual(status, 400, refused)
                    self.assertRegex(
                        json.loads(refused)["error"]["message"],
                        r"^messages\.2\.content\.0\.tool_result\.content\.1\."
                        "image: " + frame,
                    )
            pages = {"role": "user", "content": [document_block(pdf_bytes(pages=2))]}
            status, _, refused = harness.request(
                "POST", "/v1/messages", anthropic_body(messages=[pages])
            )
            self.assertEqual(status, 400, refused)
            self.assertRegex(json.loads(refused)["error"]["message"], "^" + frame)
            status, _, taken = harness.request("POST", "/v1/messages", body(2))
        self.assertEqual(status, 200, taken)
        self.assertEqual(len(runtime.requests[1].frame.image_spans), 2)

    def test_tool_results_carry_images_like_user_content(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        url = png_data_url((30, 200, 30))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            anthropic_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "captured"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type.removeprefix(
                                                "data:"
                                            ),
                                            "data": data,
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        request = runtime.requests[0].frame
        self.assertEqual(request.prompt_tokens, (101, *([50] * 64), 102))
        (span,) = request.image_spans
        self.assertEqual((span.offset, span.tokens), (1, 64))

        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "screenshot", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "captured"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

        # Responses tool outputs use the same image pixels and span geometry,
        # including when the tool result is replayed from stored history.
        for stream in (False, True):
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                responses_body(
                    stream=stream,
                    reasoning={"effort": "none"},
                    input=[
                        {"role": "user", "content": "screenshot it"},
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "screenshot",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "input_text", "text": "captured"},
                                {"type": "input_image", "image_url": url},
                            ],
                        },
                    ],
                ),
            )
            self.assertEqual(status, 200, payload)
            response = (
                response_events(payload)[-1]["response"]
                if stream
                else json.loads(payload)
            )
            rendered, _ = harness.tokenizer.templates[-1]
            self.assertEqual(rendered[-1]["role"], "tool")
            self.assertEqual(rendered[-1]["tool_call_id"], "call_1")
            self.assertEqual(
                [part["type"] for part in rendered[-1]["content"]],
                ["text", "image_url"],
            )
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )
            self.assertEqual(
                runtime.requests[-1].frame.image_pixels, request.image_pixels
            )
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                responses_body(previous_response_id=response["id"], input="look again"),
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )

    def test_responses_tool_images_reject_invalid_content_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        for content in (
            {"type": "input_image", "image_url": "https://example.com/image.png"},
            {"type": "input_image", "image_url": "data:image/png;base64,@@@"},
            {"type": "input_file", "file_id": "not-supported"},
        ):
            with self.subTest(content=content):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/responses",
                    responses_body(
                        input=[
                            {
                                "type": "function_call_output",
                                "call_id": "call_1",
                                "output": [content],
                            }
                        ]
                    ),
                )
                self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])

    def test_image_inputs_are_validated_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=ImagePadTokenizer())
        cases = (
            (
                [image_message("https://example.com/x.png")],
                "only data: image URLs",
            ),
            ([image_message("data:image/png;base64,@@@")], "not valid base64"),
            (
                [{"role": "user", "content": [{"type": "video", "video": "x"}]}],
                "video content is not supported",
            ),
            (
                [{"role": "user", "content": [{"type": "image_url", "image_url": 5}]}],
                "invalid image content part",
            ),
            (
                [
                    {
                        "role": "system",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ],
                "only text message content",
            ),
        )
        for messages, message in cases:
            with self.subTest(message=message):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", chat_body(messages=messages)
                )
                self.assertEqual(status, 400)
                self.assertIn(message, json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.requests, [])


if __name__ == "__main__":
    unittest.main()
