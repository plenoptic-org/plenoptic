import re
from collections import OrderedDict
from contextlib import nullcontext as does_not_raise
from math import pi

import einops
import imageio.v3 as iio
import numpy as np
import pytest
import scipy.ndimage
import torch
from numpy.random import randint
from skimage import color

import plenoptic as po
from conftest import DEVICE, IMG_DIR, PenaltyModule
from plenoptic.tensors import _check_tensor_equality


# used for load_images test as a folder that contains no images
@pytest.fixture()
def folder_with_no_images():
    return po.data.fetch_data("portilla_simoncelli_test_vectors.tar.gz")


class TestData:
    def test_load_images_fail(self):
        with pytest.raises(ValueError, match="All images must be the same shape"):
            po.load_images(
                [
                    IMG_DIR / "256" / "einstein.pgm",
                    IMG_DIR / "mixed" / "bubbles.png",
                ]
            )

    def test_load_images_non_image(self, folder_with_no_images):
        err = pytest.raises(ValueError, match="None of the files found")
        warn = pytest.warns(UserWarning, match="Unable to load in file")
        with err, warn:
            po.load_images(folder_with_no_images.parent)

    def test_load_images_sort(self):
        imgs = po.load_images(IMG_DIR / "256")
        sorted_paths = [
            "color_wheel.jpg",
            "curie.pgm",
            "einstein.pgm",
            "metal.pgm",
            "nuts.pgm",
        ]
        sorted_paths = [IMG_DIR / "256" / f for f in sorted_paths]
        imgs_2 = []
        for p in sorted_paths:
            img = iio.imread(p)
            img = img / 255
            if img.ndim == 3:
                img = color.rgb2gray(img)
            imgs_2.append(imgs)
        imgs_2 = torch.as_tensor(np.array(imgs_2), dtype=torch.float32)
        torch.equal(imgs, imgs_2)

    def test_load_images_paths(self):
        sorted_paths = [
            "color_wheel.jpg",
            "curie.pgm",
            "einstein.pgm",
            "metal.pgm",
            "nuts.pgm",
        ]
        sorted_paths = [IMG_DIR / "256" / f for f in sorted_paths]
        imgs = po.load_images(sorted_paths)
        imgs_2 = []
        for p in sorted_paths:
            img = iio.imread(p)
            img = img / 255
            if img.ndim == 3:
                img = color.rgb2gray(img)
            imgs_2.append(imgs)
        imgs_2 = torch.as_tensor(np.array(imgs_2), dtype=torch.float32)
        torch.equal(imgs, imgs_2)

    def test_load_images_custom_sort(self):
        imgs = po.load_images(IMG_DIR / "256", sorted_key=lambda x: x.name[1])
        sorted_paths = [
            "metal.pgm",
            "einstein.pgm",
            "color_wheel.jpg",
            "curie.pgm",
            "nuts.pgm",
        ]
        sorted_paths = [IMG_DIR / "256" / f for f in sorted_paths]
        imgs_2 = []
        for p in sorted_paths:
            img = iio.imread(p)
            img = img / 255
            if img.ndim == 3:
                img = color.rgb2gray(img)
            imgs_2.append(imgs)
        imgs_2 = torch.as_tensor(np.array(imgs_2), dtype=torch.float32)
        torch.equal(imgs, imgs_2)

    def test_load_images_custom_sort_fail(self):
        imgs = list((IMG_DIR / "256").iterdir())
        with pytest.raises(ValueError, match="When paths argument is"):
            imgs = po.load_images(imgs, sorted_key=lambda x: x.name[1])

    def test_load_images_some_non_image(self):
        test_dir = po.data.fetch_data("load_image_test.tar.gz")
        warn = pytest.warns(UserWarning, match="Unable to load in file")
        # imageio 2.38.0 adds this warning, which we hit because when imageio can't
        # figure out the right plugin it cycles through all of them (and DICOM raises
        # this warning). This warning will thus not be raised when imageio is older than
        # that
        iio_warn = pytest.warns(DeprecationWarning, match="The legacy `DICOM` plugin")
        with warn, iio_warn:
            po.load_images(test_dir)

    def test_load_image_notfound(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="File .* not found!"):
            po.load_images(tmp_path / "test.png")

    def test_load_images_notfound(self, tmp_path, einstein_img):
        iio.imwrite(tmp_path / "einstein.pgm", po.to_numpy(einstein_img).squeeze())
        with pytest.raises(FileNotFoundError, match="File .* not found!"):
            po.load_images([tmp_path / "test.png", tmp_path / "einstein.pgm"])

    @pytest.mark.parametrize("filename", ["color_wheel.jpg", "einstein.pgm"])
    def test_load_images_color(self, filename):
        img = po.load_images(IMG_DIR / "256" / filename, as_gray=False)
        assert img.shape[1] == 3, "Didn't load image in color!"

    @pytest.mark.parametrize(
        "paths",
        [
            IMG_DIR / "mixed",
            IMG_DIR / "256" / "einstein.pgm",
            [IMG_DIR / "256" / "einstein.pgm", IMG_DIR / "256" / "curie.pgm"],
        ],
    )
    @pytest.mark.parametrize("as_gray", [True, False])
    def test_load_images(self, paths, as_gray):
        if paths == IMG_DIR / "mixed":
            # there are images of different sizes in here, which means we should raise
            # an Exception
            with pytest.raises(ValueError):
                images = po.load_images(paths, as_gray)
        else:
            images = po.load_images(paths, as_gray)
            assert images.ndimension() == 4, "load_images did not return a 4d tensor!"


class TestSignal:
    def test_polar_amplitude_zero(self):
        a = torch.rand(10, device=DEVICE) * -1
        b = po.process.rescale(torch.randn(10, device=DEVICE), -pi / 2, pi / 2)

        with pytest.raises(ValueError) as _:
            _, _ = po.process.polar_to_rectangular(a, b)

    def test_coordinate_identity_transform_rectangular(self):
        dims = (10, 5, 256, 256)
        x = torch.randn(dims, device=DEVICE)
        y = torch.randn(dims, device=DEVICE)

        z = po.process.polar_to_rectangular(
            *po.process.rectangular_to_polar(torch.complex(x, y))
        )

        assert torch.linalg.vector_norm((x - z.real).flatten(), ord=2) < 1e-3
        assert torch.linalg.vector_norm((y - z.imag).flatten(), ord=2) < 1e-3

    def test_coordinate_identity_transform_polar(self):
        dims = (10, 5, 256, 256)

        # ensure vec len a is non-zero by adding .1 and then re-normalizing
        a = torch.rand(dims, device=DEVICE) + 0.1
        a = a / a.max()
        b = po.process.rescale(torch.randn(dims, device=DEVICE), -pi / 2, pi / 2)

        A, B = po.process.rectangular_to_polar(po.process.polar_to_rectangular(a, b))

        assert torch.linalg.vector_norm((a - A).flatten(), ord=2) < 1e-3
        assert torch.linalg.vector_norm((b - B).flatten(), ord=2) < 1e-3

    @pytest.mark.parametrize(
        "size, expectation",
        [
            (500, pytest.raises(ValueError, match="output_size is bigger than")),
            (256, does_not_raise()),
            (128, does_not_raise()),
            (127, does_not_raise()),
            (0, pytest.raises(ValueError, match="output_size must be positive")),
            (-10, pytest.raises(ValueError, match="output_size must be positive")),
            (10.0, pytest.raises(TypeError, match="output_size must be an int")),
            (torch.as_tensor(128), does_not_raise()),
            (np.asarray(128), does_not_raise()),
            (
                torch.as_tensor(128.0),
                pytest.raises(TypeError, match="output_size must be an int"),
            ),
            (
                [10, 10],
                pytest.raises(TypeError, match="output_size must be a single number"),
            ),
            (
                torch.as_tensor([10, 10]),
                pytest.raises(TypeError, match="output_size must be a single number"),
            ),
        ],
    )
    def test_center_crop(self, einstein_img, size, expectation):
        with expectation:
            cropped = po.process.center_crop(einstein_img, size)
            if cropped.shape[-1] != size:
                raise ValueError("Crop failed")
            if cropped.shape[-2] != size:
                raise ValueError("Crop failed")

    @pytest.mark.parametrize("n", range(1, 15))
    def test_autocorrelation(self, n, basic_stim):
        x = basic_stim
        x_centered = x - x.mean((2, 3), keepdim=True)
        a = po.process.autocorrelation(x_centered)
        a = po.process.center_crop(a, n)

        # autocorr with zero delay is variance
        assert (
            torch.abs(torch.var(x, dim=(2, 3)) - a[..., n // 2, n // 2]) < 1e-5
        ).all()

        # autocorr can be computed in signal domain directly with roll
        h = randint(-(n // 2), ((n + 1) // 2))
        assert (
            torch.abs(
                (x_centered * torch.roll(x_centered, h, dims=2)).sum((2, 3))
                / (x.shape[-2] * x.shape[-1])
                - a[..., n // 2 + h, n // 2]
            )
            < 1e-5
        ).all()

        w = randint(-(n // 2), ((n + 1) // 2))
        assert (
            torch.abs(
                (x_centered * torch.roll(x_centered, w, dims=3)).sum((2, 3))
                / (x.shape[-2] * x.shape[-1])
                - a[..., n // 2, n // 2 + w]
            )
            < 1e-5
        ).all()

    @pytest.mark.parametrize("size_A", [1, 3])
    @pytest.mark.parametrize("size_B", [1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    def test_add_noise(self, einstein_img, size_A, size_B, dtype):
        A = einstein_img.repeat(size_A, 1, 1, 1).to(dtype)
        B = size_B * [4]
        if size_A != size_B and size_A != 1 and size_B != 1:
            with pytest.raises(Exception):
                po.process.add_noise(A, B)
        else:
            assert po.process.add_noise(A, B).shape[0] == max(size_A, size_B)

    @pytest.mark.parametrize("factor", [0.5, 1, 1.5, 2, 1.1])
    @pytest.mark.parametrize("img_size", [256, 128, 200])
    def test_expand(self, factor, img_size, einstein_img):
        einstein_img = einstein_img.clone()[..., :img_size]
        if int(factor * img_size) != factor * img_size:
            expectation = pytest.raises(
                ValueError, match=r"factor \* x.shape\[-1\] must be"
            )
        elif int(factor * einstein_img.shape[-2]) != factor * einstein_img.shape[-2]:
            expectation = pytest.raises(
                ValueError, match=r"factor \* x.shape\[-2\] must be"
            )
        elif factor <= 1:
            expectation = pytest.raises(
                ValueError, match="factor must be strictly greater"
            )
        else:
            expectation = does_not_raise()
        with expectation:
            expanded = po.process.expand(einstein_img, factor)
            np.testing.assert_equal(
                expanded.shape[-2:],
                [factor * s for s in einstein_img.shape[-2:]],
            )

    @pytest.mark.parametrize("factor", [0.5, 1, 1.5, 2, 1.1])
    @pytest.mark.parametrize("img_size", [256, 128, 200])
    def test_shrink(self, factor, img_size, einstein_img):
        einstein_img = einstein_img.clone()[..., :img_size]
        if int(img_size / factor) != img_size / factor:
            expectation = pytest.raises(
                ValueError, match=r"x.shape\[-1\]/factor must be"
            )
        elif int(einstein_img.shape[-2] / factor) != einstein_img.shape[-2] / factor:
            expectation = pytest.raises(
                ValueError, match=r"x.shape\[-2\]/factor must be"
            )
        elif factor <= 1:
            expectation = pytest.raises(
                ValueError, match="factor must be strictly greater"
            )
        else:
            expectation = does_not_raise()
        with expectation:
            shrunk = po.process.shrink(einstein_img, factor)
            np.testing.assert_equal(
                shrunk.shape[-2:],
                [s / factor for s in einstein_img.shape[-2:]],
            )

    @pytest.mark.parametrize("batch_channel", [[1, 3], [2, 1], [2, 3]])
    def test_shrink_batch_channel(self, batch_channel, einstein_img):
        shrunk = po.process.shrink(einstein_img.repeat((*batch_channel, 1, 1)), 2)
        size = batch_channel + [s / 2 for s in einstein_img.shape[-2:]]
        np.testing.assert_equal(shrunk.shape, size)

    @pytest.mark.parametrize("batch_channel", [[1, 3], [2, 1], [2, 3]])
    def test_expand_batch_channel(self, batch_channel, einstein_img):
        expanded = po.process.expand(einstein_img.repeat((*batch_channel, 1, 1)), 2)
        size = batch_channel + [2 * s for s in einstein_img.shape[-2:]]
        np.testing.assert_equal(expanded.shape, size)

    @pytest.mark.parametrize("factor", [1.5, 2])
    @pytest.mark.parametrize("img", ["curie", "einstein", "metal", "nuts"])
    def test_expand_shrink(self, img, factor):
        # expand then shrink will be the same as the original image, up to this
        # fudge factor
        img = po.load_images(IMG_DIR / "256" / f"{img}.pgm").to(DEVICE)
        modified = po.process.shrink(po.process.expand(img, factor), factor)
        torch.testing.assert_close(img, modified, atol=2e-2, rtol=1e-6)

    @pytest.mark.parametrize("phase", [0, np.pi / 2, np.pi])
    def test_modulate_phase_correlation(self, phase):
        # here we create an image that has sinusoids at two frequencies, with
        # some phase offset. Because their frequencies are an octave apart,
        # they will show up in neighboring scales of the steerable pyramid
        # coefficients. Based on their phase offset, the coefficients should
        # either be correlated, uncorrelated, or anti-correlated, which is only
        # recoverable after using expand and doubling the phase of the lower
        # frequency one (this trick is used in th PS texture model)
        X = torch.arange(256).unsqueeze(1).repeat(1, 256) / 256 * 2 * torch.pi
        X = X.unsqueeze(0).unsqueeze(0)
        X = torch.sin(8 * X) + torch.sin(16 * X + phase)

        pyr = po.process.SteerablePyramidFreq(X.shape[-2:], is_complex=True)
        pyr_coeffs = pyr(X)
        a = pyr_coeffs[3][:, :, 2]
        b = pyr_coeffs[2][:, :, 2]
        a = po.process.expand(a, 2) / 4
        a = po.process.modulate_phase(a, 2)

        # this is the correlation as computed in the PS texture model, which is
        # where modulate phase is used
        corr = einops.einsum(a.real, b.real, "b c h w, b c h w -> b c")
        corr = corr / (torch.mul(*a.shape[-2:])) / (a.std() * b.std())

        tgt_corr = {0: 0.4999, np.pi / 2: 0, np.pi: -0.4999}[phase]

        np.testing.assert_allclose(corr, tgt_corr, rtol=1e-5, atol=1e-5)

    def test_modulate_phase_noreal(self):
        X = torch.arange(256).unsqueeze(1).repeat(1, 256) / 256 * 2 * torch.pi
        X = X.unsqueeze(0).unsqueeze(0)

        with pytest.raises(TypeError, match="x must be a complex-valued tensor"):
            po.process.modulate_phase(X)

    @pytest.mark.parametrize("batch_channel", [(1, 3), (2, 1), (2, 3)])
    def test_modulate_phase_batch_channel(self, batch_channel):
        X = torch.arange(256).unsqueeze(1).repeat(1, 256) / 256 * 2 * torch.pi
        X = X.unsqueeze(0).unsqueeze(0).repeat((*batch_channel, 1, 1))
        X = torch.sin(8 * X) + torch.sin(16 * X)

        pyr = po.process.SteerablePyramidFreq(X.shape[-2:], is_complex=True)
        pyr_coeffs = pyr(X)
        a = pyr_coeffs[3][:, :, 2]
        a = po.process.expand(a, 2) / 4
        a = po.process.modulate_phase(a, 2)

        # shape should be preferred
        np.testing.assert_equal(a.shape[:2], batch_channel)

        # because the signal is just repeated along the batch and channel dims,
        # modulated version should be too (ensures we're not mixing batch or
        # channel)
        np.testing.assert_array_equal(a, a.roll(1, 1))
        np.testing.assert_array_equal(a, a.roll(1, 0))


class TestStats:
    def test_stats(self):
        torch.manual_seed(0)
        B, D = 32, 512
        x = torch.randn(B, D)
        m = torch.mean(x, dim=1, keepdim=True)
        v = po.process.variance(x, mean=m, dim=1, keepdim=True)
        assert (
            torch.abs(v - torch.var(x, dim=1, keepdim=True, unbiased=False)) < 1e-5
        ).all()
        po.process.skew(x, mean=m, var=v, dim=1)
        k = po.process.kurtosis(x, mean=m, var=v, dim=1)
        assert torch.abs(k.mean() - 3) < 1e-1

        k = po.process.kurtosis(torch.rand(B, D), dim=1)
        assert k.mean() < 3

        scale = 2
        exp_samples1 = -scale * torch.log(torch.rand(B, D))
        exp_samples2 = -scale * torch.log(torch.rand(B, D))
        lap_samples = exp_samples1 - exp_samples2
        k = po.process.kurtosis(lap_samples, dim=1)
        assert k.mean() > 3

    @pytest.mark.parametrize("batch_channel", [(1, 1), (1, 3), (2, 1), (2, 3)])
    def test_var_multidim(self, batch_channel):
        B, D = 32, 512
        x = torch.randn(*batch_channel, B, D)
        var = po.process.variance(x, dim=(-1, -2))
        np.testing.assert_equal(var.shape, batch_channel)

    @pytest.mark.parametrize("batch_channel", [(1, 1), (1, 3), (2, 1), (2, 3)])
    def test_skew_multidim(self, batch_channel):
        B, D = 32, 512
        x = torch.randn(*batch_channel, B, D)
        skew = po.process.skew(x, dim=(-1, -2))
        np.testing.assert_equal(skew.shape, batch_channel)

    @pytest.mark.parametrize("batch_channel", [(1, 1), (1, 3), (2, 1), (2, 3)])
    def test_kurt_multidim(self, batch_channel):
        B, D = 32, 512
        x = torch.randn(*batch_channel, B, D)
        kurt = po.process.kurtosis(x, dim=(-1, -2))
        np.testing.assert_equal(kurt.shape, batch_channel)


class TestDownsampleUpsample:
    @pytest.mark.parametrize("odd", [0, 1])
    @pytest.mark.parametrize("size", [9, 10, 11, 12])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("n_scales", [1, 2, 3])
    def test_filter(self, odd, size, dtype, n_scales):
        img = torch.zeros([1, 1, 48 + odd, 49], device=DEVICE, dtype=dtype)
        img[0, 0, 24, 24] = 1
        filt = np.zeros([size, size + 1])
        filt[5, 5] = 1
        filt = scipy.ndimage.gaussian_filter(filt, sigma=1)
        filt = torch.as_tensor(filt, dtype=dtype, device=DEVICE)
        img_down = po.process.correlate_downsample(img, filt=filt)
        img_up = po.process.upsample_convolve(img_down, odd=(odd, 1), filt=filt)
        assert np.unravel_index(img_up.cpu().numpy().argmax(), img_up.shape) == (
            0,
            0,
            24,
            24,
        )

        img_down = po.process.blur_downsample(img, n_scales=n_scales)
        img_up = po.process.upsample_blur(img_down, odd=(odd, 1), n_scales=n_scales)
        assert np.unravel_index(img_up.cpu().numpy().argmax(), img_up.shape) == (
            0,
            0,
            24,
            24,
        )

    @pytest.mark.parametrize("n_scales", [0, 1, 2, 3])
    @pytest.mark.parametrize("scale_filter", [True, False])
    def test_upsample(self, einstein_img, n_scales, scale_filter):
        if n_scales == 0:
            expectation = pytest.raises(ValueError, match="n_scales must be positive")
        else:
            expectation = does_not_raise()
        with expectation:
            us_img = po.process.upsample_blur(
                einstein_img, (0, 0), n_scales, scale_filter=scale_filter
            )
            us_mn = us_img.mean()
            mn = einstein_img.mean()
            if us_img.shape[-2:] != (256 * 2**n_scales, 256 * 2**n_scales):
                raise Exception(f"upsampled shape is unexpected, {us_img.shape[-2:]}!")
            if scale_filter and not torch.isclose(us_mn, mn, atol=3e-3):
                raise Exception(
                    f"upsampled shape has unexpected mean, {us_mn} vs. {mn}!"
                )
            if not scale_filter and not torch.isclose(
                us_mn * (2**n_scales), mn, atol=1e-2
            ):
                raise Exception(
                    f"upsampled shape has unexpected mean, {us_mn} "
                    f"({us_mn * (2**n_scales)}) vs. {mn}!"
                )

    @pytest.mark.parametrize("n_scales", [0, 1, 2, 3])
    @pytest.mark.parametrize("scale_filter", [True, False])
    def test_downsample(self, einstein_img, n_scales, scale_filter):
        if n_scales == 0:
            expectation = pytest.raises(ValueError, match="n_scales must be positive")
        else:
            expectation = does_not_raise()
        with expectation:
            ds_img = po.process.blur_downsample(
                einstein_img, n_scales, scale_filter=scale_filter
            )
            ds_mn = ds_img.mean()
            mn = einstein_img.mean()
            if ds_img.shape[-2:] != (256 // 2**n_scales, 256 // 2**n_scales):
                raise Exception(
                    f"downsampled shape is unexpected, {ds_img.shape[-2:]}!"
                )
            if scale_filter and not torch.isclose(ds_mn, mn, atol=3e-3):
                raise Exception(
                    f"downsampled shape has unexpected mean, {ds_mn} vs. {mn}!"
                )
            if not scale_filter and not torch.isclose(
                ds_mn, mn * (2**n_scales), atol=1e-2
            ):
                raise Exception(
                    f"downsampled shape has unexpected mean, {ds_mn} vs. {mn} "
                    f"({mn * (2**n_scales)})!"
                )

    def test_multichannel(self):
        img = torch.randn([10, 3, 24, 25], device=DEVICE, dtype=torch.float32)
        filt = torch.randn([5, 5], device=DEVICE, dtype=torch.float32)
        img_down = po.process.correlate_downsample(img, filt=filt)
        img_up = po.process.upsample_convolve(img_down, odd=(0, 1), filt=filt)
        assert img_up.shape == img.shape

        img_down = po.process.blur_downsample(img)
        img_up = po.process.upsample_blur(img_down, odd=(0, 1))
        assert img_up.shape == img.shape


class TestValidate:
    # https://docs.pytest.org/en/4.6.x/example/parametrize.html#parametrizing-conditional-raising
    @pytest.mark.parametrize(
        "shape,expectation",
        [
            ((1, 1, 16, 16), does_not_raise()),
            ((1, 3, 16, 16), does_not_raise()),
            ((2, 1, 16, 16), does_not_raise()),
            ((2, 3, 16, 16), does_not_raise()),
            (
                (1, 1, 1, 16, 16),
                pytest.warns(
                    UserWarning, match="methods have mostly been tested on 4d"
                ),
            ),
            (
                (1, 16, 16),
                pytest.warns(
                    UserWarning, match="methods have mostly been tested on 4d"
                ),
            ),
            (
                (16, 16),
                pytest.warns(
                    UserWarning, match="methods have mostly been tested on 4d"
                ),
            ),
        ],
    )
    def test_input_shape(self, shape, expectation):
        img = torch.rand(*shape)
        with expectation:
            po.validate.validate_input(img)

    def test_input_no_batch(self):
        img = torch.rand(2, 1, 16, 16)
        with pytest.raises(ValueError, match="input_tensor batch dimension must be 1"):
            po.validate.validate_input(img, no_batch=True)

    @pytest.mark.parametrize(
        "range_case,expectation",
        [
            ("in-range", does_not_raise()),
            (
                "below",
                pytest.warns(
                    UserWarning,
                    match="input_tensor range is",
                ),
            ),
            (
                "above",
                pytest.warns(
                    UserWarning,
                    match="input_tensor range is",
                ),
            ),
        ],
    )
    def test_input_check_range(self, range_case, expectation):
        img = torch.rand(1, 1, 16, 16)
        if range_case == "below":
            img -= 1
        elif range_case == "above":
            img += 1
        with expectation:
            po.validate.validate_input(img)

    @pytest.mark.parametrize("model", ["frontend.OnOff"], indirect=True)
    def test_model_learnable(self, model):
        with pytest.raises(ValueError, match="model adds gradient to input"):
            po.validate.validate_model(model, device=DEVICE)

    def test_model_numpy_comp(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return np.fft.fft(img)

        model = TestModel()
        model.eval()
        with pytest.raises(
            ValueError, match="model does not return a torch.Tensor object"
        ):
            # don't pass device here because the model just uses numpy, which
            # only works on cpu
            po.validate.validate_model(model)

    def test_model_detach(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return img.detach()

        model = TestModel()
        model.eval()
        with pytest.raises(ValueError, match="model strips gradient from input"):
            po.validate.validate_model(model, device=DEVICE)

    def test_model_numpy_and_back(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return torch.from_numpy(np.fft.fft(img))

        model = TestModel()
        model.eval()
        with pytest.raises(
            ValueError,
            match="model tries to cast the input into something other",
        ):
            # don't pass device here because the model just uses numpy, which
            # only works on cpu
            po.validate.validate_model(model)

    def test_model_precision(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return img.to(torch.float16)

        model = TestModel()
        model.eval()
        with pytest.raises(TypeError, match="model changes precision of input"):
            po.validate.validate_model(model, device=DEVICE)

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    def test_model_device(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return img.to("cpu")

        model = TestModel()
        model.eval()
        with pytest.raises(RuntimeError, match="model changes device of input"):
            po.validate.validate_model(model, device=DEVICE)

    @pytest.mark.parametrize("model", ["ColorModel"], indirect=True)
    def test_model_image_shape(self, model):
        img_shape = (1, 3, 16, 16)
        po.validate.validate_model(model, image_shape=img_shape, device=DEVICE)

    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_validate_ctf_scales(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, img):
                return img

        model = TestModel()
        model.eval()
        with pytest.raises(AttributeError, match="model has no scales attribute"):
            po.validate.validate_coarse_to_fine(model, device=DEVICE)

    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_validate_ctf_arg(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scales = [0, 1, 2]

            def forward(self, img):
                return img

        model = TestModel()
        model.eval()
        with pytest.raises(
            TypeError,
            match="model forward method does not accept scales argument",
        ):
            po.validate.validate_coarse_to_fine(model, device=DEVICE)

    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_validate_ctf_shape(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scales = [0, 1, 2]

            def forward(self, img, scales=[]):
                return img

        model = TestModel()
        model.eval()
        with pytest.raises(
            ValueError,
            match="Output of model forward method doesn't change shape",
        ):
            po.validate.validate_coarse_to_fine(model, device=DEVICE)

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_validate_ctf_pass(self, model):
        po.validate.validate_coarse_to_fine(
            model, image_shape=(1, 1, *model.image_shape), device=DEVICE
        )

    # Metric validation tests
    def test_validate_metric_inputs(self):
        def identity_metric(x):
            return x

        with pytest.raises(TypeError, match="metric should be callable and accept two"):
            po.validate.validate_metric(identity_metric, device=DEVICE)

    def test_validate_metric_output_shape(self):
        def difference_metric(x, y):
            return x - y

        with pytest.raises(
            ValueError, match="metric should return a scalar value but output"
        ):
            po.validate.validate_metric(difference_metric, device=DEVICE)

    def test_validate_metric_identical(self):
        def mean_metric(x, y):
            return (x + y).mean()

        with pytest.raises(
            ValueError, match="metric should return <= 5e-7 on two identical"
        ):
            po.validate.validate_metric(mean_metric, device=DEVICE)

    def test_validate_metric_nonnegative(self):
        po.set_seed(0)

        def sum_metric(x, y):
            return (x - y).sum()

        with pytest.raises(
            ValueError, match="metric should always return non-negative"
        ):
            po.validate.validate_metric(sum_metric, device=DEVICE)

    @pytest.mark.parametrize("model", ["frontend.OnOff.nograd"], indirect=True)
    def test_remove_grad(self, model):
        po.validate.validate_model(model, device=DEVICE)

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Attempting to validate whether model can convert:UserWarning"
    )
    def test_convert_tensor_dict(self, model):
        po.validate.validate_convert_tensor_dict(model, (1, 1, 256, 256), device=DEVICE)

    @pytest.mark.filterwarnings(
        "ignore:Attempting to validate whether model can convert:UserWarning"
    )
    def test_convert_tensor_dict_fail(self):
        # this model fails because we intentionally rearrange the channels
        # in convert_to_tensor
        class FailureModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kernel = torch.nn.Conv2d(1, 2, (5, 5), bias=False)
                self.kernel.weight.detach_()

            def forward(self, x):
                return self.kernel(x)

            def convert_to_dict(self, rep):
                return {f"channel_{i}": rep[:, i] for i in range(2)}

            def convert_to_tensor(self, rep_dict):
                return torch.stack(
                    [rep_dict["channel_1"], rep_dict["channel_0"]], axis=1
                )

        model = FailureModel().to(DEVICE)
        msg = "On random image 0, model.convert_to_dict did not invert"
        with pytest.raises(ValueError, match=msg):
            po.validate.validate_convert_tensor_dict(model, device=DEVICE)


class TestOptim:
    @pytest.fixture()
    def test_model(self):
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kernel = torch.nn.Conv2d(1, 2, (5, 5), bias=False)
                self.kernel.weight.detach_()

            def forward(self, x):
                return self.kernel(x)

            def convert_to_dict(self, rep):
                return OrderedDict({f"channel_{i}": rep[:, i] for i in range(2)})

            def convert_to_tensor(self, rep_dict):
                return torch.stack(list(rep_dict.values()), axis=1)

        model = TestModel()
        model.to(DEVICE)
        model.eval()
        return model

    def test_penalize_range_above(self):
        img = 0.5 * torch.ones((1, 1, 4, 4))
        img[..., 0, :] = 2
        assert po.regularize.penalize_range(img).item() == 4

    def test_penalize_range_below(self):
        img = 0.5 * torch.ones((1, 1, 4, 4))
        img[..., 0, :] = -1
        assert po.regularize.penalize_range(img).item() == 4

    @pytest.mark.parametrize("n_scales", [2, 3, 4])
    @pytest.mark.parametrize("n_ori", [2, 3, 4])
    def test_ps_loss_factory(self, n_scales, n_ori, einstein_img):
        model = po.models.PortillaSimoncelli(einstein_img.shape[-2:], n_scales, n_ori)
        model.to(DEVICE)
        loss = po.loss.portilla_simoncelli_loss_factory(model, einstein_img)
        assert loss(model(einstein_img), model(torch.rand_like(einstein_img))) > 0
        assert loss(model(einstein_img), model(einstein_img)) == 0
        model = po.models.PortillaSimoncelli(einstein_img.shape[-2:], 4, 5)
        model.to(DEVICE)
        # loss only works with a specific model output shape, and that will change based
        # on the number of scales and orientations
        with pytest.raises(
            RuntimeError, match=r"The size of tensor a \([0-9]+\) must match"
        ):
            loss(model(einstein_img), model(einstein_img))

    @pytest.mark.parametrize("n_scales", [2, 3, 4])
    @pytest.mark.parametrize("n_ori", [2, 3, 4])
    @pytest.mark.parametrize("seed", range(3))
    def test_ps_loss_factory_unnorm(self, n_scales, n_ori, seed):
        # test that we can make this loss perform the same as L2-norm by setting
        # reweighting_dict
        po.set_seed(seed)
        img = torch.rand((1, 1, 256, 256), device=DEVICE)
        model = po.models.PortillaSimoncelli(img.shape[-2:], n_scales, n_ori)
        model.to(DEVICE)
        reweighting_dict = {"pixel_statistics": 1, "var_highpass_residual": 1}
        loss = po.loss.portilla_simoncelli_loss_factory(model, img, reweighting_dict)
        comp = torch.rand_like(img)
        custom_val = loss(model(img), model(comp))
        l2_val = po.loss.l2_norm(model(img), model(comp))
        assert custom_val == l2_val

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli"],
        indirect=True,
    )
    def test_ps_loss_factory_bad_dict(self, model):
        img = torch.rand((1, 1, 256, 256), device=DEVICE)
        reweighting_dict = {"pixel_statistic": 1}
        with pytest.raises(ValueError, match="reweighting_dict contains key"):
            po.loss.portilla_simoncelli_loss_factory(model, img, reweighting_dict)

    @pytest.mark.parametrize(
        "missing_key", ["pixel_statistics", "var_highpass_residual"]
    )
    def test_ps_loss_factory_missing_key(self, missing_key, einstein_img):
        class PSMissingKey(po.models.PortillaSimoncelli):
            def convert_to_tensor(self, representation_dict):
                nec_mask = self._necessary_stats_mask.clone()
                if missing_key == "pixel_statistics":
                    nec_mask -= 6
                    nec_mask = nec_mask[nec_mask >= 0]
                elif missing_key == "var_highpass_residual":
                    nec_mask = nec_mask[:-1]
                rep = einops.pack(list(representation_dict.values()), "b c *")[0]
                return rep.index_select(-1, nec_mask)

            def convert_to_dict(self, *args, **kwargs):
                rep = super().convert_to_dict(*args, **kwargs)
                rep.pop(missing_key)
                return rep

        model = PSMissingKey(einstein_img.shape[-2:])
        model.to(DEVICE)
        msg = f"{missing_key} not found in your model representation"
        with pytest.warns(UserWarning, match=msg):
            po.loss.portilla_simoncelli_loss_factory(model, einstein_img)

    @pytest.mark.parametrize("how", ["fail", "rewt_dict"])
    @pytest.mark.parametrize("rep_key", ["pixel_statistics", "var_highpass_residual"])
    def test_ps_loss_factory_weird_stats(self, rep_key, how, einstein_img):
        class PSWeirdStats(po.models.PortillaSimoncelli):
            def convert_to_dict(self, *args, **kwargs):
                rep = super().convert_to_dict(*args, **kwargs)
                if rep_key == "pixel_statistics":
                    rep["pixel_statistics"] = rep["pixel_statistics"][..., :5]
                elif rep_key == "var_highpass_residual":
                    var_high = [
                        rep["var_highpass_residual"],
                        rep["var_highpass_residual"],
                    ]
                    rep["var_highpass_residual"] = torch.cat(var_high, axis=-1)
                return rep

            def convert_to_tensor(self, representation_dict):
                nec_mask = self._necessary_stats_mask.clone()
                if rep_key == "pixel_statistics":
                    nec_mask -= 1
                    nec_mask = nec_mask[nec_mask >= 0]
                elif rep_key == "var_highpass_residual":
                    var_high = torch.as_tensor(
                        [nec_mask[-1] + 1], device=einstein_img.device
                    )
                    nec_mask = torch.cat([nec_mask, var_high], axis=-1)
                rep = einops.pack(list(representation_dict.values()), "b c *")[0]
                return rep.index_select(-1, nec_mask)

        model = PSWeirdStats(einstein_img.shape[-2:])
        model.to(DEVICE)
        if how == "fail":
            msg = f"Expected model's '{rep_key}' representation "
            with pytest.raises(ValueError, match=msg):
                po.loss.portilla_simoncelli_loss_factory(model, einstein_img)
        else:
            rep = model.convert_to_dict(model(einstein_img))
            if rep_key == "pixel_statistics":
                pixel_stats = torch.as_tensor(
                    [1, 1, 1, 1, 0],
                    dtype=einstein_img.dtype,
                    device=einstein_img.device,
                )
                pixel_stats = pixel_stats * torch.ones_like(rep["pixel_statistics"])
                reweighting_dict = {"pixel_statistics": pixel_stats}
            elif rep_key == "var_highpass_residual":
                var_high = torch.as_tensor(
                    [300, 300], dtype=einstein_img.dtype, device=einstein_img.device
                )
                var_high = var_high * torch.ones_like(rep["var_highpass_residual"])
                reweighting_dict = {"var_highpass_residual": var_high}
            po.loss.portilla_simoncelli_loss_factory(
                model, einstein_img, reweighting_dict
            )

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli"],
        indirect=True,
    )
    def test_ps_loss_factory_list(self, model, einstein_img):
        rewt = {"pixel_statistics": [10, 1, 1, 1, 0, 0]}
        loss = po.loss.portilla_simoncelli_loss_factory(model, einstein_img, rewt)
        loss(model(einstein_img), model(torch.rand_like(einstein_img)))

    @pytest.mark.parametrize("seed", range(3))
    def test_groupwise_l2_factory(self, test_model, seed):
        po.set_seed(seed)
        img = torch.rand((1, 1, 256, 256), device=DEVICE)
        comp = torch.rand_like(img)
        loss = po.loss.groupwise_relative_l2_norm_factory(test_model, img)
        norm_img = test_model(img).pow(2).sum((-2, -1), keepdim=True).sqrt()
        loss_val = loss(test_model(img), test_model(comp))
        manual_val = (test_model(img) / norm_img) - (test_model(comp) / norm_img)
        manual_val = manual_val.pow(2).sum().sqrt()
        print(manual_val - loss_val)
        torch.testing.assert_close(manual_val, loss_val)

    def test_groupwise_l2_factory_synth(self, test_model):
        img = torch.rand((1, 1, 32, 32), device=DEVICE)
        loss = po.loss.groupwise_relative_l2_norm_factory(test_model, img)
        met = po.Metamer(img, test_model, loss)
        met.synthesize(5)

    def test_groupwise_l2_factory_bad_dict(self, test_model):
        img = torch.rand((1, 1, 32, 32), device=DEVICE)
        reweighting_dict = {"channel": 1}
        with pytest.raises(ValueError, match="reweighting_dict contains key"):
            po.loss.groupwise_relative_l2_norm_factory(
                test_model, img, reweighting_dict
            )

    @pytest.mark.parametrize("val_type", ["scalar", "list", "Tensor"])
    def test_groupwise_l2_factory_rewt_dict(self, test_model, val_type):
        img = torch.rand((1, 1, 32, 32), device=DEVICE)
        if val_type == "scalar":
            rewt = {"channel_0": 1}
        elif val_type == "list":
            rewt = {"channel_0": [2] * 28}
        elif val_type == "Tensor":
            rewt = {"channel_0": torch.rand(28, 28)}
        loss = po.loss.groupwise_relative_l2_norm_factory(test_model, img, rewt)
        loss(test_model(img), test_model(torch.rand_like(img)))


class TestPolarImages:
    def test_polar_angle_clockwise(self):
        ang = po.data.polar_angle(100, direction="clockwise")
        idx = torch.argmin((ang - np.pi / 2) ** 2)
        assert torch.unravel_index(idx, (100, 100))[0] > 50, (
            "pi/2 should be in bottom half of image!"
        )
        idx = torch.argmin((ang + np.pi / 2) ** 2)
        assert torch.unravel_index(idx, (100, 100))[0] < 50, (
            "pi/2 should be in top half of image!"
        )

    def test_polar_angle_counterclockwise(self):
        ang = po.data.polar_angle(100, direction="counter-clockwise")
        idx = torch.argmin((ang - np.pi / 2) ** 2)
        assert torch.unravel_index(idx, (100, 100))[0] < 50, (
            "pi/2 should be in top half of image!"
        )
        idx = torch.argmin((ang + np.pi / 2) ** 2)
        assert torch.unravel_index(idx, (100, 100))[0] > 50, (
            "pi/2 should be in bottom half of image!"
        )

    def test_polar_angle_direction(self):
        with pytest.raises(ValueError, match="direction must be one of"):
            po.data.polar_angle(100, direction="-clockwise")


class TestEqualityChecks:
    def test_equal(self, einstein_img):
        _check_tensor_equality(einstein_img, einstein_img)

    def test_values(self, einstein_img, curie_img):
        with pytest.raises(ValueError, match="Different values"):
            _check_tensor_equality(einstein_img, curie_img)

    def test_dtype(self, einstein_img):
        with pytest.raises(ValueError, match="Different dtype"):
            _check_tensor_equality(einstein_img, einstein_img.to(torch.float64))

    def test_shape(self, einstein_img):
        with pytest.raises(ValueError, match="Different shape"):
            _check_tensor_equality(einstein_img, einstein_img[..., :64, :64])

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    def test_device(self, einstein_img):
        with pytest.raises(ValueError, match="Different device"):
            _check_tensor_equality(einstein_img.to("cuda"), einstein_img.to("cpu"))

    @pytest.mark.parametrize("position", [0, 1])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_scalar(self, position, dtype):
        x = torch.as_tensor(0.1, dtype=torch.float64, device=DEVICE)
        args = [x, x]
        args[position] = 0.1
        _check_tensor_equality(*args)

    def test_both_scalars(self):
        with pytest.raises(TypeError, match="At least one of x, y must be a Tensor"):
            _check_tensor_equality(0.1, 0.1)

    @pytest.mark.parametrize("position", [0, 1])
    def test_nonnumeric(self, position):
        x = torch.as_tensor(0.1, dtype=torch.float64, device=DEVICE)
        args = [x, x]
        args[position] = "hi"
        if position == 0:
            failed = "x"
        elif position == 1:
            failed = "y"
        match_str = rf"{failed} is not a Tensor, float, or int"
        with pytest.raises(TypeError, match=match_str):
            _check_tensor_equality(*args)


class TestPenalties:
    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    def test_Penalties_to(self):
        img = torch.randn((1, 1, 32, 32), device="cpu")
        p = po.regularize.Penalties(PenaltyModule())
        p(img)
        img = img.to("cuda")
        with pytest.raises(
            RuntimeError, match=r"Input type \(torch.cuda.FloatTensor\)"
        ):
            p(img)
        p.to("cuda")
        p(img)

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    def test_Penalties_multi_modules_to(self, penalty_module_one, penalty_module_two):
        img = torch.randn((1, 1, 32, 32), device="cpu")
        p = po.regularize.Penalties([PenaltyModule(), PenaltyModule()])
        p(img)
        img = img.to("cuda")
        with pytest.raises(
            RuntimeError, match=r"Input type \(torch.cuda.FloatTensor\)"
        ):
            p(img)
        p.to("cuda")
        p(img)

    def test_Penalties_multi_modules(
        self, penalty_module_one, penalty_module_two, einstein_img
    ):
        # check that these give different values, which means we are properly
        # tracking the two instances.
        p = po.regularize.Penalties([penalty_module_one, penalty_module_two])
        pvals = p(einstein_img)
        assert not torch.allclose(pvals.diff(), torch.as_tensor([0.0], device=DEVICE))

    def test_Penalties_one_value_list(self, einstein_img):
        p_list = po.regularize.Penalties([po.regularize.penalize_range])
        p = po.regularize.Penalties(po.regularize.penalize_range)
        torch.testing.assert_close(p_list(einstein_img), p(einstein_img))
        assert p.names == p_list.names
        assert p.penalty_functions == p_list.penalty_functions

    def test_Penalties_init_names_errors(self):
        with pytest.raises(ValueError, match="penalty_functions and names must have"):
            po.regularize.Penalties(po.regularize.penalize_range, ["hi", "there"])
        with pytest.raises(ValueError, match="penalty_functions and names must have"):
            po.regularize.Penalties(
                [po.regularize.penalize_range, po.regularize.penalize_range], ["hi"]
            )

    def test_Penalties_init_names(self):
        p = po.regularize.Penalties(po.regularize.penalize_range)
        expected_str = "penalize_range"
        assert re.match(expected_str, repr(p))
        p = po.regularize.Penalties(po.regularize.penalize_range, ["hi"])
        expected_str = "hi"
        assert re.match(expected_str, repr(p))
        p = po.regularize.Penalties([po.regularize.penalize_range], ["hi"])
        assert re.match(expected_str, repr(p))
        p = po.regularize.Penalties(
            [po.regularize.penalize_range, po.regularize.penalize_range],
            ["hi", "there"],
        )
        expected_str = r"\[\n  0: hi,\n  1: there,\n\]"
        assert re.match(expected_str, repr(p))
        p = po.regularize.Penalties(
            [po.regularize.penalize_range, po.regularize.penalize_range], ["hi", None]
        )
        expected_str = r"\[\n  0: hi,\n  1: penalize_range,\n\]"
        assert re.match(expected_str, repr(p))

    def test_Penalties_validate_wrong_shape(self, penalty_module_wrong_shape):
        # can't catch this at init, but validate will
        p = po.regularize.Penalties(penalty_module_wrong_shape)
        match_str = "Each penalty_function must return a single scalar"
        with pytest.raises(ValueError, match=match_str):
            po.validate.validate_penalty(p, device=DEVICE)

    def test_Penalties_wrong_shape_multi_modules(
        self, penalty_module_wrong_shape, penalty_module_one, einstein_img
    ):
        # can't catch this at init, but can at forward
        p = po.regularize.Penalties([penalty_module_one, penalty_module_wrong_shape])
        match_str = "Each component of Penalties must return a scalar"
        with pytest.raises(ValueError, match=match_str):
            p(einstein_img)

    def test_validate_wrong_shape_multi_modules(
        self,
        penalty_module_wrong_shape,
        penalty_module_one,
    ):
        match_str = "Each penalty_function must return a single scalar"
        with pytest.raises(ValueError, match=match_str):
            po.validate.validate_penalty(
                [penalty_module_one, penalty_module_wrong_shape], device=DEVICE
            )

    def test_validate_wrong_shape_multi_modules_same(
        self,
        penalty_module_wrong_shape,
    ):
        # if we have multiple penalty functions that all return >1 value, but
        # it's the same shape, only validate can catch it, not Penalties
        match_str = "Each penalty_function must return a single scalar"
        with pytest.raises(ValueError, match=match_str):
            po.validate.validate_penalty(
                [penalty_module_wrong_shape, penalty_module_wrong_shape], device=DEVICE
            )

    @pytest.mark.parametrize("input_type", ["funcs", "modules"])
    @pytest.mark.parametrize(
        "penalty_lambda", [[0.1, 0.2], torch.as_tensor([0.1, 0.2])]
    )
    def test_validate_multi_lambda_one_function(
        self, penalty_module_one, input_type, penalty_lambda
    ):
        def test_func(x):
            return x.mean()

        if input_type == "funcs":
            p1 = test_func
        elif input_type == "modules":
            p1 = penalty_module_one
        match_str = "Got 1 penalty_function and 2 penalty_lambdas"
        with pytest.raises(ValueError, match=match_str):
            po.validate.validate_penalty(
                p1, device=DEVICE, penalty_lambda=penalty_lambda
            )

    @pytest.mark.parametrize("input_type", ["funcs", "modules", "mixed"])
    @pytest.mark.parametrize(
        "penalty_lambda", [[0.1, 0.2], torch.as_tensor([0.1, 0.2])]
    )
    def test_validate_multi_lambda_multi_functions(
        self, penalty_module_one, penalty_module_two, input_type, penalty_lambda
    ):
        def test_func(x):
            return x.mean()

        if input_type == "funcs":
            p1 = test_func
            p2 = test_func
        elif input_type == "modules":
            p1 = penalty_module_one
            p2 = penalty_module_two
        elif input_type == "mixed":
            p1 = test_func
            p2 = penalty_module_two
        po.validate.validate_penalty(
            [p1, p2], device=DEVICE, penalty_lambda=penalty_lambda
        )

    @pytest.mark.parametrize("input_type", ["funcs", "modules", "mixed"])
    @pytest.mark.parametrize(
        "penalty_lambda", [[0.1, 0.2, 0.3], torch.as_tensor([0.1, 0.2, 0.3])]
    )
    def test_validate_multi_lambda_multi_functions_fail(
        self, penalty_module_one, penalty_module_two, input_type, penalty_lambda
    ):
        def test_func(x):
            return x.mean()

        if input_type == "funcs":
            p1 = test_func
            p2 = test_func
        elif input_type == "modules":
            p1 = penalty_module_one
            p2 = penalty_module_two
        elif input_type == "mixed":
            p1 = test_func
            p2 = penalty_module_two
        match_str = "Must have either one penalty_lambda per function or one lambda"
        with pytest.raises(ValueError, match=match_str):
            po.validate.validate_penalty(
                [p1, p2], device=DEVICE, penalty_lambda=penalty_lambda
            )

    @pytest.mark.parametrize("input_type", ["funcs", "modules", "mixed"])
    @pytest.mark.parametrize("penalty_lambda", [None, 0.1, torch.as_tensor(0.1)])
    def test_validate_one_lambda_multi_functions(
        self, penalty_module_one, penalty_module_two, input_type, penalty_lambda
    ):
        def test_func(x):
            return x.mean()

        if input_type == "funcs":
            p1 = test_func
            p2 = test_func
        elif input_type == "modules":
            p1 = penalty_module_one
            p2 = penalty_module_two
        elif input_type == "mixed":
            p1 = test_func
            p2 = penalty_module_two
        po.validate.validate_penalty(
            [p1, p2], device=DEVICE, penalty_lambda=penalty_lambda
        )

    def test_validate_inputs(self):
        def bad_penalty(x, y):
            return (x - y).abs().sum()

        with pytest.raises(
            TypeError,
            match="penalty_function should be callable and accept a tensor as input",
        ):
            po.validate.validate_penalty(bad_penalty, device=DEVICE)

    def test_validate_output_shape(self):
        def nonscalar_penalty(x):
            return x

        with pytest.raises(
            ValueError, match="Each penalty_function must return a single scalar"
        ):
            po.validate.validate_penalty(nonscalar_penalty, device=DEVICE)

    def test_validate_learnable(self):
        class LearnablePenalty(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(1, device=DEVICE))

            def forward(self, x):
                return (x * self.scale).sum()

        penalty = LearnablePenalty().eval()
        with pytest.raises(
            ValueError,
            match="penalty_function adds gradient to input",
        ):
            po.validate.validate_penalty(penalty, device=DEVICE)

    def test_validate_detach(self):
        def detach_penalty(x):
            return x.detach().sum()

        with pytest.raises(
            ValueError, match="penalty_function strips gradient from input"
        ):
            po.validate.validate_penalty(detach_penalty, device=DEVICE)

    def test_validate_complex_output(self):
        def complex_penalty(x):
            x_sum = x.sum()
            return x_sum + 1j * x_sum

        with pytest.raises(
            TypeError,
            match="penalty_function must return a float output",
        ):
            po.validate.validate_penalty(complex_penalty, device=DEVICE)

    def test_validate_precision(self):
        def dtype_penalty(x):
            return x.to(torch.float64).sum()

        with pytest.raises(
            TypeError,
            match="penalty_function should not change precision",
        ):
            po.validate.validate_penalty(dtype_penalty, device=DEVICE)

    def test_validate_non_tensor(self):
        def numpy_penalty(x):
            return x.detach().cpu().numpy().sum()

        with pytest.raises(
            ValueError,
            match="penalty_function does not return a torch.Tensor object",
        ):
            po.validate.validate_penalty(numpy_penalty, device=DEVICE)

    def test_validate_return_none(self):
        # this can happen if someone forgets to include a return statement
        def none_penalty(x):
            return None

        with pytest.raises(
            ValueError,
            match="penalty_function does not return a torch.Tensor object",
        ):
            po.validate.validate_penalty(none_penalty, device=DEVICE)
