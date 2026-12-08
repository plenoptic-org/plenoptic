"""
Functions to validate synthesis inputs.

These are intended to be useful both for developers and users: users can use them to
ensure their models / images will work with our methods, and developers should use them
to ensure a standard interface to the synthesis objects.
"""

import itertools
import warnings
from collections.abc import Callable

import torch
from torch import Tensor

from .loss import set_seed
from .regularize import Penalties, PenaltyType

__all__ = [
    "validate_input",
    "validate_model",
    "validate_coarse_to_fine",
    "validate_metric",
    "validate_convert_tensor_dict",
    "validate_penalty",
]


def __dir__() -> list[str]:
    return __all__


def validate_input(
    input_tensor: Tensor,
    no_batch: bool = False,
):
    """
    Determine whether ``input_tensor`` can be used for synthesis.

    In particular, this function:

    - Checks if input_tensor has a float or complex dtype (``TypeError``).

    - If ``no_batch`` is ``True``, check whether ``input_tensor.shape[0] == 1`` or
      ``input_tensor.ndimension()==1`` (``ValueError``).

    Additionally, if input_tensor is not 4d, or of it is outside the range
    `(0, 1)`, raises a ``UserWarning``.

    Parameters
    ----------
    input_tensor
        The tensor to validate.
    no_batch
        If ``True``, raise a ValueError if the batch dimension of ``input_tensor``
        is greater than 1.

    Raises
    ------
    ValueError
        If ``no_batch`` is ``True`` and the batch dimension of ``input_tensor``
        is greater than 1.
    TypeError
        If ``input_tensor`` does not have a float or complex dtype.

    Warns
    -----
    UserWarning
        If ``input_tensor`` is not 4d
    UserWarning
        If ``input_tensor`` has values outside (0, 1).

    Examples
    --------
    Check that our built-in images work:

    >>> import plenoptic as po
    >>> po.validate.validate_input(po.data.einstein())

    Intentionally fail:

    >>> import plenoptic as po
    >>> img = torch.randint(low=0, high=255, size=(1, 1, 32, 32))
    >>> po.validate.validate_input(img)
    Traceback (most recent call last):
    TypeError: Only float or complex dtypes are allowed ...
    """
    # validate dtype
    if input_tensor.dtype not in [
        torch.float16,
        torch.complex32,
        torch.float32,
        torch.complex64,
        torch.float64,
        torch.complex128,
    ]:
        raise TypeError(
            "Only float or complex dtypes are"
            + f" allowed but got type {input_tensor.dtype}"
        )
    if input_tensor.ndimension() != 4:
        warnings.warn(
            "plenoptic's methods have mostly been tested on 4d inputs with shape "
            "torch.Size([n_batch, n_channels, im_height, im_width]). They should "
            "theoretically work with different dimensionality; if you have any "
            "problems, please open an issue at https://github.com/plenoptic-org/"
            "plenoptic/issues/new?template=bug_report.md"
        )
    # if input is 1d, then it satisfies no_batch
    if no_batch and input_tensor.ndimension() > 1 and input_tensor.shape[0] != 1:
        # numpy raises ValueError when operands cannot be broadcast together,
        # so it seems reasonable here
        raise ValueError("input_tensor batch dimension must be 1.")
    standard_range = (0.0, 1.0)
    if input_tensor.min() < standard_range[0] or input_tensor.max() > standard_range[1]:
        input_range = (input_tensor.min().item(), input_tensor.max().item())
        warnings.warn(
            f"input_tensor range is {input_range}; plenoptic's methods have "
            f"largely been tested with the range [0, 1]. Synthesis should still work, "
            "but if you have any problems, please open an issue."
        )


def validate_model(
    model: torch.nn.Module,
    image_shape: tuple[int, int, int, int] | None = None,
    image_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
):
    """
    Determine whether model can be used for synthesis.

    In particular, this function checks the following (with their associated
    errors raised):

    - If ``model`` adds a gradient to an input tensor, which implies that some
      of it is learnable (``ValueError``).

    - If ``model`` returns a tensor when given a tensor, failure implies that
      not all computations are done using torch (``ValueError``).

    - If ``model`` strips gradient from an input with gradient attached
      (``ValueError``).

    - If ``model`` casts an input tensor to something else and returns it to a
      tensor before returning it (``ValueError``).

    - If ``model`` changes the precision of the input tensor (``TypeError``).

    - If ``model`` changes the device of the input (``RuntimeError``).

    Finally, we raise a ``UserWarning``:

    - If ``model`` is in training mode. Note that this is different from having
      learnable parameters, see `pytorch docs
      <https://pytorch.org/docs/stable/notes/autograd.html#locally-disable-grad-doc>`_.

    Parameters
    ----------
    model
        The model to validate.
    image_shape
        Some models (e.g., the steerable pyramid) can only accept inputs of a
        certain shape. If that's the case for ``model``, use this to
        specify the expected shape. If ``None``, we use an image of shape
        ``(1,1,16,16)``.
    image_dtype
        What dtype to validate against.
    device
        What device to place test image on.

    Raises
    ------
    ValueError
        If ``model`` fails one of the checks listed above.
    TypeError
        If ``model`` changes the precision of the input tensor.
    RuntimeError
        If ``model`` changes the device of the input tensor.

    Warns
    -----
    UserWarning
       If ``model`` is in training mode.

    See Also
    --------
    :func:`~plenoptic.remove_grad`
        Helper function for detaching all parameters (in place).

    Examples
    --------
    Check that one of our built-in models work:

    >>> import plenoptic as po
    >>> model = po.models.PortillaSimoncelli((256, 256))
    >>> po.validate.validate_model(model, image_shape=(1, 1, 256, 256))

    Intentionally fail:

    >>> import plenoptic as po
    >>> import torch
    >>> class FailureModel(torch.nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...
    ...     def forward(self, x):
    ...         x = x.detach().numpy()
    ...         return torch.as_tensor(x)
    >>> po.validate.validate_model(FailureModel())
    Traceback (most recent call last):
    ValueError: model strips gradient from input, ...
    """
    if image_shape is None:
        image_shape = (1, 1, 16, 16)
    test_img = torch.rand(
        image_shape, dtype=image_dtype, requires_grad=False, device=device
    )
    try:
        if model(test_img).requires_grad:
            raise ValueError(
                "model adds gradient to input, at least one of its parameters"
                " is learnable. Try calling plenoptic.remove_grad()"
                " on it."
            )
    # in particular, numpy arrays lack requires_grad attribute
    except AttributeError:
        raise ValueError(
            "model does not return a torch.Tensor object -- are you sure all"
            " computations are performed using torch?"
        )
    test_img.requires_grad_()
    try:
        if not model(test_img).requires_grad:
            raise ValueError(
                "model strips gradient from input, do you detach it somewhere?"
            )
    # this gets raised if something tries to cast a tensor with requires_grad
    # to an array, which can happen explicitly or if they try to use a numpy /
    # scipy / etc function. This gets reached (rather than the first
    # AttributeError) if they cast it to an array in the middle of forward()
    # and then try to cast it back to a tensor
    except RuntimeError:
        raise ValueError(
            "model tries to cast the input into something other than"
            " torch.Tensor object -- are you sure all computations are"
            " performed using torch?"
        )
    if image_dtype in [torch.float16, torch.complex32]:
        allowed_dtypes = [torch.float16, torch.complex32]
    elif image_dtype in [torch.float32, torch.complex64]:
        allowed_dtypes = [torch.float32, torch.complex64]
    elif image_dtype in [torch.float64, torch.complex128]:
        allowed_dtypes = [torch.float64, torch.complex128]
    else:
        raise TypeError(
            f"Only float or complex dtypes are allowed but got type {image_dtype}"
        )
    if model(test_img).dtype not in allowed_dtypes:
        raise TypeError("model changes precision of input, don't do that!")
    if model(test_img).device != test_img.device:
        # pytorch device errors are RuntimeErrors
        raise RuntimeError("model changes device of input, don't do that!")
    if hasattr(model, "training") and model.training:
        warnings.warn(
            "model is in training mode, you probably want to call eval()"
            " to switch to evaluation mode"
        )


def validate_coarse_to_fine(
    model: torch.nn.Module,
    image_shape: tuple[int, int, int, int] | None = None,
    device: str | torch.device = "cpu",
):
    """
    Determine whether a model can be used for coarse-to-fine synthesis.

    In particular, this function checks the following (with associated errors):

    - Whether ``model`` has a ``scales`` attribute (``AttributeError``).

    - Whether ``model.forward`` accepts a ``scales`` keyword argument (``TypeError``).

    - Whether the output of ``model.forward`` changes shape when the ``scales``
      keyword argument is set (``ValueError``).

    Parameters
    ----------
    model
        The model to validate.
    image_shape
        Some models (e.g., the steerable pyramid) can only accept inputs of a
        certain shape. If that's the case for ``model``, use this to
        specify the expected shape. If ``None``, we use an image of shape
        ``(1,1,16,16)``.
    device
        Which device to place the test image on.

    Raises
    ------
    AttributeError
        If ``model`` does not have a ``scales`` attribute.
    TypeError
        If ``model.forward`` does not accept a ``scales`` keyword argument.
    ValueError
        If ``model.forward`` output does not change shape when ``scales`` keyword
        argument is set.

    Examples
    --------
    Check that one of our built-in models work:

    >>> import plenoptic as po
    >>> model = po.models.PortillaSimoncelli((256, 256))
    >>> po.validate.validate_coarse_to_fine(model, image_shape=(1, 1, 256, 256))

    Intentionally fail:

    >>> import plenoptic as po
    >>> import torch
    >>> # this fails because it's missing the scales attribute
    >>> class FailureModel(torch.nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.model = po.models.PortillaSimoncelli((256, 256))
    ...
    ...     def forward(self, x):
    ...         return self.model(x)
    >>> shape = (1, 1, 256, 256)
    >>> model = FailureModel()
    >>> po.validate.validate_coarse_to_fine(model, shape)
    Traceback (most recent call last):
    AttributeError: model has no scales attribute ...
    """
    warnings.warn(
        "Validating whether model can work with coarse-to-fine synthesis --"
        " this can take a while!"
    )
    msg = "and therefore we cannot do coarse-to-fine synthesis"
    if not hasattr(model, "scales"):
        raise AttributeError(f"model has no scales attribute {msg}")
    if image_shape is None:
        image_shape = (1, 1, 16, 16)
    test_img = torch.rand(image_shape, device=device)
    model_output_shape = model(test_img).shape
    for len_val in range(1, len(model.scales)):
        for sc in itertools.combinations(model.scales, len_val):
            try:
                if model_output_shape == model(test_img, scales=sc).shape:
                    raise ValueError(
                        "Output of model forward method doesn't change"
                        f" shape when scales keyword arg is set to {sc} {msg}"
                    )
            except TypeError:
                raise TypeError(
                    f"model forward method does not accept scales argument {sc} {msg}"
                )


def validate_metric(
    metric: torch.nn.Module | Callable[[Tensor, Tensor], Tensor],
    image_shape: tuple[int, int, int, int] | None = None,
    image_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
):
    """
    Determine whether a metric can be used for MADCompetition synthesis.

    In particular, this functions checks the following (with associated
    exceptions):

    - Whether ``metric`` is callable and accepts two tensors of shape ``image_shape`` as
      input (``TypeError``).

    - Whether ``metric`` returns a scalar when called with two tensors of shape
      ``image_shape`` as input (``ValueError``).

    - Whether ``metric`` returns a value less than 5e-7 when with two identical tensors
      of shape ``image_shape`` as input (``ValueError``). (This threshold was chosen
      because 1-SSIM of two identical images is 5e-8 on GPU).

    Parameters
    ----------
    metric
        The metric to validate.
    image_shape
        Some models (e.g., the steerable pyramid) can only accept inputs of a
        certain shape. If that's the case for ``model``, use this to
        specify the expected shape. If ``None``, we use an image of shape
        ``(1,1,16,16)``.
    image_dtype
        What dtype to validate against.
    device
        What device to place the test images on.

    Raises
    ------
    TypeError
        If ``metric`` cannot be called with two tensors of specified shape.
    ValueError
        If ``metric`` does not return a scalar or doesn't return a value less than
        5e-7 when given two identical tensors.

    Examples
    --------
    Check that 1-SSIM works:

    >>> import plenoptic as po
    >>> po.validate.validate_metric(lambda x, y: 1 - po.metric.ssim(x, y))

    Check that SSIM doesn't work (because SSIM=0 means that images are *different*,
    whereas we need metric=0 to mean *identical*):

    >>> import plenoptic as po
    >>> po.validate.validate_metric(po.metric.ssim)
    Traceback (most recent call last):
    ValueError: metric should return ...
    """
    if image_shape is None:
        image_shape = (1, 1, 16, 16)
    test_img = torch.rand(image_shape, dtype=image_dtype, device=device)
    try:
        same_val = metric(test_img, test_img).item()
    except TypeError:
        raise TypeError("metric should be callable and accept two tensors as input")
    # as of torch 2.0.0, this is a RuntimeError (a Tensor with X elements
    # cannot be converted to Scalar); previously it was a ValueError (only one
    # element tensors can be converted to Python scalars)
    except (ValueError, RuntimeError):
        raise ValueError(
            "metric should return a scalar value but"
            + f" output had shape {metric(test_img, test_img).shape}"
        )
    # on gpu, 1-SSIM of two identical images is 5e-8, so we use a threshold
    # of 5e-7 to check for zero
    if same_val > 5e-7:
        raise ValueError(
            "metric should return <= 5e-7 on"
            + f" two identical images but got {same_val}"
        )
    # this is hard to test
    for i in range(20):
        second_test_img = torch.rand_like(test_img)
        if metric(test_img, second_test_img).item() < 0:
            raise ValueError("metric should always return non-negative numbers!")


def validate_penalty(
    penalty_function: PenaltyType | list[PenaltyType] | Penalties,
    penalty_lambda: None | Tensor = None,
    image_shape: tuple[int, int, int, int] | None = None,
    image_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
):
    """
    Determine whether ``penalty_function`` can be used for regularization in synthesis.

    In particular, this function checks the following (with their associated
    errors raised):

    - Whether ``penalty_function`` is callable and accepts a single tensor
      of shape ``image_shape`` as input (``TypeError``).

    - Whether ``penalty_function`` returns a scalar when called with a tensor
      of shape ``image_shape`` as input (``ValueError``). If ``penalty_function``
      is a list or of type ``Penalties``, should return a scalar per function, i.e.,
      ``output.numel() == len(penalty_function)``.

    - If ``penalty_function`` adds a gradient to an input tensor, which implies
      that learnable parameters are being used (``ValueError``).

    - If ``penalty_function`` returns a tensor when given a tensor, failure
      implies that not all computations are done using torch (``ValueError``).

    - If ``penalty_function`` strips gradient from an input with gradient attached
      (``ValueError``).

    - If ``penalty_function`` casts an input tensor to something else and returns
      it to a tensor before returning it (``ValueError``).

    - If ``penalty_function`` changes the precision of the input tensor (``TypeError``)

    - If ``penalty_function`` returns a complex output (``TypeError``).

    - If ``penalty_function`` changes the device of the input (``RuntimeError``).

    Parameters
    ----------
    penalty_function
        The penalty function to validate.
    penalty_lambda
        Lambda that will be used with this penalty function. If ``None``, we use
        a single scalar.
    image_shape
        Some models (e.g., the steerable pyramid) can only accept inputs of a
        certain shape. If that's the case for ``model``, use this to
        specify the expected shape. If ``None``, we use an image of shape
        ``(1,1,16,16)``.
    image_dtype
        What dtype to validate against.
    device
        What device to place test image on.

    Raises
    ------
    ValueError
        If ``penalty_function`` fails one of the checks listed above.
    TypeError
        If ``penalty_function`` changes the precision of the input tensor.
    TypeError
        If ``penalty_function`` returns a complex tensor.
    RuntimeError
        If ``penalty_function`` changes the device of the input tensor.

    Examples
    --------
    Check that one of our built-in penalty functions work:

    >>> import plenoptic as po
    >>> penalty_fun = po.regularize.penalize_range
    >>> po.validate.validate_penalty(penalty_fun)

    Intentionally fail:

    >>> import plenoptic as po
    >>> import torch
    >>> def failure_penalty_dtype(img):
    ...     wrong_dtype = torch.mean(img)
    ...     return wrong_dtype.to(dtype=torch.float64)
    >>> po.validate.validate_penalty(failure_penalty_dtype)
    Traceback (most recent call last):
    TypeError: penalty_function should not change precision...
    """
    if image_shape is None:
        image_shape = (1, 1, 16, 16)
    if penalty_lambda is None:
        penalty_lambda = torch.as_tensor(1)
    else:
        penalty_lambda = torch.as_tensor(penalty_lambda)
    penalty_lambda = penalty_lambda.to(device)
    # avoiding calling torch.rand, because that offsets the seed, breaking
    # reproducibility
    test_img = torch.ones(
        image_shape, dtype=image_dtype, requires_grad=False, device=device
    )
    # give it some variation in values
    test_img[..., ::2] = 0
    if not isinstance(penalty_function, Penalties):
        penalty_function = Penalties(penalty_function)
    try:
        penalty = penalty_function(test_img)
    except TypeError as e:
        if "Each component of Penalties must return a Tensor" in e.args[0]:
            raise ValueError(
                "penalty_function does not return a torch.Tensor object -- are you sure"
                " all computations are performed using torch?"
            )
        else:
            raise TypeError(
                "penalty_function should be callable and accept a tensor as input"
            )
    except ValueError:
        raise ValueError("Each penalty_function must return a single scalar value!")
    if penalty.requires_grad:
        raise ValueError(
            "penalty_function adds gradient to input, it is using learnable"
            " parameters. This might happen if a Module is used inside"
            " penalty_function. Try calling plenoptic.remove_grad()"
            " on it."
        )
    if penalty.numel() != len(penalty_function):
        raise ValueError(
            "Each penalty_function must return a single scalar value but"
            f" output had {penalty.numel()} elements and consists of "
            f"{len(penalty_function)=} functions!"
        )
    if penalty.numel() == 1 and penalty_lambda.numel() > 1:
        raise ValueError(
            f"Got 1 penalty_function and {penalty_lambda.numel()} "
            "penalty_lambdas! Must have either one lambda per function or "
            "one lambda (for all functions)."
        )
    try:
        penalty_lambda * penalty
    except RuntimeError:
        raise ValueError(
            "Must have either one penalty_lambda per function or one "
            f"lambda (for all functions), but got {len(penalty_function)} "
            f"functions and {penalty_lambda.numel()} lambdas!"
        )
    test_img.requires_grad_()
    try:
        if not penalty_function(test_img).requires_grad:
            raise ValueError(
                "penalty_function strips gradient from input, do you detach"
                " it somewhere?"
            )
    # this gets raised if something tries to cast a tensor with requires_grad
    # to an array, which can happen explicitly or if they try to use a numpy /
    # scipy / etc function. This gets reached (rather than the first
    # AttributeError) if they cast it to an array in the middle of forward()
    # and then try to cast it back to a tensor
    except RuntimeError:
        raise ValueError(
            "penalty_function tries to cast the input into something other than"
            " torch.Tensor object -- are you sure all computations are"
            " performed using torch?"
        )
    if image_dtype in [torch.float16, torch.complex32]:
        allowed_dtypes = torch.float16
    elif image_dtype in [torch.float32, torch.complex64]:
        allowed_dtypes = torch.float32
    elif image_dtype in [torch.float64, torch.complex128]:
        allowed_dtypes = torch.float64
    else:
        raise TypeError(
            f"Only float or complex dtypes are allowed for the input, but got"
            f" type {image_dtype}"
        )
    output = penalty_function(test_img)
    output_dtype = output.dtype
    if not torch.is_floating_point(output):
        raise TypeError(
            f"penalty_function must return a float output, but got type {output_dtype}"
        )
    if output_dtype != allowed_dtypes:
        raise TypeError(
            "penalty_function should not change precision of the input, but got type"
            f", {output_dtype} instead of {allowed_dtypes}"
        )
    if output.device != test_img.device:
        # pytorch device errors are RuntimeErrors
        raise RuntimeError("penalty_function changes device of input, don't do that!")


def remove_grad(model: torch.nn.Module):
    """
    Detach all parameters and buffers of model (in place).

    Because models in plenoptic are fixed (i.e., we don't change their parameters),
    we want to remove the gradients from their parameters to avoid unnecessary
    computation.

    Parameters
    ----------
    model
        Torch Module with learnable parameters.

    Examples
    --------
    >>> import plenoptic as po
    >>> model = po.models.OnOff(31, pretrained=True, cache_filt=True).eval()
    >>> po.validate.validate_model(model)
    Traceback (most recent call last):
    ValueError: model adds gradient to input, ...
    >>> po.remove_grad(model)
    >>> po.validate.validate_model(model)
    """
    for p in model.parameters():
        if p.requires_grad:
            p.detach_()
    for p in model.buffers():
        if p.requires_grad:
            p.detach_()


def validate_convert_tensor_dict(
    model: torch.nn.Module,
    image_shape: tuple[int, int, int, int] | None = None,
    device: str | torch.device = "cpu",
    n_checks: int = 100,
):
    """
    Determine if a model can properly convert between tensor and dict representations.

    In general, when converting between these two representations, one should use
    :class:`~collections.OrderedDict` instead of a regular dictionary. If, for some
    reason, you don't want to do that, this function will attempt to check that
    ``model.convert_to_tensor`` and ``model.convert_to_dict`` invert each other, running
    the comparison on ``n_checks`` independent random images.

    WARNING: This is a heuristic and cannot guarantee that the order never changes.

    Parameters
    ----------
    model
        The model to validate.
    image_shape
        Some models (e.g., the steerable pyramid) can only accept inputs of a
        certain shape. If that's the case for ``model``, use this to
        specify the expected shape. If ``None``, we use an image of shape
        ``(1,1,16,16)``.
    device
        Which device to place the test image on.
    n_checks
        How many independent random images to run the check on.

    Raises
    ------
    ValueError
        If any of the checks fail.

    Examples
    --------
    Check that one of our built-in models work:

    >>> import plenoptic as po
    >>> model = po.models.PortillaSimoncelli((256, 256))
    >>> po.validate.validate_convert_tensor_dict(model, image_shape=(1, 1, 256, 256))

    Intentionally fail:

    >>> import plenoptic as po
    >>> import torch
    >>> # this model fails because we intentionally rearrange the channels
    >>> # in convert_to_tensor
    >>> class FailureModel(torch.nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.kernel = torch.nn.Conv2d(1, 2, (5, 5), bias=False)
    ...         self.kernel.weight.detach_()
    ...
    ...     def forward(self, x):
    ...         return self.kernel(x)
    ...
    ...     def convert_to_dict(self, rep):
    ...         return {f"channel_{i}": rep[:, i] for i in range(2)}
    ...
    ...     def convert_to_tensor(self, rep_dict):
    ...         return torch.stack(
    ...             [rep_dict["channel_1"], rep_dict["channel_0"]], axis=1
    ...         )
    >>> shape = (1, 1, 256, 256)
    >>> model = FailureModel()
    >>> po.validate.validate_convert_tensor_dict(model)
    Traceback (most recent call last):
    ValueError: On random image 0, model.convert_to_dict did not invert...
    """
    warnings.warn(
        "Attempting to validate whether model can convert between tensor and dictionary"
        " representations -- this can take a while!"
    )
    if image_shape is None:
        image_shape = (1, 1, 16, 16)
    for i in range(n_checks):
        set_seed(i)
        img = torch.rand(image_shape, device=device)
        rep = model(img)
        check_rep = model.convert_to_tensor(model.convert_to_dict(rep))
        if not torch.equal(rep, check_rep):
            raise ValueError(
                f"On random image {i}, model.convert_to_dict did not invert"
                " model.convert_to_tensor"
            )
