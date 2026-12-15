"""Every one of these functions is supposed to fail the mpl sphinxext linter.

That test is only part of the github workflows, this file should not be used by
pytest. The accompanying mpl_linter_failure_output.txt shows the
expected output.
"""


def wrong_indent1(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

    >>> test = "hi"
    """
    return x


def wrong_indent2(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

       >>> test = "hi"
    """
    return x


def wrong_indent3(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

        >>> test = "hi"
    """
    return x


def wrong_indent_context1(x):
    """
    Examples
    --------
    .. plot::
    :context: reset

      >>> test = "hi"
    """
    return x


def wrong_indent_context2(x):
    """
    Examples
    --------
    .. plot::
       :context: reset

      >>> test = "hi"
    """
    return x


def missing_context(x):
    """
    Examples
    --------
    .. plot::

      >>> test = "hi"
    """
    return x


def wrong_context1(x):
    """
    Examples
    --------
    .. plot::
      :context: close-figs

      >>> test = "hi"
    """
    return x


def wrong_context2(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> test = "hi"

    .. plot::
      :context: reset

      >>> test = "hi"
    """
    return x


def wrong_plot1(x):
    """
    Examples
    --------
    . plot::
      :context: reset

      >>> test = "hi"
    """
    return x


def wrong_plot2(x):
    """
    Examples
    --------
    .. plot:
      :context: reset

      >>> test = "hi"
    """
    return x


def wrong_plot3(x):
    """
    Examples
    --------
    ..plot::
      :context: reset

      >>> test = "hi"
    """
    return x


def missing_newline1(x):
    """
    Examples
    --------
    .. plot::
      :context: reset
      >>> test = "hi"
    """
    return x


def missing_newline2(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> test = "hi"
    Text right here
    """
    return x


def video_wrong_extension(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> ani.save("test.mp4")
    """
    return x


def video_no_directive(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> ani.save("test.gif")
    """
    return x


def video_directive_wrong_name(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> ani.save("test.gif")

    .. image:: test2.gif
    """
    return x


def video_directive_wrong_indent(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> ani.save("test.gif")

      .. image:: test2.gif
    """
    return x


def video_directive_no_newline(x):
    """
    Examples
    --------
    .. plot::
      :context: reset

      >>> ani.save("test.gif")
    .. image:: test2.gif
    """
    return x
