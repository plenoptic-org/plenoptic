.. _optimization-api:

Optimization
------------

.. rubric:: Loss functions
   :heading-level: 3

The following functions can be used as the ``loss_function`` argument for :class:`~plenoptic.Metamer` and :class:`~plenoptic.MetamerCTF`.

.. currentmodule:: plenoptic.loss
.. autosummary::
   :signatures: none
   :toctree: generated

   ~mse
   ~l2_norm
   ~relative_sse

.. rubric:: Loss function factories
   :heading-level: 3

The following functions return a function that can be used as a ``loss_function``, as above.

.. autosummary::
   :signatures: none
   :toctree: generated

   ~portilla_simoncelli_loss_factory
   ~groupwise_relative_l2_norm_factory

.. rubric:: Penalty functions
   :heading-level: 3

The following functions operate as penalties.

.. currentmodule:: plenoptic.regularize
.. autosummary::
   :signatures: none
   :toctree: generated

   ~penalize_range

The :class:`~plenoptic.regularize.Penalties` class is used by our synthesis objects to wrap penalty functions, allowing us to easily apply an arbitrary number of penalty functions. Using the object directly allows users to set custom names for each penalty function, which will be used by :func:`~plenoptic.plot.synthesis_loss` and related functions.

.. autosummary::
   :signatures: none
   :toctree: generated
   :template: torch_module.rst.jinja

   ~Penalties
