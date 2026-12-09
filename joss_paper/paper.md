---
title: 'Plenoptic: a python library for model-based synthesis of perceptual stimuli'
tags:
  - Python
  - PyTorch
  - neural networks
  - computational neuroscience
  - image synthesis
authors:
  - name: William F. Broderick
    orcid: 0000-0002-8999-9003
    affiliation: 1
    corresponding: true
  - name: Edoardo Balzani
    orcid: 0000-0002-3702-5856
    affiliation: 1
  - name: Kathryn Bonnen
    equal-contrib: true
    orcid: 0000-0002-9210-8275
    affiliation: 2
  - name: Hanna Dettki
    orcid: 0009-0006-7237-6121
  - given-names: Wolf
    surname: De Wulf
    orcid: 0000-0002-0219-3120
    affiliation: 3
  - name: Lyndon R. Duong
    equal-contrib: true
    orcid: 0000-0003-0575-1033
    affiliation: 4
  - name: Pierre-Etienne Fiquet
    equal-contrib: true
    orcid: 0000-0002-8301-2220
    affiliation: 1
  - name: Daniel Herrera-Esposito
    orcid: 0000-0001-8181-9787
    affiliation: 5
  - name: Emily E Meyer
    orcid: 0009-0004-1302-1510
    affiliation: 6
  - name: Nikhil Parthasarathy
    equal-contrib: true
    orcid: 0000-0003-2572-6492
    affiliation: 7
  - name: Erica Shook
    orcid: 0009-0004-3657-7562
    affiliation: 8
  - given-names: Sarah Jo
    surname: Venditto
    orcid: 0000-0003-4681-0538
    affiliation: 1
  - name: Guillaume Viejo
    orcid: 0000-0002-2450-7397
    affiliation: 1
  - name: Thomas E. Yerxa
    equal-contrib: true
    orcid: 0000-0003-2687-0816
    affiliation: 9
  - name: Xinyuan Zhao
    equal-contrib: true
    affiliation: 10
    orcid: 0000-0003-1770-631X
  - given-names: Raffles Xingqi
    surname: Zhu
    orcid: 0009-0006-1930-8912
  - name: Eero P. Simoncelli
    orcid: 0000-0002-1206-527X
    affiliation: "1, 10"
affiliations:
 - name: Center for Computational Neuroscience, Flatiron Institute, New York, NY, USA
   index: 1
 - name:  School of Optometry, Indiana University, Bloomington, IN, USA
   index: 2
 - name: School of Informatics, University of Edinburgh, Edinburgh, UK
   index: 3
 - name: Apple Inc., Cupertino, CA, USA
   index: 4
 - name: School of Public and International Affairs, Princeton University, Princeton, NJ, USA
   index: 5
 - name: Department of Psychology, University of Pennsylvania, Philadelphia, PA, USA
   index: 6
 - name: Google DeepMind, London, UK
   index: 7
 - name: Zuckerman Institute, Columbia University, New York, NY, USA
   index: 8
 - name: Meta Inc., Menlo Park, CA, USA
   index: 9
 - name: Center for Neural Science, New York University, New York, NY, USA
   index: 10
date: October 2026
bibliography: paper.bib
---

# Summary

<!-- Summary: A description of the high-level functionality and purpose of the software for a diverse, non-specialist audience. -->
Plenoptic is an open-source python package for model-based stimulus synthesis. In model-based stimulus synthesis, stimuli are optimized to satisfy a chosen criterion in order to characterize model properties, enabling researchers to better understand and compare their models. Example criteria include matching the response to an existing stimulus ("model metamers", e.g., Freeman and Simoncelli, 2011), maximally contrasting the predictions of two competing models ("MAD Competition", Wang and Simoncelli, 2008), or finding small perturbations that change model responses as much or little as possible ("eigendistortions", Berardino et al., 2017). Plenoptic is built on PyTorch, allowing the application of stimulus synthesis methods to any model which is: stimulus-computable; implemented in PyTorch; and end-to-end differentiable. By facilitating the application of model-based stimulus synthesis to a wider variety of models and problems, Plenoptic tightens the loop between model development and experiments, enabling scientists to better test the alignment between computational models and biological sensory systems.

# Statement of need
<!-- A section that clearly illustrates the research purpose of the software and places it in the context of related work. This should clearly state what problems the software is designed to solve, who the target audience is, and its relation to other work. -->

In sensory perception and neuroscience, hypotheses about the processing of signals such as images are often expressed as computational models, which are tested and compared by their ability to predict experimental data. However, prediction accuracy alone is insufficient for understanding a model's behavior, or for comparing it to the system under study: models built on very different assumptions often predict the available data equally well, and thus cannot be distinguished by prediction alone. The model-based stimulus synthesis methods provided by Plenoptic serve as a complementary set of tools for model evaluation.

All synthesis methods in plenoptic have been published and described elsewhere, as cited in the Summary section. The goal of plenoptic is to make these methods more accessible by providing model-agnostic PyTorch (and thus GPU-accelerated) implementations of them so that researchers can use them with their own PyTorch models. While several papers shared code that contained an implementation of one of these methods, the code was focused on reproducing their specific results, and were generally not installable, documented, tested, or maintained.

The methods in plenoptic allow users to generate stimuli which enable interpretation of model properties through examination of features that are enhanced, suppressed, or discarded. The intended users are researchers in neuroscience, psychology, and machine learning, who are building and applying models that process perceptual stimuli. Plenoptic's methods have been developed and tested on images, but are applicable to other stimulus modalities as well (e.g., audio, video). Plenoptic's synthesis methods enable users to perform "informal psychophysics", using their own perceptual systems to examine the synthesized stimuli. More importantly, these methods are intended to tighten the model-experiment loop: researchers should develop a set of stimuli that they can use in further perceptual or neural experiments to validate or falsify model predictions.

# State of the field
<!-- A description of how this software compares to other commonly-used packages in the research area. If related tools exist, provide a clear “build vs. contribute” justification explaining your unique scholarly contribution and why existing alternatives are insufficient. -->

Research code has been shared with implementations of the model metamer synthesis method for specific research problems: e.g., [from](https://github.com/LabForComputationalVision/textureSynth) @portilla_parametric_2000, [from](https://github.com/freeman-lab/metamers/) @freeman_metamers_2011, [from](https://github.com/jenellefeather/model_metamers_pytorch) @Feather2023-model-metam. However, the two former implementations are written in MATLAB and only operate on the model described in their respective papers, while the latter focuses on reproducing the results presented in the paper. Additionally, no public implementation exists of the other two synthesis methods (eigendistortions and MAD competition). MATLAB and numpy implementations exist for some of the models included in plenoptic (in some cases, maintained by some of plenoptic's authors), but no PyTorch implementation.

There are a handful of related software packages that focus specifically on feature visualization in neural networks:

- [lucent](https://github.com/greentfrapp/lucent) is a PyTorch implementation of the TensorFlow [lucid](https://github.com/tensorflow/lucid) library, which provides a series of tools for interpretability in deep neural networks.
- [robustness](https://github.com/MadryLab/robustness) is a similar PyTorch-based package for "training, evaluating, and exploring neural networks", which includes methods for generating adversarial examples and has been adapted by previous projects (e.g., @Feather2023-model-metam) for  metamer synthesis.
- [horama](https://github.com/serre-lab/Horama) is "a compact library designed for Feature Visualization experiments", which focuses on providing an implementation of @Fel2023-craft.

Feature visualization is a related cluster of ideas and several of these visualizations (such as adversarial examples) can also be synthesized with plenoptic. However, those libraries, which are no longer maintained, are specifically focused on "neural network interpretability", whereas plenoptic is model-agnostic and focuses on methods which investigate the relationship between the representations in artificial and biological perceptual systems.

# Software design

<!-- An explanation of the trade-offs you weighed, the design/architecture you chose, and why it matters for your research application. This should demonstrate meaningful design thinking beyond a superficial code structure description. -->

The primary goal for plenoptic is to make the included synthesis methods as broadly applicable as possible. All of these methods require computing the gradient of the model with respect to its input and using this information in some way to update an input. When the first of these methods (model metamers) was developed, that required manually computing the gradients for each model. However, the development and proliferation of automatic differentiation in software packages such as PyTorch simplifies this process: it allowed us to set up the problem and have the package compute the gradients as needed. Thus, plenoptic must be built on top of one of these libraries. We wanted to use python, the most commonly-used open source language within the neuroscience community, and chose PyTorch, for its easy-to-use syntax and wide adoption.

In order to make our synthesis objects as broadly applicable as possible, we sought to design the synthesis methods as objects which:

- Are model-agnostic: any model that is callable, accepts and returns a `torch.Tensor`, and can be differentiated by PyTorch will work with plenoptic's synthesis methods. Plenoptic's documentation includes examples using the package's built-in models, custom models, and those from external packages (`torchvision`, `timm`, `pyiqa`).
- Are flexible: two of the synthesis methods (metamers and MAD Competition) are iterative optimization procedures. For these, the user is able to specify the loss function, an optional penalty (which is included in the objective function as a way of e.g., encouraging all pixel values to lie between 0 and 1 for images), the optimizer, and the scheduler. Our documentation explains what properties are required for these, and they are compatible with existing PyTorch objects (e.g., any optimizer in `torch.optim`).
- Reuse PyTorch conventions where possible: while the models included in plenoptic inherit PyTorch's `torch.nn.Module` class (commonly used for models and their components), PyTorch does not have any built-in objects that represent optimization problems, and so synthesis objects do not inherit any PyTorch class. They do match the `torch.nn.Module` conventions where it makes sense: they have `to`, `load`, and `save` methods with identical call signatures.
- Are consistent with each other: the synthesis methods all operate in slightly different ways, but their methods and method signatures are as consistent as possible. For example, both metamers and MAD Competition are iterative optimization procedures, while eigendistortion is not. Thus, while all three corresponding objects have `synthesize` methods, only `Metamer` and `MADCompetition` have `setup` methods, which allow users to set the optimizer, scheduler, and optimization initialization tensor.

<!-- this paragraph inspired by my frustration with trying to understand how lucent/horama/robustness perform feature visualization -->
We also try to facilitate reproducibility by exposing the relevant components to the user. While almost every component has sensible defaults, all are exposed as method arguments. For example, metamer synthesis, as mentioned above, is an iterative optimization procedure. Therefore, in addition to the model and target image, setting up and running the optimization problem also requires: a loss function, a penalty function (e.g., to constrain pixel values to a displayable range), a scalar which balances these two components of the objective function, a tensor to initialize the synthesis procedure, an optimizer (with arguments), an optional learning rate scheduler (with arguments), and an integer defining the number of iterations to run. The libraries mentioned above which perform similar stimulus synthesis hide these details within their synthesis methods, requiring examination of the source code in order to see e.g., how synthesis is initialized. In plenoptic, by contrast, these are all optional arguments to the `Metamer` object's initialization, `setup`, or `synthesize` methods. Furthermore, these objects are all python basic types, PyTorch tensors, standard PyTorch objects, or simple functions. This allows users to easily understand what choices are being made.

Plenoptic's primary focus is on the synthesis methods, but we include a variety of models, image quality metrics, and image processing methods. These are included because they are useful for demonstrating how to use the included synthesis methods and are generally useful for vision science research. To that end, these objects and functions are stand-alone and are designed to meet the above desiderata as well.

Plenoptic also includes a variety of functions for the creation of `matplotlib` plots, found within the appropriately-named `plot` module. These are intended to make the creation of good-enough diagnostic plots straightforward. There are three classes of plotting functions:

- those that operate on tensors. These functions accept tensors and create simple plots: a histogram of the distribution of values, displaying the image without interpolation, arraying many images into a single figure, or animating a video without interpolation. These functions can either operate on single axes objects, allowing them to be combined into more complex plots, or create multi-axes figures, depending on user input.
- those that operate on synthesis objects. These axis-level functions accept a single synthesis object and visualize the corresponding synthesized image. The user can specify the axis for the plot and the axis is returned by the function, allowing these plots to be combined in larger, more complex plots, both by plenoptic itself (in the functions described in the following point) or by users.
- those that combine synthesis object plots. These figure-level functions combine selections of the above plots into a single figure or animation in order to allow users to quickly create diagnostic plots and visualize the synthesis procedure.

The above plotting methods are all intended for (and tested on) images, represented as 4-dimensional tensors. While the synthesis methods work with other stimulus modalities (in particular, audio and video), we have not yet developed similar diagnostic methods.

<!-- is this code helpful? I'm trying to get at Edoardo's comment that in this section "a reader gets a clear sense of why the package is designed this way, but less of what the overall structure is" so I'm trying to show people how it fits together -->
Putting it all together, a minimal (but real) metamer synthesis example looks like the following:

```python
import plenoptic as po
# Load image as 4d tensor
img = po.load_images("path/to/image.png")
# Initialize one of our included models
model = po.models.LuminanceGainControl(
    kernel_size=(31, 31), pad_mode="circular",
    pretrained=True, cache_filt=True,
).eval()
# Remove gradients from model's learnable parameters
po.remove_grad(model)
# Initialize metamer object, including setting loss function (optional)
met = po.Metamer(img, model, loss_function=po.loss.l2_norm)
# Set optimizer (This whole call to setup is optional)
met.setup(optimizer=torch.optim.LBFGS)
# Run synthesis
met.synthesize(1300, stop_criterion=1e-11)

# Create diagnostic plot, returning a matplotlib figure
po.plot.synthesis_status(met).savefig("diagnostic_plot.svg")

# One could also extract the resulting metamer image and loss to
# examine them yourself, though plots showing these objects are
# included in the generic `synthesis_status` plot created above.
import matplotlib.pyplot as plt
plt.plot(met.losses)
plt.imshow(met.metamer.detach())
```

Synthesizing a metamer requires only the target image, the model whose representation we will match, and the number of iterations to run synthesis for; all other arguments are optional.

# Research impact statement
<!-- Evidence of realized impact (publications, external use, integrations) or credible near-term significance (benchmarks, reproducible materials, community-readiness signals). The evidence should be compelling and specific, not aspirational. -->
<!-- Mention (if applicable) a representative set of past or ongoing research projects using the software and recent scholarly publications enabled by it. -->

Plenoptic has been used in several published studies, pre-prints, and PhD theses: @Woo2023-dynam-patter, @parthasarathy2024layerwise, @olianezhad2025visual, @feather2025discriminating, @mahncke2025visibility, @maruya2025phantom, @meyer2026transformation, @Yerxa-phd, @Broderick2026-foveat-metam, @azeglio2026multi. <!-- codespell:ignore theses -->

The developers of plenoptic take part in a variety of outreach methods. In addition to presenting at relevant conferences [@Duong2023-plenop;@Broderick2025-plenop;@Broderick2026-plenop;@Broderick2026-biasing-optim], the developers reach users by teaching at summer schools ([Cold Spring Harbor Labs, Computational Neuroscience: Vision](https://meetings.cshl.edu/courses.aspx?course=c-visi) course, 2024 and 2026) and running workshops ([at VSS 2025](https://web.archive.org/web/20260317095307/https://www.visionsciences.org/2025-plenoptic-satellite/)). The goal is to present users with an opportunity to interact directly with the developers and to try out the package with live-coding and exercises.

As the plenoptic developers are employees of the Simons Foundation's Flatiron Institute, we take part in the Simons Foundation [summer internship program](https://www.simonsfoundation.org/summer-at-simons/) and have done so for the past three summers. We have had three interns work on plenoptic or related packages for their internship, and one additional intern contribute to the package after their internship concluded. All four former interns (Hanna Dettki, Emily Meyer, Raffles Zhu, and Wolf De Wulf) are authors on this paper.

Plenoptic's documentation contains many reproducible examples, as well as reproductions of published results. Our documentation is a sphinx site written using [myst-parser](https://myst-parser.readthedocs.io/en/latest/index.html) and [myst-nb](https://myst-nb.readthedocs.io/en/latest/index.html) and thus the vast majority of the code in the documentation is executed at build time, ensuring reproducibility. The included notebooks also have links to run them on [mybinder](https://mybinder.org/). Several pages in our documentation demonstrate how to reproduce results from the literature, and we are always adding more. Currently we show how to use plenoptic to reproduce some of the results from  @portilla_parametric_2000, @Szegedy2013, @Matejka2017-same-stats (the ["datasaurus dozen"](https://en.wikipedia.org/wiki/Datasaurus_dozen)), @berardino_eigen-distortions_2017, and @Feather2023-model-metam. Note that several of these examples require more time than is desirable during the documentation build, and thus these examples are run as part of the tests instead, checking for exact reproducibility against cached versions of earlier runs, and are only loaded in the documentation.

# AI usage disclosure
<!-- Transparent disclosure of any use of generative AI in the software creation, documentation, or paper authoring. If no AI tools were used, state this explicitly. If AI tools were used, describe how they were used and how the quality and correctness of AI-generated content was verified. -->

The majority of plenoptic has been written without the use of generative AI tools. The exceptions are in the implementation of penalty functions in [PR 411](https://github.com/plenoptic-org/plenoptic/pull/411) and the addition of support for color images to the Portilla-Simoncelli model in (the currently unmerged) [PR 482](https://github.com/plenoptic-org/plenoptic/pull/482), both by Daniel Herrera-Esposito, whose disclosures follow:

> For PR 411, GPT-5.2 was used for the code autocomplete. For PR 482, Codex 0.156.0 with GPT-5.6-Sol was used for code generation. For both I affirm reviewed, modified, and validated all AI-generated content while making primary architectural and design decisions.

In addition to the PR author, the above contributions were reviewed by William F. Broderick.

# Acknowledgments
<!-- Acknowledgement of any financial support. -->

Plenoptic's development and maintenance is supported by the [Center for Computational Neuroscience](https://www.simonsfoundation.org/flatiron/center-for-computational-neuroscience/), in the Flatiron Institute of the Simons Foundation.

# References
