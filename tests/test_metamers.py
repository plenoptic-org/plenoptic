import copy
import functools
import math
import re
from contextlib import nullcontext as does_not_raise

import pytest
import torch

import plenoptic as po
from conftest import DEVICE, check_loss_saved_synth


# in order for pickling to work with functions, they must be defined at top of
# module: https://stackoverflow.com/a/36995008
def custom_loss(x1, x2):
    return (x1 - x2).sum()


def custom_penalty(x1):
    return po.regularize.penalize_range(x1, allowed_range=(0.2, 0.8))


def custom_penalty2(x1):
    return po.regularize.penalize_range(x1, allowed_range=(0.3, 0.7))


class TestMetamers:
    @pytest.fixture(scope="class")
    @classmethod
    def gaussian_einstein_img_metamer_saved(cls, einstein_img, tmp_path_factory):
        model = po.models.Gaussian((31, 31)).to(DEVICE)
        po.remove_grad(model)
        model.eval()
        met = po.Metamer(einstein_img, model)
        met.synthesize(2)
        save_path = (
            tmp_path_factory.mktemp("data") / "gaussian_einstein_img_metamer_saved.pt"
        )
        met.save(save_path)
        return save_path

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("loss_func", ["mse", "l2", "custom"])
    @pytest.mark.parametrize("penalty_function", ["range", "custom"])
    @pytest.mark.parametrize(
        "fail",
        [False, "img", "model", "loss", "penalty", "penalty_lambda", "dtype"],
    )
    @pytest.mark.parametrize("penalty_lambda", [0.1, 0])
    def test_save_load(
        self,
        einstein_img,
        model,
        loss_func,
        fail,
        penalty_lambda,
        penalty_function,
        tmp_path,
    ):
        if loss_func == "mse":
            loss = po.loss.mse
        elif loss_func == "l2":
            loss = po.loss.l2_norm
        elif loss_func == "custom":
            loss = custom_loss
        if penalty_function == "range":
            penalty = po.regularize.penalize_range
        elif penalty_function == "custom":
            penalty = custom_penalty
        met = po.Metamer(
            einstein_img,
            model,
            loss_function=loss,
            penalty_lambda=penalty_lambda,
            penalty_function=penalty,
        )
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_save_load.pt")
        if fail:
            if fail == "img":
                einstein_img = torch.rand_like(einstein_img)
                expectation = pytest.raises(
                    ValueError,
                    match="Saved and initialized attribute image have different values",
                )
            elif fail == "model":
                model = po.models.Gaussian(30).to(DEVICE)
                po.remove_grad(model)
                model.eval()
                expectation = pytest.raises(
                    ValueError,
                    match=("Saved and initialized model output have different values"),
                )
            elif fail == "loss":
                loss = po.loss.relative_sse
                expectation = pytest.raises(
                    ValueError,
                    match=(
                        "Saved and initialized loss_function output have different "
                        "values"
                    ),
                )
            elif fail == "penalty":
                penalty = custom_penalty2
                expectation = pytest.raises(
                    ValueError,
                    match=(
                        "Saved and initialized penalty_function output have different"
                        " values"
                    ),
                )
            elif fail == "penalty_lambda":
                penalty_lambda = 0.5
                expectation = pytest.raises(
                    ValueError,
                    match=("Saved and initialized penalty_lambda are different"),
                )
            elif fail == "dtype":
                einstein_img = einstein_img.to(torch.float64)
                # need to create new instance of model, because otherwise the
                # version with doubles as weights will persist for other tests
                model = po.models.LinearNonlinear((31, 31)).to(DEVICE)
                po.remove_grad(model)
                model.to(torch.float64)
                model.eval()
                expectation = pytest.raises(
                    ValueError,
                    match="Saved and initialized attribute image have different dtype",
                )
            met_copy = po.Metamer(
                einstein_img,
                model,
                loss_function=loss,
                penalty_lambda=penalty_lambda,
                penalty_function=penalty,
            )
            with expectation:
                met_copy.load(
                    tmp_path / "test_metamer_save_load.pt",
                    map_location=DEVICE,
                )
        else:
            met_copy = po.Metamer(
                einstein_img,
                model,
                loss_function=loss,
                penalty_lambda=penalty_lambda,
                penalty_function=penalty,
            )
            met_copy.load(
                tmp_path / "test_metamer_save_load.pt",
                map_location=DEVICE,
            )
            for k in [
                "image",
                "saved_metamer",
                "metamer",
                "target_representation",
            ]:
                if not getattr(met, k).allclose(getattr(met_copy, k), rtol=1e-2):
                    raise ValueError(
                        f"Something went wrong with saving and loading! {k} not"
                        " the same"
                    )
            # check loss functions correctly saved
            met_loss = met.loss_function(
                met.model(met.metamer), met.target_representation
            )
            met_copy_loss = met_copy.loss_function(
                met.model(met.metamer), met_copy.target_representation
            )
            if not torch.allclose(met_loss, met_copy_loss, rtol=1e-2):
                raise ValueError(
                    "Loss function not properly saved! Before saving was"
                    f" {met_loss}, after loading was {met_copy_loss}"
                )
            # check that can resume
            met_copy.synthesize(
                max_iter=4,
                store_progress=True,
            )

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_setup_initial_image(self, einstein_img, curie_img, model):
        met = po.Metamer(einstein_img, model)
        met.setup(curie_img)
        met.synthesize(5)

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("warn", ["shape", "ndim"])
    @pytest.mark.filterwarnings("ignore:.*mostly been tested on 4d inputs:UserWarning")
    def test_setup_initial_image_warn(self, einstein_img, curie_img, model, warn):
        met = po.Metamer(einstein_img, model)
        if warn == "shape":
            img = curie_img[..., :255, :255]
        elif warn == "ndim":
            img = curie_img[0]
        txt = "initial_image and image are different sizes"
        with pytest.warns(UserWarning, match=txt):
            met.setup(img)

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_setup_fail(self, einstein_img, model):
        met = po.Metamer(einstein_img, model)
        met.setup()
        with pytest.raises(ValueError, match=r"setup\(\) can only be called once"):
            met.setup()

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.filterwarnings("ignore:You will need to call setup:UserWarning")
    def test_synth_then_setup(self, einstein_img, model, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.setup(optimizer=torch.optim.SGD)
        met.synthesize(max_iter=4)
        met.save(tmp_path / "test_metamer_synth_then_setup.pt")
        met = po.Metamer(einstein_img, model)
        met.load(tmp_path / "test_metamer_synth_then_setup.pt")
        with pytest.raises(ValueError, match="Don't know how to initialize"):
            met.synthesize(5)
        met.setup(optimizer=torch.optim.SGD)
        met.synthesize(5)

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_setup_load_fail(self, einstein_img, model, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4)
        met.save(tmp_path / "test_metamer_setup_load_fail.pt")
        met = po.Metamer(einstein_img, model)
        met.load(tmp_path / "test_metamer_setup_load_fail.pt")
        with pytest.raises(
            ValueError, match="Cannot set initial_image after calling load"
        ):
            met.setup(po.data.curie())

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("fail", ["synth", "setup", "continue"])
    def test_load_init_fail(self, einstein_img, model, fail, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_load_init_fail.pt")
        if fail != "continue":
            met = po.Metamer(einstein_img, model)
            if fail == "setup":
                met.setup()
            elif fail == "synth":
                met.synthesize(max_iter=4, store_progress=True)
        with pytest.raises(
            ValueError, match="load can only be called with a just-initialized"
        ):
            met.load(tmp_path / "test_metamer_load_init_fail.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("fail", [False, "name", "behavior"])
    def test_load_names(self, fail, einstein_img, model, tmp_path):
        # name and behavior same as our LinearNonlinear, but module path is
        # different
        if fail is False:

            class LinearNonlinear(torch.nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()
                    self.model = po.models.LinearNonlinear((31, 31)).to(DEVICE)

                def forward(self, *args, **kwargs):
                    return self.model(*args, **kwargs)

            model2 = LinearNonlinear()
            expectation = does_not_raise()
        # name different but behavior same
        elif fail == "name":

            class LinearNonlinearFAIL(torch.nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()
                    self.model = po.models.LinearNonlinear((31, 31)).to(DEVICE)

                def forward(self, *args, **kwargs):
                    return self.model(*args, **kwargs)

            model2 = LinearNonlinearFAIL()
            expectation = pytest.raises(
                ValueError, match="Saved and initialized model have different names"
            )
        # name same but behavior different
        elif fail == "behavior":

            class LinearNonlinear(torch.nn.Module):
                def __init__(self, *args, **kwargs):
                    super().__init__()
                    self.model = po.models.LinearNonlinear((16, 16)).to(DEVICE)

                def forward(self, *args, **kwargs):
                    return self.model(*args, **kwargs)

            model2 = LinearNonlinear()
            expectation = pytest.raises(
                ValueError,
                match="Saved and initialized model output have different values",
            )
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / f"test_metamer_load_names_{fail}.pt")
        po.remove_grad(model2)
        model2.eval()
        met = po.Metamer(einstein_img, model2)
        with expectation:
            met.load(tmp_path / f"test_metamer_load_names_{fail}.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_examine_saved_object(self, einstein_img, model, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_examine.pt")
        po.io.examine_saved_synthesis(tmp_path / "test_metamer_examine.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("synth_type", ["eig", "mad"])
    def test_load_object_type(self, einstein_img, model, synth_type, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_load_object_type.pt")
        if synth_type == "eig":
            met = po.Eigendistortion(einstein_img, model)
        elif synth_type == "mad":
            met = po.MADCompetition(
                einstein_img,
                po.metric.mse,
                po.metric.mse,
                "min",
                metric_tradeoff_lambda=1,
            )
        with pytest.raises(
            ValueError, match="Saved object was a.* but initialized object is"
        ):
            met.load(tmp_path / "test_metamer_load_object_type.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("model_behav", ["dtype", "shape", "name"])
    def test_load_model_change(self, einstein_img, model, model_behav, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_load_model_change.pt")
        if model_behav == "dtype":
            # this actually gets raised in the model validation step (during init), not
            # load.
            expectation = pytest.raises(TypeError, match="model changes precision")
        elif model_behav == "shape":
            expectation = pytest.raises(
                ValueError,
                match="Saved and initialized model output have different shape",
            )
        elif model_behav == "name":
            expectation = pytest.raises(
                ValueError, match="Saved and initialized model have different names"
            )

        class NewModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, x):
                if model_behav == "dtype":
                    return self.model(x).to(torch.float64)
                elif model_behav == "shape":
                    return self.model(x).flatten(-2)
                elif model_behav == "name":
                    return self.model(x)

        model = NewModel()
        model.eval()
        with expectation:
            met = po.Metamer(einstein_img, model)
            met.load(tmp_path / "test_metamer_load_model_change.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("loss_behav", ["dtype", "shape", "name"])
    def test_load_loss_change(self, einstein_img, model, loss_behav, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_load_loss_change.pt")

        def new_loss(x, y):
            if loss_behav == "dtype":
                return po.loss.mse(x, y).to(torch.float64)
            elif loss_behav == "shape":
                return torch.stack([po.loss.mse(x, y) for _ in range(2)]).unsqueeze(0)
            elif loss_behav == "name":
                return po.loss.mse(x, y)

        met = po.Metamer(einstein_img, model, loss_function=new_loss)
        if loss_behav == "name":
            expectation_str = "Saved and initialized loss_function have different names"
        else:
            expectation_str = (
                "Saved and initialized loss_function output have different"
                f" {loss_behav}"
            )
        with pytest.raises(ValueError, match=expectation_str):
            met.load(tmp_path / "test_metamer_load_loss_change.pt")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("attribute", ["saved", "init"])
    def test_load_attributes(self, einstein_img, model, attribute, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        if attribute == "saved":
            met.test = "BAD"
            err_str = "Saved"
        met.save(tmp_path / "test_metamer_load_attributes.pt")
        met = po.Metamer(einstein_img, model)
        if attribute == "init":
            met.test = "BAD"
            err_str = "Initialized"
        with pytest.raises(
            ValueError, match=rf"{err_str} object has 1 attribute\(s\) not present"
        ):
            met.load(tmp_path / "test_metamer_load_attributes.pt")

    @pytest.mark.parametrize(
        "model",
        ["frontend.OnOff.nograd.ctf"],
        indirect=True,
    )
    @pytest.mark.parametrize(
        "optim_opts",
        [
            None,
            "SGD",
            "SGD-args",
            "Adam",
            "Adam-args",
            "Scheduler",
            "Scheduler-args",
            "LBFGS",
            "LBFGS-args",
        ],
    )
    @pytest.mark.parametrize("fail", [True, False])
    @pytest.mark.parametrize("coarse_to_fine", [True, False])
    @pytest.mark.filterwarnings("ignore:You will need to call setup:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_load_optimizer(
        self, curie_img, model, coarse_to_fine, optim_opts, fail, tmp_path
    ):
        if coarse_to_fine:
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        scheduler = None
        optimizer = None
        optimizer_kwargs = None
        scheduler_kwargs = None
        check_optimizer = [torch.optim.Adam, {"eps": 1e-8, "lr": 0.01}]
        check_scheduler = None
        if optim_opts is not None:
            if "Scheduler" in optim_opts:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
                check_scheduler = [
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                    {"factor": 0.1},
                ]
                if "args" in optim_opts:
                    scheduler_kwargs = {"factor": 1e-3}
                    check_scheduler[1] = {"factor": 1e-3}
            else:
                if "Adam" in optim_opts:
                    optimizer = torch.optim.Adam
                elif "SGD" in optim_opts:
                    optimizer = torch.optim.SGD
                    check_optimizer[0] = torch.optim.SGD
                    check_optimizer[1] = {"lr": 0.01}
                elif "LBFGS" in optim_opts:
                    optimizer = torch.optim.LBFGS
                    check_optimizer[0] = torch.optim.LBFGS
                    check_optimizer[1] = {"lr": 0.01}
                if "args" in optim_opts:
                    optimizer_kwargs = {"lr": 1}
                    check_optimizer[1] = {"lr": 1}
        met.setup(
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_kwargs=optimizer_kwargs,
            scheduler_kwargs=scheduler_kwargs,
        )
        met.synthesize(max_iter=5)
        met.save(tmp_path / "test_metamer_optimizer.pt")
        if coarse_to_fine:
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        met.load(tmp_path / "test_metamer_optimizer.pt")
        optimizer_kwargs = None
        scheduler_kwargs = None
        if not fail:
            if optim_opts is not None:
                if "Adam" in optim_opts:
                    optimizer = torch.optim.Adam
                elif "SGD" in optim_opts:
                    optimizer = torch.optim.SGD
                elif "LBFGS" in optim_opts:
                    optimizer = torch.optim.LBFGS
                if "Scheduler" in optim_opts:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
            expectation = does_not_raise()
        else:
            expect_str = "User-specified optimizer must have same type"
            if optim_opts is None:
                optimizer = torch.optim.SGD
            else:
                if optim_opts == "Adam":
                    optimizer = torch.optim.SGD
                elif optim_opts == "Adam-args":
                    optimizer = torch.optim.Adam
                    optimizer_kwargs = {"lr": 1}
                    expect_str = (
                        "When initializing optimizer after load, optimizer_kwargs"
                    )
                elif optim_opts == "SGD":
                    optimizer = None
                    expect_str = "Don't know how to initialize saved optimizer"
                elif optim_opts == "SGD-args":
                    optimizer = torch.optim.SGD
                    optimizer_kwargs = {"lr": 1}
                    expect_str = (
                        "When initializing optimizer after load, optimizer_kwargs"
                    )
                elif optim_opts == "LBFGS":
                    optimizer = None
                    expect_str = "Don't know how to initialize saved optimizer"
                elif optim_opts == "LBFGS-args":
                    optimizer = torch.optim.LBFGS
                    optimizer_kwargs = {"lr": 1}
                    expect_str = (
                        "When initializing optimizer after load, optimizer_kwargs"
                    )
                elif optim_opts == "Scheduler":
                    scheduler = torch.optim.lr_scheduler.ConstantLR
                    expect_str = "User-specified scheduler must have same type"
                elif optim_opts == "Scheduler-args":
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
                    scheduler_kwargs = {"factor": 1e-3}
                    expect_str = (
                        "When initializing scheduler after load, scheduler_kwargs"
                    )
            expectation = pytest.raises(ValueError, match=expect_str)
        # these fail during setup
        with expectation:
            met.setup(
                optimizer=optimizer,
                scheduler=scheduler,
                optimizer_kwargs=optimizer_kwargs,
                scheduler_kwargs=scheduler_kwargs,
            )
            met.synthesize(max_iter=5)
            if not isinstance(met.optimizer, check_optimizer[0]):
                raise ValueError("Didn't properly set optimizer!")
            state_dict = met.optimizer.state_dict()["param_groups"][0]
            for k, v in check_optimizer[1].items():
                if state_dict[k] != v:
                    raise ValueError(
                        "Didn't properly set optimizer kwargs! "
                        f"Expected {v} but got {state_dict[k]}!"
                    )
            if check_scheduler is not None:
                if not isinstance(met.scheduler, check_scheduler[0]):
                    raise ValueError("Didn't properly set scheduler!")
                state_dict = met.scheduler.state_dict()
                for k, v in check_scheduler[1].items():
                    if met.scheduler.state_dict()[k] != v:
                        raise ValueError("Didn't properly set scheduler kwargs!")
            elif met.scheduler is not None:
                raise ValueError("Didn't set scheduler to None!")

    @pytest.mark.parametrize(
        "model",
        ["frontend.OnOff.nograd.ctf"],
        indirect=True,
    )
    @pytest.mark.parametrize("coarse_to_fine", [True, False])
    @pytest.mark.filterwarnings("ignore:You will need to call setup:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_load_scheduler_req_args(self, curie_img, model, coarse_to_fine, tmp_path):
        # some schedulers require arguments on initialization
        if coarse_to_fine:
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        scheduler = torch.optim.lr_scheduler.StepLR
        scheduler_kwargs = {"step_size": 100}
        met.setup(scheduler=scheduler, scheduler_kwargs=scheduler_kwargs)
        met.synthesize(max_iter=5)
        met.save(tmp_path / "test_metamer_load_scheduler.pt")

        if coarse_to_fine:
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        met.load(tmp_path / "test_metamer_load_scheduler.pt")
        met.setup(scheduler=scheduler)
        met.synthesize(max_iter=5)
        if not isinstance(met.scheduler, scheduler):
            raise ValueError("Didn't properly set scheduler!")
        for k, v in scheduler_kwargs.items():
            if met.scheduler.state_dict()[k] != v:
                raise ValueError("Didn't properly set scheduler kwargs!")

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_load_tol(self, einstein_img, model, tmp_path):
        met = po.Metamer(einstein_img, model)
        met.synthesize(5)
        met.save(tmp_path / "test_metamer_load_tol.pt")
        met = po.Metamer(
            (1 - 1e-7) * einstein_img + 1e-7 * torch.rand_like(einstein_img),
            model,
        )
        with pytest.raises(ValueError, match="Saved and initialized attribute image"):
            met.load(tmp_path / "test_metamer_load_tol.pt")
        met.load(tmp_path / "test_metamer_load_tol.pt", tensor_equality_atol=1e-7)

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    @pytest.mark.parametrize("load", [True, False])
    @pytest.mark.filterwarnings("ignore:You will need to call setup:UserWarning")
    def test_resume_synthesis(self, einstein_img, curie_img, model, load, tmp_path):
        met = po.Metamer(einstein_img, model)
        # Adam has some stochasticity in its initialization(?), so this test doesn't
        # quite work with it (it does if you do po.set_seed(2) at the top of the
        # function)
        met.setup(curie_img, optimizer=torch.optim.SGD)
        met.synthesize(10)
        met_copy = po.Metamer(einstein_img, model)
        met_copy.setup(curie_img, optimizer=torch.optim.SGD)
        met_copy.synthesize(5)
        if load:
            met_copy.save(tmp_path / "test_metamer_resume_synthesis.pt")
            met_copy = po.Metamer(einstein_img, model)
            met_copy.load(tmp_path / "test_metamer_resume_synthesis.pt")
            met_copy.setup(optimizer=torch.optim.SGD)
            met_copy.synthesize(5)
        else:
            met_copy.synthesize(5)
        if not torch.allclose(met.metamer, met_copy.metamer):
            raise ValueError("Resuming synthesis different than just continuing!")

    # test that we support models with 3d and 4d outputs
    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli", "frontend.LinearNonlinear.nograd"],
        indirect=True,
    )
    @pytest.mark.filterwarnings("ignore:input_tensor range is:UserWarning")
    def test_model_dimensionality_real(self, einstein_img, model):
        met = po.Metamer(einstein_img, model)
        met.synthesize(5)

    @pytest.mark.parametrize(
        "model",
        [f"diff_dims-{i}" for i in range(1, 6)],
        indirect=True,
    )
    @pytest.mark.parametrize("input_dim", [2, 3, 4, 5])
    @pytest.mark.filterwarnings("ignore:.*mostly been tested on 4d inputs:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:.*mostly been tested on models which:UserWarning"
    )
    def test_dimensionality(self, einstein_img, input_dim, model):
        img = einstein_img.squeeze()
        while img.ndimension() < input_dim:
            img = img.unsqueeze(0)
        met = po.Metamer(img, model)
        met.synthesize(5)

    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.parametrize("store_progress", [True, 2, 3])
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_store_rep(self, einstein_img, model, store_progress):
        if hasattr(model, "scales"):
            metamer = po.MetamerCTF(einstein_img, model)
        else:
            metamer = po.Metamer(einstein_img, model)
        max_iter = 3
        if store_progress == 3:
            max_iter = 6
        metamer.synthesize(max_iter=max_iter, store_progress=store_progress)
        check_loss_saved_synth(
            metamer.losses,
            metamer.saved_metamer,
            max_iter,
            metamer.objective_function,
            metamer.store_progress,
        )
        metamer.synthesize(max_iter=max_iter, store_progress=store_progress)
        check_loss_saved_synth(
            metamer.losses,
            metamer.saved_metamer,
            2 * max_iter,
            metamer.objective_function,
            metamer.store_progress,
        )

    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_save_metamer_empty(self, einstein_img, model):
        if hasattr(model, "scales"):
            metamer = po.MetamerCTF(einstein_img, model)
        else:
            metamer = po.Metamer(einstein_img, model)
        torch.equal(metamer.saved_metamer, torch.empty(0))
        metamer.synthesize(max_iter=3)
        torch.equal(metamer.saved_metamer, metamer.metamer.to("cpu"))

    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    @pytest.mark.parametrize("optim", [torch.optim.Adam, torch.optim.LBFGS])
    def test_metamer_loss_penalty_length(self, einstein_img, model, optim):
        po.set_seed(0)
        if hasattr(model, "scales"):
            met = po.MetamerCTF(einstein_img, model)
        else:
            met = po.Metamer(einstein_img, model)
        assert met.objective_function().numel() == 0
        torch.equal(met.losses, torch.empty(0))
        torch.equal(met.penalties, torch.empty(0))
        assert len(met.losses) == len(met.penalties) == 0
        met.setup(optimizer=optim)
        assert isinstance(met.objective_function(), torch.Tensor)
        assert len(met.losses) == len(met.penalties) == 1
        met.synthesize(max_iter=2)
        assert isinstance(met.objective_function(), torch.Tensor)
        assert len(met.losses) == len(met.penalties) == 3
        # calling objective_function should not increase the length of these attributes,
        # only calling synthesize should do that
        met.objective_function()
        assert len(met.losses) == len(met.penalties) == 3

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_warn_out_of_range_input(self, einstein_img, model):
        img = einstein_img + 1
        with pytest.warns(UserWarning, match="input_tensor range is"):
            po.Metamer(img, model)

    @pytest.mark.parametrize("iteration", [None, 0, -2, -3, 2, 1, 6, -7])
    @pytest.mark.parametrize("store_progress", [True, False, 2])
    @pytest.mark.parametrize("iteration_selection", ["floor", "ceiling", "round"])
    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_metamer_get_progress(
        self, einstein_img, model, iteration, store_progress, iteration_selection
    ):
        if hasattr(model, "scales"):
            met = po.MetamerCTF(einstein_img, model)
        else:
            met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=5, store_progress=store_progress)
        if iteration_selection == "floor":
            func = math.floor
        elif iteration_selection == "ceiling":
            func = math.ceil
        else:
            func = round
        expected_dict = {}
        if iteration is None:
            expected_dict["losses"] = met.losses[-1]
            expected_dict["penalties"] = met.penalties[-1]
            expected_dict.update(
                {
                    "iteration": 5,
                    "gradient_norm": None,
                    "pixel_change_norm": None,
                }
            )
            if store_progress:
                expected_dict.update(
                    {
                        "saved_metamer": met.metamer.to("cpu"),
                        "store_progress_iteration": 5,
                    }
                )
        elif iteration not in [6, -7]:
            expected_dict["losses"] = met.losses[iteration]
            expected_dict["penalties"] = met.penalties[iteration]
            if iteration < 0:
                # add one to account for loss and these attributes being off by one
                expected_dict.update(
                    {
                        "iteration": 6 + iteration,
                        "gradient_norm": met.gradient_norm[iteration + 1],
                        "pixel_change_norm": met.pixel_change_norm[iteration + 1],
                    }
                )
                if store_progress:
                    iter = func((6 + iteration) / store_progress)
                    expected_dict.update(
                        {
                            "saved_metamer": met.saved_metamer[iter],
                            "store_progress_iteration": iter * store_progress,
                        }
                    )
            else:
                expected_dict.update(
                    {
                        "iteration": iteration,
                        "gradient_norm": met.gradient_norm[iteration],
                        "pixel_change_norm": met.pixel_change_norm[iteration],
                    }
                )
                if store_progress:
                    iter = func(iteration / store_progress)
                    expected_dict.update(
                        {
                            "saved_metamer": met.saved_metamer[iter],
                            "store_progress_iteration": iter * store_progress,
                        }
                    )
        if iteration in [6, -7]:
            expectation = pytest.raises(IndexError, match=".*out of bounds with.*")
        elif store_progress == 2 and iteration in [1, -3]:
            expectation = pytest.warns(
                UserWarning, match="loss iteration and iteration"
            )
        else:
            expectation = does_not_raise()
        with expectation:
            progress = met.get_progress(iteration, iteration_selection)
            assert progress.keys() == expected_dict.keys()
            for k, v in progress.items():
                if isinstance(v, torch.Tensor):
                    assert torch.equal(v, expected_dict[k]), f"{k} not as expected!"
                else:
                    assert v == expected_dict[k], f"{k} not as expected!"

    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_continue(self, einstein_img, model):
        metamer = po.Metamer(einstein_img, model)
        metamer.synthesize(max_iter=3, store_progress=True)
        metamer.synthesize(max_iter=3, store_progress=True)

    @pytest.mark.parametrize("model", ["SPyr"], indirect=True)
    @pytest.mark.parametrize("coarse_to_fine", ["separate", "together"])
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    @pytest.mark.filterwarnings("ignore:Loss has converged:UserWarning")
    def test_coarse_to_fine(self, einstein_img, model, coarse_to_fine, tmp_path):
        metamer = po.MetamerCTF(einstein_img, model, coarse_to_fine=coarse_to_fine)
        metamer.synthesize(
            max_iter=5,
            stop_iters_to_check=1,
            change_scale_criterion=10,
            ctf_iters_to_check=1,
        )
        assert len(metamer.scales_finished) > 0, "Didn't actually switch scales!"

        metamer.save(tmp_path / "test_metamer_ctf.pt")
        metamer_copy = po.MetamerCTF(einstein_img, model, coarse_to_fine=coarse_to_fine)
        metamer_copy.load(tmp_path / "test_metamer_ctf.pt", map_location=DEVICE)
        # check the ctf-related attributes all saved correctly
        for k in [
            "coarse_to_fine",
            "scales",
            "scales_loss",
            "scales_timing",
            "scales_finished",
        ]:
            if not getattr(metamer, k) == (getattr(metamer_copy, k)):
                raise ValueError(
                    f"Something went wrong with saving and loading! {k} not the same"
                )
        # check we can resume
        metamer.synthesize(
            max_iter=5,
            stop_iters_to_check=1,
            change_scale_criterion=10,
            ctf_iters_to_check=1,
        )

    @pytest.mark.parametrize("model", ["frontend.OnOff.nograd.ctf"], indirect=True)
    @pytest.mark.parametrize(
        "optimizer",
        [
            "SGD",
            "SGD-args",
            "Adam",
            "Adam-args",
            None,
            "Scheduler-args",
            "Scheduler",
            "LBFGS",
            "LBFGS-args",
        ],
    )
    @pytest.mark.parametrize("coarse_to_fine", [True, False])
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_optimizer(self, curie_img, model, coarse_to_fine, optimizer):
        if coarse_to_fine:
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        optimizer = None
        scheduler = None
        optimizer_kwargs = None
        scheduler_kwargs = None
        check_optimizer = [torch.optim.Adam, {"eps": 1e-8, "lr": 0.01}]
        check_scheduler = None
        if optimizer == "Adam":
            optimizer = torch.optim.Adam
        elif optimizer == "Adam-args":
            optimizer = torch.optim.Adam
            optimizer_kwargs = {"eps": 1e-5}
            check_optimizer[1]["eps"] = 1e-5
        elif optimizer == "SGD":
            optimizer = torch.optim.SGD
            check_optimizer = [torch.optim.SGD, {"lr": 0.01}]
        elif optimizer == "SGD-args":
            optimizer = torch.optim.SGD
            optimizer_kwargs = {"lr": 1}
            check_optimizer = [torch.optim.SGD, {"lr": 1}]
        elif optimizer == "LBFGS":
            optimizer = torch.optim.LBFGS
            check_optimizer = [torch.optim.LBFGS, {"lr": 0.01}]
        elif optimizer == "LBFGS-args":
            optimizer = torch.optim.LBFGS
            optimizer_kwargs = {"lr": 1, "history_size": 10}
            check_optimizer = [torch.optim.LBFGS, {"lr": 1, "history_size": 10}]
        elif optimizer == "Scheduler":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
            check_scheduler = [
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                {"factor": 0.1},
            ]
        elif optimizer == "Scheduler-args":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
            scheduler_kwargs = {"factor": 1e-3}
            check_scheduler = [
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                {"factor": 1e-3},
            ]
        met.setup(
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_kwargs=optimizer_kwargs,
            scheduler_kwargs=scheduler_kwargs,
        )
        met.synthesize(max_iter=5)
        if not isinstance(met.optimizer, check_optimizer[0]):
            raise ValueError("Didn't properly set optimizer!")
        state_dict = met.optimizer.state_dict()["param_groups"][0]
        for k, v in check_optimizer[1].items():
            if state_dict[k] != v:
                raise ValueError(
                    "Didn't properly set optimizer kwargs! "
                    f"Expected {v} but got {state_dict[k]}!"
                )
        if check_scheduler is not None:
            if not isinstance(met.scheduler, check_scheduler[0]):
                raise ValueError("Didn't properly set scheduler!")
            state_dict = met.scheduler.state_dict()
            for k, v in check_scheduler[1].items():
                if met.scheduler.state_dict()[k] != v:
                    raise ValueError("Didn't properly set scheduler kwargs!")
        elif met.scheduler is not None:
            raise ValueError("Didn't set scheduler to None!")

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    @pytest.mark.parametrize(
        "model", ["naive.Identity", "PortillaSimoncelli"], indirect=True
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_map_location(self, curie_img, model, tmp_path):
        if hasattr(model, "scales"):
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        met.synthesize(max_iter=4, store_progress=True)
        met.save(tmp_path / "test_metamer_map_location.pt")
        # calling load with map_location effectively switches everything
        # over to that device
        model.to("cpu")
        if hasattr(model, "scales"):
            met_copy = po.MetamerCTF(curie_img.to("cpu"), model)
        else:
            met_copy = po.Metamer(curie_img.to("cpu"), model)
        # end up with slightly different outputs on gpu vs cpu
        met_copy.load(
            tmp_path / "test_metamer_map_location.pt",
            map_location="cpu",
            tensor_equality_atol=1e-6,
        )
        assert met_copy.metamer.device.type == "cpu"
        assert met_copy.image.device.type == "cpu"
        met_copy.synthesize(max_iter=4, store_progress=True)
        # reset model device for other tests
        model.to(DEVICE)

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    @pytest.mark.parametrize(
        "model", ["naive.Identity", "PortillaSimoncelli"], indirect=True
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_to_midsynth(self, curie_img, model, tmp_path):
        if hasattr(model, "scales"):
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        met.synthesize(max_iter=4, store_progress=2)
        assert met.metamer.device.type == "cuda"
        assert met.image.device.type == "cuda"
        met.to("cpu")
        assert met.optimizer.state[met.metamer]["exp_avg"].device.type == "cpu"
        # saving after .to("cpu") should leave no CUDA tensors in the checkpoint
        save_path = tmp_path / "cpu_after_to.pt"
        met.save(save_path)
        saved_state = torch.load(save_path)["_optimizer"][1]["state"][0]
        assert all(
            v.device.type == "cpu"
            for v in saved_state.values()
            if isinstance(v, torch.Tensor)
        )
        met.synthesize(max_iter=4, store_progress=2)
        assert met.metamer.device.type == "cpu"
        assert met.image.device.type == "cpu"
        assert (met.pixel_change_norm > 0).all()
        assert met.optimizer.state[met.metamer]["step"] == 8
        met.to("cuda")
        assert met.optimizer.state[met.metamer]["exp_avg"].device.type == "cuda"
        met.synthesize(max_iter=4, store_progress=2)
        assert met.metamer.device.type == "cuda"
        assert met.image.device.type == "cuda"
        assert (met.pixel_change_norm > 0).all()
        assert met.optimizer.state[met.metamer]["step"] == 12

    @pytest.mark.parametrize(
        "model",
        [
            "naive.Identity",
            "NonModule",
            "frontend.OnOff.nograd",
            "frontend.OnOff.nograd.ctf",
        ],
        indirect=True,
    )
    @pytest.mark.parametrize("to_type", ["dtype", "device"])
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    def test_to(self, curie_img, model, to_type):
        if hasattr(model, "scales"):
            met = po.MetamerCTF(curie_img, model)
        else:
            met = po.Metamer(curie_img, model)
        met.synthesize(max_iter=5)
        if to_type == "dtype":
            met.to(torch.float64)
            assert met.image.dtype == torch.float64
            assert met.metamer.dtype == torch.float64
            assert met.optimizer.state[met.metamer]["exp_avg"].dtype == torch.float64
        # can only run this one if we're on a device with CPU and GPU.
        elif to_type == "device" and DEVICE.type != "cpu":
            met.to("cpu")
            assert met.optimizer.state[met.metamer]["exp_avg"].device.type == "cpu"
        met.metamer - met.image
        met.synthesize(max_iter=5)
        assert (met.pixel_change_norm > 0).all()
        assert met.optimizer.state[met.metamer]["step"] == 10
        # reset so we don't mess up further tests
        if to_type == "dtype":
            met.to(torch.float32)
        elif to_type == "device" and DEVICE.type != "cpu":
            met.to(DEVICE)

    @pytest.mark.parametrize(
        "opt_cls, opt_kwargs",
        [
            (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}),
            (torch.optim.Adam, {"lr": 0.1, "amsgrad": True}),
            (
                torch.optim.LBFGS,
                {"lr": 0.5, "max_iter": 1, "line_search_fn": "strong_wolfe"},
            ),
        ],
    )
    def test_to_optimizer_continuation(self, opt_cls, opt_kwargs):
        if opt_cls is torch.optim.LBFGS:
            img = torch.zeros(1, 1, 4, 4, device=DEVICE)
            init = torch.linspace(0.1, 1.0, 16, device=DEVICE).reshape(1, 1, 4, 4)
            model = po.models.Gaussian(5).eval().to(DEVICE)
            po.remove_grad(model)
        else:
            img = torch.zeros(1, 1, 2, 2, device=DEVICE)
            init = torch.ones(1, 1, 2, 2, device=DEVICE)
            model = po.models.Identity().eval().to(DEVICE)
        met = po.Metamer(img, model, penalty_lambda=0)
        met.setup(init, optimizer=opt_cls, optimizer_kwargs=opt_kwargs)
        met.synthesize(1)
        met.to(torch.float64)
        assert met.optimizer.param_groups[0]["params"][0] is met.metamer
        met.synthesize(1)
        assert (met.pixel_change_norm > 0).all()
        state = met.optimizer.state[met.metamer]
        if opt_cls is torch.optim.SGD:
            # Closed-form momentum SGD on L(x) = mean(x^2), x0=1, lr=0.1, mu=0.9:
            # g1=0.5, b1=0.5, x1=0.95; g2=0.475, b2=0.925, x2=0.8575.
            torch.testing.assert_close(
                met.metamer, torch.full_like(met.metamer, 0.8575), atol=1e-6, rtol=0
            )
            assert state["momentum_buffer"].dtype == torch.float64
            torch.testing.assert_close(
                state["momentum_buffer"],
                torch.full_like(met.metamer, 0.925),
                atol=1e-6,
                rtol=0,
            )
        elif opt_cls is torch.optim.Adam:
            # Closed-form AMSGrad Adam (betas=(0.9, 0.999), eps=1e-8, lr=0.1).
            b1, b2, eps, lr = 0.9, 0.999, 1e-8, 0.1
            m1, v1 = (1 - b1) * 0.5, (1 - b2) * 0.25
            x1 = 1.0 - lr * (m1 / (1 - b1)) / ((v1 / (1 - b2)) ** 0.5 + eps)
            g2 = x1 / 2
            m2, v2 = b1 * m1 + (1 - b1) * g2, b2 * v1 + (1 - b2) * g2**2
            denom = (max(v1, v2) / (1 - b2**2)) ** 0.5 + eps
            x2 = x1 - lr * (m2 / (1 - b1**2)) / denom
            torch.testing.assert_close(
                met.metamer, torch.full_like(met.metamer, x2), atol=1e-6, rtol=0
            )
            assert state["step"] == 2
            assert state["step"].dtype == torch.float32
            assert state["exp_avg"].dtype == torch.float64
        else:
            assert met.optimizer._params[0] is met.metamer
            assert state["d"].dtype == torch.float64
            assert all(t.dtype == torch.float64 for t in state["old_dirs"])
            assert met.losses[-1] < met.losses[-2]

    def test_to_after_setup_and_load(self, tmp_path):
        img = torch.zeros(1, 1, 4, 4, device=DEVICE)
        init = torch.linspace(0.1, 0.9, 16, device=DEVICE).reshape(1, 1, 4, 4)
        model = po.models.Identity().eval().to(DEVICE)

        # setup() -> to(float64) -> synthesize() matches
        # to(float64) -> setup() -> synthesize()
        met = po.Metamer(img, model)
        met.setup(init)
        met.to(torch.float64)
        met.synthesize(3)

        met_ref = po.Metamer(img.to(torch.float64), model)
        met_ref.setup(init.to(torch.float64))
        met_ref.synthesize(3)
        assert (met.pixel_change_norm > 0).all()
        torch.testing.assert_close(met.metamer, met_ref.metamer)

        # load() -> to(float64) -> synthesize() updates saved state without warning
        met_f32 = po.Metamer(img, model)
        met_f32.setup(init)
        met_f32.synthesize(2)
        save_path = tmp_path / "met_f32.pt"
        met_f32.save(save_path)
        met_loaded = po.Metamer(img, model)
        met_loaded.load(save_path)
        met_loaded.to(torch.float64)
        met_loaded.synthesize(2)
        assert (met_loaded.pixel_change_norm > 0).all()
        assert met_loaded.optimizer.state[met_loaded.metamer]["step"] == 4
        assert (
            met_loaded.optimizer.state[met_loaded.metamer]["exp_avg"].dtype
            == torch.float64
        )

    @pytest.mark.parametrize(
        "sched_cls, sched_kwargs",
        [
            (torch.optim.lr_scheduler.StepLR, {"step_size": 2, "gamma": 0.5}),
            (
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                {"patience": 1, "factor": 0.5, "threshold": 1.0},
            ),
        ],
    )
    def test_to_scheduler(self, sched_cls, sched_kwargs):
        img = torch.zeros(1, 1, 4, 4, device=DEVICE)
        init = torch.full((1, 1, 4, 4), 0.5, device=DEVICE)
        model = po.models.Identity().eval().to(DEVICE)
        met = po.Metamer(img, model)
        met.setup(init, scheduler=sched_cls, scheduler_kwargs=sched_kwargs)
        met.synthesize(2)
        lr_before = met.optimizer.param_groups[0]["lr"]
        met.to(torch.float64)
        assert met.scheduler.optimizer is met.optimizer
        met.synthesize(3)
        assert (met.pixel_change_norm > 0).all()
        assert met.optimizer.param_groups[0]["lr"] < lr_before

    @pytest.mark.parametrize(
        "model",
        [
            "frontend.OnOff.nograd",
            "frontend.OnOff.nograd.ctf",
        ],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    @pytest.mark.parametrize("penalty_type", ["func", "Module"])
    def test_to_module_dtype(self, curie_img, model, penalty_type):
        gauss = po.models.Gaussian(31).eval().to(DEVICE)
        po.remove_grad(gauss)
        penalty_target = gauss(po.data.einstein().to(DEVICE))
        if penalty_type == "Module":

            class Penalty(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = gauss
                    self.register_buffer("penalty_target", penalty_target)

                def forward(self, x):
                    return po.loss.mse(self.model(x), self.penalty_target)

            penalty = Penalty()
            expectation = does_not_raise()
        elif penalty_type == "func":

            def penalty(x):
                return po.loss.mse(gauss(x), penalty_target)

            if DEVICE.type == "cuda":
                failure = r"Input type \(torch.cuda.DoubleTensor\)"
            elif DEVICE.type == "cpu":
                failure = r"expected scalar type Double but found Float"
            expectation = pytest.raises(RuntimeError, match=failure)
        if hasattr(model, "scales"):
            met = po.MetamerCTF(curie_img, model, penalty_function=penalty)
        else:
            met = po.Metamer(curie_img, model, penalty_function=penalty)
        met.synthesize(max_iter=5)
        met.to(torch.float64)
        assert met.image.dtype == torch.float64
        assert met.metamer.dtype == torch.float64
        met.metamer - met.image
        with expectation:
            met.synthesize(max_iter=5)
        met.to(torch.float32)

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    @pytest.mark.parametrize(
        "model",
        [
            "frontend.OnOff.nograd",
            "frontend.OnOff.nograd.ctf",
        ],
        indirect=True,
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning"
    )
    @pytest.mark.parametrize("penalty_type", ["func", "Module"])
    def test_to_module_device(self, curie_img, model, penalty_type):
        gauss = po.models.Gaussian(31).eval().to(DEVICE)
        po.remove_grad(gauss)
        penalty_target = gauss(po.data.einstein().to(DEVICE))
        if penalty_type == "Module":

            class Penalty(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = gauss
                    self.register_buffer("penalty_target", penalty_target)

                def forward(self, x):
                    return po.loss.mse(self.model(x), self.penalty_target)

            penalty = Penalty()
            expectation = does_not_raise()
        elif penalty_type == "func":

            def penalty(x):
                return po.loss.mse(gauss(x), penalty_target)

            failure = r"Input type \(torch.FloatTensor\)"
            expectation = pytest.raises(RuntimeError, match=failure)
        if hasattr(model, "scales"):
            met = po.MetamerCTF(curie_img, model, penalty_function=penalty)
        else:
            met = po.Metamer(curie_img, model, penalty_function=penalty)
        met.synthesize(max_iter=5)
        met.to("cpu")
        met.metamer - met.image
        with expectation:
            met.synthesize(max_iter=5)
        # reset so we don't mess up further tests
        met.to(DEVICE)

    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only makes sense to test on cuda")
    @pytest.mark.parametrize("loss", ["ps", "groupwise"])
    def test_to_loss_factory(self, loss):
        img = po.data.reptile_skin()
        model = po.models.PortillaSimoncelli(img.shape[-2:])
        if loss == "ps":
            loss = po.loss.portilla_simoncelli_loss_factory(model, img)
        elif loss == "groupwise":
            loss = po.loss.groupwise_relative_l2_norm_factory(model, img)
        met = po.Metamer(img, model, loss_function=loss)
        met.to(DEVICE)
        met.synthesize(5)

    # this determines whether we mix across channels or treat them separately,
    # both of which are supported
    @pytest.mark.parametrize("model", ["ColorModel", "naive.Identity"], indirect=True)
    def test_multichannel(self, model, color_img):
        met = po.Metamer(color_img, model)
        met.synthesize(max_iter=5)
        assert met.metamer.shape == color_img.shape, (
            "Metamer image should have the same shape as input!"
        )

    # this determines whether we mix across batches (e.g., a video model) or
    # treat them separately, both of which are supported
    @pytest.mark.parametrize("model", ["VideoModel", "naive.Identity"], indirect=True)
    def test_multibatch(self, model, einstein_img, curie_img):
        img = torch.cat([curie_img, einstein_img], dim=0)
        met = po.Metamer(img, model)
        met.synthesize(max_iter=5)
        assert met.metamer.shape == img.shape, (
            "Metamer image should have the same shape as input!"
        )

    # we assume that the target representation has no gradient attached, so
    # doublecheck that (validate_model should ensure this)
    @pytest.mark.parametrize("model", ["frontend.OnOff.nograd"], indirect=True)
    def test_rep_no_grad(self, model, einstein_img):
        met = po.Metamer(einstein_img, model)
        assert met.target_representation.grad is None, (
            "Target representation has a gradient attached, how?"
        )
        met.synthesize(max_iter=5)
        assert met.target_representation.grad is None, (
            "Target representation has a gradient attached, how?"
        )

    @pytest.mark.parametrize("model", ["frontend.OnOff.nograd"], indirect=True)
    def test_nan_loss(self, model, einstein_img):
        # clone to prevent NaN from showing up in other tests
        img = einstein_img.clone()
        met = po.Metamer(img, model)
        met.synthesize(max_iter=5)
        met.target_representation[..., 0, 0] = torch.nan
        with pytest.raises(ValueError, match="Found a NaN in loss during optimization"):
            met.synthesize(max_iter=1)

    @pytest.mark.parametrize("model", ["naive.Identity"], indirect=True)
    def test_change_precision_save_load(self, model, einstein_img, tmp_path):
        # Identity model doesn't change when you call .to() with a dtype
        # (unlike those models that have weights) so we use it here
        met = po.Metamer(einstein_img, model)
        met.synthesize(max_iter=5)
        met.to(torch.float64)
        assert met.metamer.dtype == torch.float64, "dtype incorrect!"
        met.save(tmp_path / "test_metamer_change_prec_save_load.pt")
        met_copy = po.Metamer(einstein_img.to(torch.float64), model)
        met_copy.load(tmp_path / "test_metamer_change_prec_save_load.pt")
        met_copy.synthesize(max_iter=5)
        assert met_copy.metamer.dtype == torch.float64, "dtype incorrect!"

    @pytest.mark.parametrize("model", ["naive.Identity"], indirect=True)
    def test_load_loss_change_warning(self, model, einstein_img, tmp_path):
        # in PR #381, we fix how we check metamer loss is checked for save/load. for
        # now, we support older versions and raise a warning. this test emulates that
        # difference
        met = po.Metamer(einstein_img, model)
        met.save(tmp_path / "test_metamer_load_loss_change.pt")
        loaded = torch.load(tmp_path / "test_metamer_load_loss_change.pt")
        loss_func = list(loaded["_loss_function"])
        loss_func[1] = ("_image", "_metamer")
        loaded["_loss_function"] = tuple(loss_func)
        torch.save(loaded, tmp_path / "test_metamer_load_loss_change.pt")
        met_copy = po.Metamer(einstein_img, model)
        with pytest.warns(
            FutureWarning, match="The saved object was saved with plenoptic 1.3.1"
        ):
            met_copy.load(tmp_path / "test_metamer_load_loss_change.pt")

    @pytest.mark.parametrize("model", ["naive.Identity"], indirect=True)
    @pytest.mark.parametrize("check_attr", ["_model", "_loss_function"])
    def test_load_check_change(self, model, check_attr, einstein_img, tmp_path):
        # this is an error triggered in the situation that the futurewarning in
        # test_load_loss_change_warning is a specific version of: the saved and
        # initialized objects want to check the output of model/loss in different ways
        met = po.Metamer(einstein_img, model)
        met.save(tmp_path / "test_metamer_load_loss_change.pt")
        loaded = torch.load(tmp_path / "test_metamer_load_loss_change.pt")
        attr = list(loaded[check_attr])
        if check_attr == "_loss_function":
            attr[1] = ("something_else", "bad")
        elif check_attr == "_model":
            attr[1] = "something_else"
        loaded[check_attr] = tuple(attr)
        torch.save(loaded, tmp_path / "test_metamer_load_loss_change.pt")
        met_copy = po.Metamer(einstein_img, model)
        check_attr = check_attr[1:] if check_attr.startswith("_") else check_attr
        msg = (
            "Initialized and saved objects use different inputs to check "
            f"identity of {check_attr}"
        )
        with pytest.raises(ValueError, match=msg):
            met_copy.load(tmp_path / "test_metamer_load_loss_change.pt")

    @pytest.mark.filterwarnings("ignore:Loss has converged:UserWarning")
    @pytest.mark.parametrize(
        "model", ["frontend.OnOff.nograd", "PortillaSimoncelli"], indirect=True
    )
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
        "ignore:input_tensor range is:UserWarning",
    )
    def test_stop_criterion(self, einstein_img, model):
        # checking that this hits the criterion and stops early, so set seed
        # for reproducibility
        po.set_seed(0)
        if hasattr(model, "scales"):
            met = po.MetamerCTF(einstein_img, model)
            synth_kwargs = {
                "change_scale_criterion": None,
                "ctf_iters_to_check": 2,
                "max_iter": 200,
            }
            stop_crit = 1e-1
        else:
            met = po.Metamer(einstein_img, model)
            synth_kwargs = {"max_iter": 35}
            stop_crit = 1e-5
        # takes different numbers of iter to converge on GPU and CPU
        met.synthesize(stop_criterion=stop_crit, stop_iters_to_check=5, **synth_kwargs)
        # losses[-1] corresponds to the *current* loss (of met.metamer), not the loss
        # from the most recent iteration. so losses[-2] is the loss of the last
        # synthesis iteration.
        assert abs(met.losses[-6] - met.losses[-2]) < stop_crit, (
            "Didn't stop when hit criterion!"
        )
        assert abs(met.losses[-7] - met.losses[-3]) > stop_crit, (
            "Stopped after hit criterion!"
        )

    @pytest.mark.parametrize("penalty_function", ["range", "custom"])
    @pytest.mark.parametrize(
        "model", ["frontend.LinearNonlinear.nograd"], indirect=True
    )
    def test_penalty_effect(self, einstein_img, penalty_function, model):
        """Stronger penalty_lambda should lead to lower value of penalty,
        if regularization is working properly."""
        if penalty_function == "range":
            penalty = po.regularize.penalize_range
        elif penalty_function == "custom":
            penalty = custom_penalty
        penalty_lambdas = [0.0, 0.5]
        output_penalty = []
        for pl in penalty_lambdas:
            met = po.Metamer(
                einstein_img,
                model,
                penalty_lambda=pl,
                penalty_function=penalty,
            )
            met.synthesize(max_iter=5)
            output_penalty.append(penalty(met.metamer.detach()).item())

        assert output_penalty[1] < output_penalty[0], (
            "Stronger penalty_lambda did not lead to lower penalty value!"
        )

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("optim", [torch.optim.Adam, torch.optim.LBFGS])
    def test_closure(self, seed, model, optim):
        # closure and objective_function separately compute the same thing, so test that
        # they're identical.
        po.set_seed(seed)
        shape = (1, 1, 100, 100)
        img = torch.rand(shape, device=DEVICE)
        for _ in range(5):
            met = po.Metamer(img, model)
            met.setup(torch.rand(shape, device=DEVICE), optimizer=optim)
            # This attribute is normally created in _optimizer_step before calling
            # _closure (and is needed for it to operate)
            met._penalty_tmp = []
            loss = met.objective_function()
            assert loss == met._closure()

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("model", ["PortillaSimoncelli"], indirect=True)
    def test_closure_ctf(self, seed, model):
        # closure and objective_function separately compute the same thing, so test that
        # they're identical.
        po.set_seed(seed)
        shape = (1, 1, 256, 256)
        img = torch.rand(shape, device=DEVICE)
        for _ in range(3):
            met = po.Metamer(img, model)
            met.setup(torch.rand(shape, device=DEVICE))
            # This attribute is normally created in _optimizer_step before calling
            # _closure (and is needed for it to operate)
            met._penalty_tmp = []
            loss = met.objective_function()
            assert loss == met._closure()

    def test_penalties_old_compatability(self, einstein_img_double):
        # test behavior when loading metamer saved before _penalties added: should be
        # able to load (with warning) and call get_progress
        model = po.models.Gaussian(30).eval()
        po.remove_grad(model)
        model = model.to(DEVICE).to(einstein_img_double.dtype)
        met = po.Metamer(einstein_img_double, model)
        txt1 = "The saved object was saved after penalty_function"
        txt2 = "You will need to call setup"
        old_met = po.data.fetch_data("example_metamer_gaussian-old.pt")
        with (
            pytest.warns(FutureWarning, match=txt1),
            pytest.warns(UserWarning, match=txt2),
        ):
            met.load(old_met, map_location=DEVICE)
        assert met.penalties.shape == met.losses.shape
        # because this one is computed on the fly, for current penalty
        prog = met.get_progress(-1)
        assert not torch.isnan(prog["penalties"])
        # because this is the cached one, which doesn't exist
        with pytest.warns(UserWarning, match="loss iteration and iteration for"):
            prog = met.get_progress(-2)
        assert torch.isnan(prog["penalties"])

    @pytest.mark.parametrize(
        "model",
        ["naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("attr", ["loss", "penalty", "model"])
    def test_load_same_names(
        self, gaussian_einstein_img_metamer_saved, einstein_img, model, attr
    ):
        # test that if we have a different object with same name and behavior, there's
        # no problem with loading:
        loss_func = po.loss.mse
        penalty = po.regularize.penalize_range
        if attr == "loss":

            def mse(*args, **kwargs):
                return po.metric.mse(*args, **kwargs)

            loss_func = mse
        elif attr == "penalty":

            def penalize_range(*args, **kwargs):
                return po.regularize.penalize_range(*args, **kwargs)

            penalty = penalize_range
        elif attr == "model":

            class Gaussian(po.models.Gaussian):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)

            model = Gaussian((31, 31)).to(DEVICE)
            po.remove_grad(model)
            model.eval()
        met = po.Metamer(einstein_img, model, loss_func, penalty)
        met.load(gaussian_einstein_img_metamer_saved)
        # basically, the following just ensures that the above does what I think it does
        if attr == "loss":
            assert met.loss_function != po.loss.mse
        else:
            assert met.loss_function == po.loss.mse
        if attr == "penalty":
            assert met.penalty_function != po.regularize.penalize_range
        else:
            assert met.penalty_function == po.regularize.penalize_range
        if attr == "model":
            assert met.model.__class__ != po.models.Gaussian
        else:
            assert met.model.__class__ == po.models.Gaussian

    @pytest.mark.parametrize(
        "model",
        ["naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("attr", ["loss_function", "penalty_function", "model"])
    def test_raise_on_checks_diff_name(
        self, gaussian_einstein_img_metamer_saved, einstein_img, model, attr
    ):
        # test that if we have a different object with different name and same behavior,
        # need to set raise_on_checks=False to load, and it only raises one warning,
        # about the name
        loss_func = po.loss.mse
        penalty = po.regularize.penalize_range
        if attr == "loss_function":

            def mse_wrong(*args, **kwargs):
                return po.metric.mse(*args, **kwargs)

            loss_func = mse_wrong
        elif attr == "penalty_function":

            def penalize_range_wrong(*args, **kwargs):
                return po.regularize.penalize_range(*args, **kwargs)

            penalty = penalize_range_wrong
        elif attr == "model":

            class GaussianWrong(po.models.Gaussian):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)

            model = GaussianWrong((31, 31)).to(DEVICE)
            po.remove_grad(model)
            model.eval()
        met = po.Metamer(einstein_img, model, loss_func, penalty)
        error_str = f"Saved and initialized {attr} have different names"
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved)
        met = po.Metamer(einstein_img, model, loss_func, penalty)
        with pytest.warns() as record:
            met.load(gaussian_einstein_img_metamer_saved, raise_on_checks=False)
            assert len(record) == 1
            assert record[0].message.args[0].startswith(error_str)

    @pytest.mark.parametrize(
        "model",
        ["naive.Gaussian.nograd"],
        indirect=True,
    )
    def test_raise_on_checks_new_attr(
        self, gaussian_einstein_img_metamer_saved, einstein_img, model
    ):
        # proxy for plenoptic changing API of metamer: test that creating a variant of
        # Metamer with a new attribute refuses load regularly, and loads with only that
        # warning if raise_on_checks=False
        class Metamer(po.Metamer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.new_attribute = True

        met = Metamer(einstein_img, model)
        error_str = "Saved object was a plenoptic.Metamer"
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved)
        with pytest.warns() as record:
            met.load(gaussian_einstein_img_metamer_saved, raise_on_checks=False)
            assert len(record) == 2
            assert record[0].message.args[0].startswith(error_str)
            assert (
                record[1]
                .message.args[0]
                .startswith("Initialized object has 1 attribute")
            )
        assert met.new_attribute is True

    @pytest.mark.parametrize(
        "model",
        ["frontend.OnOff.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("tensor_problem", ["shape", "value"])
    def test_raise_on_checks_different(
        self, gaussian_einstein_img_metamer_saved, einstein_img, model, tensor_problem
    ):
        # users *shouldn't* do the behavior shown here, but just to ensure I know what
        # happens in these cases: we're going to change all the initial arguments and
        # see that the load can happen anyway with raise_on_checks=False, and then
        # assert whether the attribute came from the saved or initialized object. we
        # have to test the dtype, shape, value individually, the others can be tested at
        # once.
        if tensor_problem == "shape":
            image = einstein_img[..., :100, :100]
        elif tensor_problem == "value":
            image = torch.rand_like(einstein_img)

        def penalty(*args):
            return po.regularize.penalize_range(*args, (0.5, 1))

        met = po.Metamer(image, model, po.loss.l2_norm, penalty, 1)
        with pytest.warns() as record:
            met.load(gaussian_einstein_img_metamer_saved, raise_on_checks=False)
            assert len(record) == 8
            errors = [
                ("attribute image", tensor_problem),
                ("penalty_lambda", False),
                ("loss_function output", "values"),
                ("penalty_function output", "values"),
                ("model output", "shape"),
                ("loss_function", "names"),
                ("penalty_function", "names"),
                ("model", "names"),
            ]
            for rec, (attr, err) in zip(record, errors):
                if not err:
                    assert rec.message.args[0].startswith(
                        f"Saved and initialized {attr} are different"
                    )
                else:
                    assert rec.message.args[0].startswith(
                        f"Saved and initialized {attr} have different {err}"
                    )
        # image and penalty_lambda, the non-callables, are set to the saved values
        assert torch.equal(met.image, einstein_img)
        assert met.penalty_lambda == 0.1
        # all the callables are set to the initialized values
        assert met.loss_function == po.loss.l2_norm
        assert met.penalty_function == penalty
        assert met.model.__class__ == po.models.OnOff

    @pytest.mark.parametrize(
        "model",
        ["naive.Gaussian.nograd"],
        indirect=True,
    )
    def test_raise_on_checks_dtype_error(
        self, gaussian_einstein_img_metamer_saved, einstein_img_double, model
    ):
        # dtype and device issues will still raise errors, even if raise_on_checks,
        # because things are weird else: model should only operate on a single
        # dtype/device, so why expect it to operate on different versions in
        # initialization and load? also, there are better ways to fix this issue: the to
        # method / map_location arg.
        model = copy.deepcopy(model).to(torch.float64)
        met = po.Metamer(einstein_img_double, model)
        error_str = "Saved and initialized attribute image have different dtype"
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved)
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved, raise_on_checks=False)

    @pytest.mark.parametrize(
        "model",
        ["naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.skipif(DEVICE.type == "cpu", reason="Only do this on cuda")
    def test_raise_on_checks_device_error(
        self, gaussian_einstein_img_metamer_saved, einstein_img, model
    ):
        # dtype and device issues will still raise errors, even if raise_on_checks,
        # because things are weird else: model should only operate on a single
        # dtype/device, so why expect it to operate on different versions in
        # initialization and load? also, there are better ways to fix this issue: the to
        # method / map_location arg.
        model = copy.deepcopy(model).to("cpu")
        met = po.Metamer(einstein_img.to("cpu"), model)
        error_str = "Saved and initialized attribute image have different device"
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved)
        with pytest.raises(ValueError, match=error_str):
            met.load(gaussian_einstein_img_metamer_saved, raise_on_checks=False)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("optim", [torch.optim.Adam, torch.optim.LBFGS])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_metamer_stored_value(self, optim, model, seed, dtype):
        # Test that the losses and penalty we store matches the ones we can compute from
        # the saved_metamer
        po.set_seed(seed)
        model.to(dtype)
        img = torch.rand((1, 1, 32, 32), device=DEVICE, dtype=dtype)
        # need to make sure penalty value is large enough that we find issues with the
        # below
        met = po.Metamer(
            img,
            model,
            penalty_function=lambda x: po.regularize.penalize_range(x, (-1, -0.5)),
        )
        met.setup(optimizer=optim)
        met.synthesize(10, store_progress=True)
        saved_met = met.saved_metamer.to(DEVICE)
        posthoc_loss = torch.func.vmap(met.objective_function)(saved_met)
        torch.testing.assert_close(posthoc_loss, met.losses.to(DEVICE))
        posthoc_penalty = torch.func.vmap(met.penalty_function)(saved_met)
        torch.testing.assert_close(posthoc_penalty, met.penalties.to(DEVICE))
        model.to(torch.float32)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize(
        "model",
        ["frontend.LinearNonlinear.nograd", "naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("optim", [torch.optim.Adam, torch.optim.LBFGS])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_metamer_loss_value(self, optim, model, seed, dtype):
        # we don't store the "metamer loss" (i.e., loss_func(model(target_img) -
        # model(metamer_img))) directly, but we tell people they can reconstruct it, so
        # let's test that's right
        po.set_seed(seed)
        model.to(dtype)
        img = torch.rand((1, 1, 32, 32), device=DEVICE, dtype=dtype)
        # need to make sure penalty value is large enough that we could find issues with
        # the below checks
        met = po.Metamer(
            img,
            model,
            penalty_function=lambda x: po.regularize.penalize_range(x, (-1, -0.5)),
        )
        met.setup(optimizer=optim)
        met.synthesize(10, store_progress=True)
        met_loss = met.losses - met.penalty_lambda * met.penalties
        saved_rep = torch.func.vmap(model.forward)(met.saved_metamer.to(DEVICE))
        model_loss = torch.func.vmap(met.loss_function, (0, None))(
            saved_rep, met.target_representation
        )
        torch.testing.assert_close(met_loss.to(DEVICE), model_loss)
        model.to(torch.float32)

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli", "naive.Gaussian.nograd"],
        indirect=True,
    )
    @pytest.mark.parametrize("func_type", [None, "lambda", "partial", "local_def"])
    def test_repr(self, einstein_img, model, func_type):
        kwargs = {}
        loss_str = "mse"
        penalty_str = "penalize_range"
        if func_type == "lambda":
            kwargs["loss_function"] = lambda *args: po.loss.mse(*args)
            loss_str = "<lambda>"
        elif func_type == "partial":
            kwargs["penalty_function"] = functools.partial(
                po.regularize.penalize_range, allowed_range=(0.5, 1)
            )
            penalty_str = (
                r"functools.partial\(<function penalize_range at [0-9a-z]+?"
                r">, allowed_range=\(0.5, 1\)\)"
            )
        elif func_type == "local_def":

            def loss(*args):
                return po.loss.mse(*args)

            kwargs["loss_function"] = loss
            loss_str = "loss"
        if isinstance(model, po.models.PortillaSimoncelli):
            model_str = (
                r"PortillaSimoncelli\(\n    \(_pyr\): SteerablePyramidFreq\(\)\n  \)"
            )
            if func_type is None:
                # Note this behavior! the loss string is "loss" (the name of the
                # function returned by portilla_simoncelli_loss_factory), not ps_loss
                # (the name assigned here)
                ps_loss = po.loss.portilla_simoncelli_loss_factory(model, einstein_img)
                kwargs["loss_function"] = ps_loss
                loss_str = r"PortillaSimoncelliLoss\(\)"
        elif isinstance(model, po.models.Gaussian):
            model_str = r"Gaussian\(\)"
        met = po.Metamer(einstein_img, model, **kwargs)
        expected_str = (
            r"Metamer\(\n  image = torch.Size\(\[1, 1, 256, 256\]\) "
            rf"\(torch.float32\),\n  model = {model_str},\n  "
            rf"loss_function = {loss_str},\n  penalty_function = "
            rf"{penalty_str},\n  penalty_lambda = 0.1,\n\)"
        )
        assert repr(met) == str(met)
        assert re.match(expected_str, repr(met))
        # synthesize doesn't change repr
        met.synthesize(2)
        assert repr(met) == str(met)
        assert re.match(expected_str, repr(met))

    @pytest.mark.parametrize(
        "model",
        ["PortillaSimoncelli"],
        indirect=True,
    )
    @pytest.mark.parametrize("ctf", ["together", "separate"])
    @pytest.mark.filterwarnings(
        "ignore:Validating whether model can work with coarse-to-fine:UserWarning",
    )
    def test_repr_metamerctf(self, einstein_img, model, ctf):
        met = po.MetamerCTF(einstein_img, model, coarse_to_fine=ctf)
        model_str = (
            r"PortillaSimoncelli\(\n    \(_pyr\): SteerablePyramidFreq\(\)\n  \)"
        )
        expected_str = (
            r"MetamerCTF\(\n  image = torch.Size\(\[1, 1, 256, 256\]\) "
            rf"\(torch.float32\),\n  model = {model_str},\n  "
            r"loss_function = mse,\n  penalty_function = "
            r"penalize_range,\n  penalty_lambda = 0.1,\n  "
            rf"coarse_to_fine = '{ctf}',\n\)"
        )
        assert repr(met) == str(met)
        assert re.match(expected_str, repr(met))
        # synthesize doesn't change repr
        met.synthesize(2)
        assert repr(met) == str(met)
        assert re.match(expected_str, repr(met))
