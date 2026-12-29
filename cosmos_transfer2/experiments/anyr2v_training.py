# SPDX-License-Identifier: Apache-2.0
"""Train the shared model on paired clips from the explicit training partition."""
import copy
import os
from hydra.core.config_store import ConfigStore
from cosmos_transfer2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_transfer2._src.imaginaire.lazy_config import PLACEHOLDER
from cosmos_transfer2._src.imaginaire.utils.callback import LowPrecisionCallback
from cosmos_transfer2._src.predict2.callbacks.grad_clip import GradClip
from cosmos_transfer2.experiments.anyr2v import MODEL_RECIPE
from anyr2v.training import training_loader
from anyr2v.train_callbacks import StartEMA, TrainingProgress

store = ConfigStore.instance()
store.store(
    group="data_train",
    package="dataloader_train",
    name="anyr2v_pairs",
    node=L(training_loader)(index=os.environ.get("ANYR2V_TRAIN_INDEX", "")),
)
recipe = copy.deepcopy(MODEL_RECIPE)
store.store(
    group="callbacks",
    package="trainer.callbacks",
    name="anyr2v_train_core",
    node=dict(
        start_ema=L(StartEMA)(),
        low_prec=L(LowPrecisionCallback)(config=PLACEHOLDER, trainer=PLACEHOLDER, update_iter=1),
        grad_clip=L(GradClip)(clip_norm=0.1),
        progress=L(TrainingProgress)(),
    ),
)
recipe["defaults"].insert(0, {"override /callbacks": "anyr2v_train_core"})
recipe["defaults"].insert(0, {"override /data_train": "anyr2v_pairs"})
recipe.update(
    job=dict(project="anyr2v", group="training", name="fit", wandb_mode="disabled"),
    dataloader_val=None,
    checkpoint=dict(
        load_path=os.environ.get("ANYR2V_INIT_CHECKPOINT"),
        load_training_state=False,
        strict_resume=False,
        save_iter=200,
        load_from_object_store=dict(enabled=False),
        save_to_object_store=dict(enabled=False),
    ),
    optimizer=dict(lr=3e-5, weight_decay=1e-3, betas=[0.9, 0.999]),
    scheduler=dict(f_max=[1.0], f_min=[0.33], warm_up_steps=[100], cycle_lengths=[8000]),
    trainer=dict(
        max_iter=8000,
        grad_accum_iter=4,
        logging_iter=50,
        run_validation=False,
    ),
)
store.store(group="experiment", package="_global_", name="anyr2v_training", node=recipe)
