# SPDX-License-Identifier: Apache-2.0
"""Model settings for the released AnyR2V EMA checkpoint."""
import copy
import os
from hydra.core.config_store import ConfigStore
from cosmos_transfer2._src.imaginaire.lazy_config import LazyCall as L, LazyDict
from cosmos_transfer2._src.predict2.conditioner import ReMapkey
from cosmos_transfer2._src.predict2.text_encoders.text_encoder import EmbeddingConcatStrategy
from cosmos_transfer2._src.transfer2_multiview.configs.vid2vid_transfer.defaults.conditioner import (
    MultiViewControlVideo2WorldConditioner,
    _SHARED_CONFIG_AV,
)

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "8"))

_CUSTOM_MULTI_CONTROL_CONFIG = copy.deepcopy(_SHARED_CONFIG_AV)
_CUSTOM_MULTI_CONTROL_CONFIG["control_input_blur"] = L(ReMapkey)(
    input_key="control_input_blur", output_key="control_input_blur", dropout_rate=0.0, dtype=None
)
_CUSTOM_MULTI_CONTROL_CONFIG["control_input_depth"] = L(ReMapkey)(
    input_key="control_input_depth", output_key="control_input_depth", dropout_rate=0.0, dtype=None
)
_CUSTOM_MULTI_CONTROL_CONFIG["view_indices_B_T"] = L(ReMapkey)(
    input_key="latent_view_indices_B_T", output_key="view_indices_B_T", dropout_rate=0.0, dtype=None
)
_CUSTOM_MULTI_CONTROL_CONFIG["ref_cam_view_idx_sample_position"] = L(ReMapkey)(
    input_key="ref_cam_view_idx_sample_position",
    output_key="ref_cam_view_idx_sample_position",
    dropout_rate=0.0,
    dtype=None,
)
CustomMultiControlConditioner: LazyDict = L(MultiViewControlVideo2WorldConditioner)(
    **_CUSTOM_MULTI_CONTROL_CONFIG
)

_cs = ConfigStore.instance()
_cs.store(
    group="conditioner",
    package="model.config.conditioner",
    name="anyr2v_conditioner",
    node=CustomMultiControlConditioner,
)
MODEL_RECIPE = dict(
    defaults=[
        {"override /model": "fsdp_rectified_flow_multiview_control"},
        {"override /net": "cosmos_v1_2B_multiview_control"},
        {"override /conditioner": "anyr2v_conditioner"},
        {"override /ckpt_type": "dcp"},
        {"override /tokenizer": "wan2pt1_tokenizer"},
        "_self_",
    ],
    job=dict(project="anyr2v", group="inference", name="demo"),
    trainer=dict(callbacks={}, run_validation=False),
    model_parallel=dict(context_parallel_size=WORLD_SIZE),
    model=dict(
        config=dict(
            hint_keys="hdmap_blur_depth",
            min_num_conditional_frames_per_view=0,
            max_num_conditional_frames_per_view=0,
            condition_locations=["first_random_n"],
            train_sample_views_range=[7, 7],
            conditional_frames_probs={0: 1.0},
            state_t=8,
            online_text_embeddings_as_dict=False,
            fsdp_shard_size=WORLD_SIZE,
            resolution="720p",
            shift=5,
            use_dynamic_shift=False,
            train_time_weight="uniform",
            train_time_distribution="logitnormal",
            base_load_from=None,
            net=dict(
                timestep_scale=0.001,
                use_wan_fp32_strategy=True,
                concat_view_embedding=True,
                view_condition_dim=7,
                state_t=8,
                n_cameras_emb=7,
                vace_has_mask=False,
                use_input_hint_block=True,
                condition_strategy="spaced",
                vace_block_every_n=7,
                rope_enable_fps_modulation=False,
                rope_h_extrapolation_ratio=3.0,
                rope_w_extrapolation_ratio=3.0,
                rope_t_extrapolation_ratio=8.0 / 24.0,
                use_crossattn_projection=True,
                crossattn_proj_in_channels=100352,
                crossattn_emb_channels=1024,
                sac_config=dict(mode="predict2_2b_720_aggressive"),
            ),
            conditioner=dict(
                use_video_condition=dict(dropout_rate=0.0),
                text=dict(dropout_rate=0.2, use_empty_string=False),
            ),
            tokenizer=dict(temporal_window=16),
            text_encoder_class="reason1p1_7B",
            text_encoder_config=dict(
                embedding_concat_strategy=str(EmbeddingConcatStrategy.FULL_CONCAT),
                compute_online=True,
            ),
        )
    ),
)

_cs.store(group="experiment", package="_global_", name="anyr2v_inference", node=MODEL_RECIPE)
