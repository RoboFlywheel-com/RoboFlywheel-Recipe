"""Unified operator Stage contracts and minimal built-in demo implementations."""

from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    decode_operator_file,
    encode_operator_file,
)
from recipe.govern.stages.operators.action_trajectory_quality import ActionTrajectoryQualityOperator
from recipe.govern.stages.operators.derivation import DerivationOperator, DerivationTask
from recipe.govern.stages.operators.dynhamer_hand_pose import DynHamerHandPoseOperator
from recipe.govern.stages.operators.episode_format_validation import EpisodeFormatValidationOperator
from recipe.govern.stages.operators.episode_tagging import EpisodeTaggingOperator
from recipe.govern.stages.operators.fk_consistency_validate import FKConsistencyValidateOperator
from recipe.govern.stages.operators.hand_bbox import HandBBoxOperator
from recipe.govern.stages.operators.keyframe_detection import VideoKeyframeDetectionOperator
from recipe.govern.stages.operators.mano_sgslerp import ManoSGSlerpOperator
from recipe.govern.stages.operators.mano_visualization import ManoVisualizationOperator
from recipe.govern.stages.operators.opensearch_embedding_similarity import (
    OpenSearchEmbeddingSimilarityOperator,
)
from recipe.govern.stages.operators.pose_representation_conversion import (
    PoseRepresentationConversionOperator,
)
from recipe.govern.stages.operators.subtask_annotation import SubtaskAnnotationOperator
from recipe.govern.stages.operators.track4world_trace import Track4WorldTraceOperator
from recipe.govern.stages.operators.video_caption import VideoCaptionOperator
from recipe.govern.stages.operators.video_embedding import VideoEmbeddingOperator
from recipe.govern.stages.operators.video_quality import VideoQualityOperator
from recipe.govern.stages.operators.video_undistortion import VideoUndistortionOperator
from recipe.govern.stages.operators.vipe_camera_pose import VipeCameraPoseOperator

__all__ = [
    "DerivationOperator",
    "DerivationTask",
    "FKConsistencyValidateOperator",
    "ActionTrajectoryQualityOperator",
    "EpisodeFormatValidationOperator",
    "EpisodeTaggingOperator",
    "DynHamerHandPoseOperator",
    "HandBBoxOperator",
    "ManoSGSlerpOperator",
    "ManoVisualizationOperator",
    "Operator",
    "OperatorProperties",
    "OpenSearchEmbeddingSimilarityOperator",
    "decode_operator_file",
    "encode_operator_file",
    "PoseRepresentationConversionOperator",
    "SubtaskAnnotationOperator",
    "Track4WorldTraceOperator",
    "VideoEmbeddingOperator",
    "VideoUndistortionOperator",
    "VideoKeyframeDetectionOperator",
    "VideoCaptionOperator",
    "VideoQualityOperator",
    "VipeCameraPoseOperator",
]
