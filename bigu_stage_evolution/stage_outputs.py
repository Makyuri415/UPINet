import torch


def normalize_stage_output(points, expected_points, stage_name, model_file):
    if not torch.is_tensor(points):
        raise TypeError(
            f"{model_file} {stage_name}: expected a torch.Tensor with shape "
            f"[B, {expected_points}, 3], got {type(points).__name__}"
        )
    actual_shape = tuple(points.shape)
    expected_shape = f"[B, {expected_points}, 3]"
    if points.dim() != 3:
        raise ValueError(
            f"{model_file} {stage_name}: expected shape {expected_shape}, "
            f"got {actual_shape}"
        )
    if points.shape[-1] == 3:
        normalized = points
    elif points.shape[1] == 3:
        normalized = points.transpose(1, 2).contiguous()
    else:
        raise ValueError(
            f"{model_file} {stage_name}: expected shape {expected_shape}, "
            f"got {actual_shape}; coordinate dimension must be 3"
        )
    if normalized.shape[1] != expected_points or normalized.shape[2] != 3:
        raise ValueError(
            f"{model_file} {stage_name}: expected shape {expected_shape}, "
            f"got {actual_shape}"
        )
    if torch.isnan(normalized).any():
        raise ValueError(
            f"{model_file} {stage_name}: expected shape {expected_shape}, "
            f"got {actual_shape}; tensor contains NaN"
        )
    if torch.isinf(normalized).any():
        raise ValueError(
            f"{model_file} {stage_name}: expected shape {expected_shape}, "
            f"got {actual_shape}; tensor contains Inf"
        )
    return normalized.contiguous()


def make_stage_outputs(coarse, stage1, final, model_file):
    return {
        "coarse": normalize_stage_output(coarse, 512, "coarse", model_file),
        "stage1": normalize_stage_output(stage1, 1024, "stage1", model_file),
        "final": normalize_stage_output(final, 2048, "final", model_file),
    }
