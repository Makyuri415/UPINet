import os

import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA


DEFAULT_FEATURE_DIR = "/data/student/daihaotian/feature_vis"


def visualize_feature_map_pca(feat, name, vis_id=0, save_dir=DEFAULT_FEATURE_DIR):
    feat = feat.detach().cpu()
    batch_size, channels, height, width = feat.shape
    os.makedirs(save_dir, exist_ok=True)

    for batch_idx in range(batch_size):
        feature = feat[batch_idx]
        feature = feature.view(channels, -1).permute(1, 0)

        pca = PCA(n_components=3)
        image = pca.fit_transform(feature).reshape(height, width, 3)

        for channel_idx in range(3):
            low = np.percentile(image[:, :, channel_idx], 1)
            high = np.percentile(image[:, :, channel_idx], 99)
            image[:, :, channel_idx] = np.clip(
                (image[:, :, channel_idx] - low) / (high - low + 1e-6),
                0,
                1,
            )

        image = np.power(image, 0.75)
        mean = image.mean(axis=2, keepdims=True)
        image = np.clip(mean + 1.25 * (image - mean), 0, 1)

        plt.imshow(image)
        plt.axis("off")
        plt.title(f"{name}_b{batch_idx}")
        save_path = os.path.join(save_dir, f"{vis_id}_{name}_b{batch_idx}.png")
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        plt.close()


class FeatureMapPCARecorder:
    def __init__(
        self,
        model,
        module_names=("layer1", "layer2", "layer3", "up3", "up2"),
        save_dir=DEFAULT_FEATURE_DIR,
        vis_id=0,
    ):
        self.model = model
        self.module_names = module_names
        self.save_dir = save_dir
        self.vis_id = vis_id
        self.handles = []

    def __enter__(self):
        modules = dict(self.model.named_modules())
        for name in self.module_names:
            if name not in modules:
                raise ValueError(f"Unknown module name: {name}")
            handle = modules[name].register_forward_hook(self._make_hook(name))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _make_hook(self, name):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor) and output.dim() == 4:
                visualize_feature_map_pca(output, name, self.vis_id, self.save_dir)

        return hook
