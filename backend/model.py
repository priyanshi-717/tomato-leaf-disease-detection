
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import base64

from io import BytesIO
from PIL import Image
from torchvision import models, transforms


class TomatoDiseaseModel:

    def __init__(self, model_path, mapping_path, config_path):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        with open(mapping_path, "r") as f:
            mapping = json.load(f)

        self.class_names = [
            mapping[str(i)] for i in range(len(mapping))
        ]

        with open(config_path, "r") as f:
            config = json.load(f)

        self.transform = transforms.Compose([
            transforms.Resize(
                (config["image_size"], config["image_size"])
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=config["mean"],
                std=config["std"]
            )
        ])

        self.model = models.resnet50(weights=None)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(self.class_names)
        )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully!")
        print("Device:", self.device)
        print("Number of classes:", len(self.class_names))

    def predict_with_gradcam(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        # Store activations and their gradients.
        activations = {}
        gradients = {}

        def forward_hook(module, inputs, output):
            activations["value"] = output

            output.register_hook(
                lambda grad: gradients.update({"value": grad})
            )

        handle = self.model.layer4.register_forward_hook(
            forward_hook
        )

        try:
            self.model.zero_grad(set_to_none=True)

            with torch.enable_grad():

                logits = self.model(tensor)

                probabilities = torch.softmax(logits, dim=1)

                predicted_index = logits.argmax(dim=1).item()

                score = logits[0, predicted_index]
                score.backward()

            # Top 3 predictions.
            top_probs, top_indices = torch.topk(
                probabilities.detach(),
                k=3,
                dim=1
            )

            predictions = []

            for probability, index in zip(
                top_probs[0], top_indices[0]
            ):
                predictions.append({
                    "disease": self.class_names[index.item()],
                    "confidence": round(
                        probability.item() * 100, 2
                    )
                })

            # Grad-CAM calculation.
            feature_maps = activations["value"].detach()
            grads = gradients["value"].detach()

            weights = grads.mean(dim=(2, 3), keepdim=True)

            cam = torch.relu(
                (weights * feature_maps).sum(dim=1, keepdim=True)
            )

            cam = F.interpolate(
                cam,
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False
            )

            cam = cam[0, 0].cpu().numpy()

            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)

            # Convert normalized CAM into a colored heatmap.
            red = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
            green = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
            blue = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)

            heatmap_array = np.stack(
                [red, green, blue], axis=2
            )

            heatmap_array = (
                heatmap_array * 255
            ).astype(np.uint8)

            heatmap = Image.fromarray(heatmap_array)

            overlay = Image.blend(
                image,
                heatmap,
                alpha=0.4
            )

            # Encode overlay as Base64 PNG.
            buffer = BytesIO()
            overlay.save(buffer, format="PNG")

            gradcam_base64 = base64.b64encode(
                buffer.getvalue()
            ).decode("utf-8")

            return {
                "predictions": predictions,
                "gradcam_base64": gradcam_base64
            }

        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
