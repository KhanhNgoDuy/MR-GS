import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, mlp_W=64, mlp_D=3, N_a=24, N_light=1, projection_dim=None, ambient_sh_degree=0, encoder_pool="avg", spatial_thumb=True, spatial_grid=4):
        """
        Predicts N_light directional lights per input:
        - 3D unit vector for direction (via one output layer)
        - RGB unit vector for chromaticity (via second output layer)
        - Scalar intensity (via third output layer)
        """
        super().__init__()

        self.D = mlp_D - 1
        self.W = mlp_W
        self.N_a = N_a
        self.N_light = N_light
        self.inputs_dim = self.N_a
        self.projection_dim = projection_dim
        assert projection_dim is not None, "projection_dim is required"
        
        self.encoder_pool = encoder_pool
        if encoder_pool == "spatial":
            # input: VGG relu5-1 map [N_a, 16, 16] concatenated with a 16x16 RGB thumbnail of the image ->
            # 1x1 conv, pooled to a 4x4 grid (where the image is bright / dark), then flatten
            # spatial_thumb: append the RGB thumbnail (3 channels); spatial_grid: size of the pooled layout grid (default 4x4)
            self.projection = nn.Sequential(
                nn.Conv2d(self.N_a + (3 if spatial_thumb else 0), 32, 1), nn.ReLU(True),
                nn.AdaptiveAvgPool2d((spatial_grid, spatial_grid)),
                nn.Flatten(),
                nn.Linear(32 * spatial_grid * spatial_grid, projection_dim), nn.ReLU(True))
        else:
            self.projection = nn.Sequential(
                nn.Linear(self.inputs_dim, projection_dim),
                nn.ReLU(True)
            )

        # Encoding layers
        for i in range(self.D):
            # if i == 0:
            #     layer = nn.Linear(self.inputs_dim, self.W)
            # else:
            #     layer = nn.Linear(self.W, self.W)
            if i == 0 and self.projection_dim != self.W:
                layer = nn.Linear(self.projection_dim, self.W)
            else:
                layer = nn.Linear(self.W, self.W)
            layer = nn.Sequential(layer, nn.ReLU(True))
            setattr(self, f"encoding_{i+1}", layer)

        # Separate output heads
        self.decoder_dir = nn.Linear(self.W, 3 * self.N_light)
        self.decoder_color = nn.Linear(self.W, 3 * self.N_light)
        self.decoder_ambient = nn.Linear(self.W, 3)
        self.decoder_intensity = nn.Linear(self.W, self.N_light)

        # SH ambient (ambient_sh_degree > 0): extra head for the non-constant SH coefficients.
        # decoder_ambient above stays the constant (DC) term, so degree 0 is exactly the original model.
        # Zero-initialised, so training starts from a constant ambient light.
        self.ambient_sh_degree = ambient_sh_degree
        self.n_ambient_sh = (ambient_sh_degree + 1) ** 2
        if ambient_sh_degree > 0:
            self.decoder_ambient_sh = nn.Linear(self.W, 3 * (self.n_ambient_sh - 1))
            nn.init.zeros_(self.decoder_ambient_sh.weight)
            nn.init.zeros_(self.decoder_ambient_sh.bias)

    def forward(self, x, return_feats=False):
        x_proj = self.projection(x)
        x_in = x_proj
        for i in range(self.D):
            x_in = getattr(self, f"encoding_{i+1}")(x_in)

        if return_feats:
            return x_in

        # Predict raw values
        dir_output = self.decoder_dir(x_in)           # [3 * N_light]
        color_output = self.decoder_color(x_in)       # [3 * N_light]
        ambient_output = self.decoder_ambient(x_in)       # [3]
        intensity_output = self.decoder_intensity(x_in)  # [N_light]

        # Reshape
        direction = dir_output.view(self.N_light, 3)
        color = color_output.view(self.N_light, 3)
        ambient = ambient_output.view(1, 3)
        intensity = intensity_output.view(self.N_light, 1)  # [N_light, 1]

        # Process
        direction = F.normalize(direction, dim=-1)                     # Unit direction
        color = F.normalize(F.relu(color), dim=-1)                     # Unit RGB hue
        ambient = F.sigmoid(ambient)                     # Unit RGB huez
        # print(f"[MLP] Ambient: {ambient}")
        intensity = F.softplus(intensity)                              # Positive scalar

        # Final light color = chromaticity × intensity
        light_rgb = color * intensity  # [N_light, 3]

        if self.ambient_sh_degree > 0:
            # ambient becomes SH coefficients [(L+1)^2, 3]: row 0 = constant term (as before), rows 1.. = higher orders
            ambient_sh = self.decoder_ambient_sh(x_in).view(self.n_ambient_sh - 1, 3)
            ambient = torch.cat([ambient, ambient_sh], dim=0)

        return direction, light_rgb, intensity.squeeze(-1), ambient
