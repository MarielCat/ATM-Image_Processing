import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialTransformer3D(nn.Module):
    """Deforma un volumen 3D (imagen o máscara) usando un campo de desplazamiento phi."""
    def __init__(self, size):
        super().__init__()
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors, indexing="ij")
        grid = torch.stack(grids).unsqueeze(0).float()  # (1, 3, D, H, W)
        self.register_buffer("grid", grid)

    def forward(self, src, flow, mode="bilinear"):
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # Normalizar coordenadas al rango [-1, 1] que exige grid_sample de PyTorch
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # Reordenar ejes de (B, 3, D, H, W) a (B, D, H, W, 3) y (X, Y, Z)
        new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return F.grid_sample(src, new_locs, align_corners=True, mode=mode)


class VecInt3D(nn.Module):
    """Integración temporal (Scaling & Squaring) para garantizar campo diffeomórfico."""
    def __init__(self, inshape, nsteps=3):
        super().__init__()
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer3D(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))


class VxmDense3D(nn.Module):
    """Arquitectura VoxelMorph 3D ligera en PyTorch puro."""
    def __init__(self, inshape=(64, 64, 64), int_steps=3):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock3D(2, 8, stride=1)
        self.enc2 = ConvBlock3D(8, 16, stride=2)
        self.enc3 = ConvBlock3D(16, 16, stride=2)
        self.enc4 = ConvBlock3D(16, 16, stride=2)

        # Decoder con skip connections
        self.dec3 = ConvBlock3D(16 + 16, 16)
        self.dec2 = ConvBlock3D(16 + 16, 16)
        self.dec1 = ConvBlock3D(16 + 8, 8)

        # Capa de predicción del campo de velocidad/desplazamiento (3 canales: dz, dy, dx)
        self.flow = nn.Conv3d(8, 3, kernel_size=3, padding=1)
        # Inicializar pesos cercanos a cero para empezar desde la transformación identidad
        nn.init.normal_(self.flow.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.flow.bias)

        self.integrate = VecInt3D(inshape, nsteps=int_steps) if int_steps > 0 else None
        self.transformer = SpatialTransformer3D(inshape)

    def forward(self, moving, fixed):
        x = torch.cat([moving, fixed], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d3 = F.interpolate(e4, scale_factor=2, mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, scale_factor=2, mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, scale_factor=2, mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        flow = self.flow(d1)
        if self.integrate is not None:
            flow = self.integrate(flow)

        moved = self.transformer(moving, flow, mode="bilinear")
        return moved, flow


# Funciones de pérdida de VoxelMorph en PyTorch puro
def mse_loss(y_true, y_pred):
    return torch.mean((y_true - y_pred) ** 2)


def dice_loss(y_true, y_pred):
    ndims = len(y_pred.shape) - 2
    vol_axes = list(range(2, ndims + 2))
    top = 2 * (y_true * y_pred).sum(dim=vol_axes)
    bottom = torch.clamp((y_true + y_pred).sum(dim=vol_axes), min=1e-5)
    return torch.mean(1.0 - (top / bottom))


def grad_loss(flow):
    dy = torch.abs(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :])
    dx = torch.abs(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :])
    dz = torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1])
    return (torch.mean(dx ** 2) + torch.mean(dy ** 2) + torch.mean(dz ** 2)) / 3.0