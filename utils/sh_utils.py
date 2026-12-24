import torch
import numpy as np
import einops
import torch.nn.functional as F


def RGB2SH(rgb):
    c1 = 0.282095
    return (rgb - 0.5) / c1

def SH2RGB(sh):
    c1 = 0.282095
    return sh *c1 + 0.5

def eval_sh_point(n, env):
    '''
    Computes lighting from eq.(3) in:
    An Efficient Representation for Irradiance Environment Maps by Ravi Ramamoorthi
    https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf.

    This function evaluates the SH value for a point, used to lit an object with a single point from the environment map.

    Args:
       n - Normal vector, [B, 3] or [W, H, 3]
       env - Vector with SH coefficients, [3x9] or [B, 3, 9]

    Outputs:
       Evaluated SH value for the given normal vector, [B, 3] or [W, H, 3]
    '''
    
    c1 = 0.282095
    c2 = 0.488603
    c3 = 1.092548
    c4 = 0.315392
    c5 = 0.546274
    
    c = env
    if len(c.shape)==1:
        c=c.unsqueeze(0) #expand for batch
    if c.shape[1]!=9: # by default we need transpose, but just a check
        c=torch.transpose(c, -1, -2)

    x, y, z = n[..., 0, None], n[..., 1, None], n[..., 2, None]

    irradiance = (
        c[:,0] * c1 +
        c[:,1] * c2*y +
        c[:,2] * c2*z +
        c[:,3] * c2*x +
        c[:,4] * c3*x*y +
        c[:,5] * c3*y*z +
        c[:,6] * c4*(3*z*z-1) +
        c[:,7] * c3*x*z +
        c[:,8] * c5*(x*x-y*y)
    )
    return irradiance

def eval_sh_hemisphere(n, env):
    '''
    Computes lighting using eq.(12, 13) from:
    "An Efficient Representation for Irradiance Environment Maps" by Ravi Ramamoorthi
    https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf.

    This is the closed-form solution for the integral over the hemisphere.
    Used when the object is lit by light coming from all directions within the hemisphere.

    Args:
        n - Normal vector, [B, 3] or [W, H, 3]
        env - Vector with SH coefficients, [3x9] or [B, 3, 9]

    Outputs:
        Evaluated SH value for the given normal vector, [B, 3] or [W, H, 3]
    '''
  
    c1 = 0.429043
    c2 = 0.511664
    c3 = 0.743125
    c4 = 0.886227
    c5 = 0.247708

    c = env
    if len(c.shape)==1:
        c=c.unsqueeze(0) #expand for batch
    if c.shape[1]!=9: # by default we need transpose, but just a check
        c=torch.transpose(c, -1, -2)

    x, y, z = n[..., 0, None], n[..., 1, None], n[..., 2, None]

    irradiance = (
        c1 * c[:,8] * (x ** 2 - y ** 2) +
        c3 * c[:,6] * (z ** 2) +
        c4 * c[:,0] -
        c5 * c[:,6] +
        2 * c1 * c[:,4] * x * y +
        2 * c1 * c[:,7] * x * z +
        2 * c1 * c[:,5] * y * z +
        2 * c2 * c[:,3] * x +
        2 * c2 * c[:,1] * y +
        2 * c2 * c[:,2] * z
    )
    return irradiance

def eval_sh_shadowed(shs_gauss, sh_scene):
    """
    Evaluates the dot product for SH coefficients.

    Args:
       sh_gauss: SH coefficients for Gaussians, [..., 3x9]
       sh_scene: SH coefficients for the environment map, [3x9]

    Returns:
       [..., C]: Dot product result with preserved batch dimensions.
    """
    assert shs_gauss.shape[-1] == sh_scene.shape[-1]
    return einops.einsum(shs_gauss, sh_scene, 'b i j, i j->b i')

def eval_directional_light(n, light_dir, light_color):
    '''
    Computes Lambertian diffuse lighting from a single directional light source.

    Args:
        n - Normal vectors, shape [N, 3]
        light_dir - Directional light vector, shape [3] (assumed normalized and pointing *towards* the surface)
        light_color - RGB light color, shape [3] or [B, 3]

    Returns:
        Irradiance per normal, shape [N, 3]
    '''
    n = F.normalize(n, dim=1)
    l = F.normalize(light_dir, dim=-1).repeat(n.shape[0], 1)
    
    # Dot product (n · l), clamp to [0, 1]
    dot_nl = torch.clamp((n * l).sum(dim=-1, keepdim=True), min=0.0)
    
    # Reshape light color if necessary
    if light_color.ndim == 1:
        light_color = light_color.view(1, 3)

    # Broadcast and multiply
    irradiance = dot_nl * light_color
    return irradiance


def eval_lambertian_gs(n, light_dir, light_color, pc):
    '''
    Implements a pure Lambertian (Diffuse) shading model, which is a key component
    of the Rendering Equation: Lo = k_a * sum(Li * max(0, n . l))

    Args:
        n: Normal vectors, shape [N, 3].
        viewpoint_camera: Camera object (used to find viewer direction, though not 
                          strictly needed for Lambertian).
        light_dir: Directional light vectors, shape [N_light, 3] (normalized, 
                   pointing *toward* surface).
        light_color: RGB colors per light, shape [N_light, 3].
        pc: Pointcloud object containing the 'ambient_coef' property, shape [N, 3].

    Returns:
        Radiance/Color per point, shape [N, 3] (Lambertian L_o).
    '''
    gaussian_num = n.shape[0]
    normal = F.normalize(n, dim=1).unsqueeze(1)
    l = light_dir.unsqueeze(0).expand(gaussian_num, -1, -1) 
    
    cos_l = (normal * l).sum(dim=-1)
    diffuse_factor = torch.relu(cos_l)  # [N, N_light]
    light_color_expanded = light_color.unsqueeze(0) # [1, N_light, 3]
    irradiance_per_light = light_color_expanded * diffuse_factor.unsqueeze(2)
    total_irradiance = irradiance_per_light.sum(dim=1) # [N, 3]

    ambient_coef = torch.clamp(pc.get_ambient, 0., 1.) # [N, 3]
    radiance_output = ambient_coef * total_irradiance
    
    # Clamp final output to valid color range
    radiance_output = torch.clamp(radiance_output, 0., 1.)
    
    return radiance_output


def ambient_sh_basis(n, degree):
    """Real SH basis Y_k(n) / Y_0 for k = 0..(degree+1)^2-1, shape [N, (degree+1)^2].
    Divided by Y_0, so the constant basis is 1 and coefficient 0 is the mean ambient light (same scale as the old RGB ambient)."""
    assert 1 <= degree <= 3, "ambient SH supports degree 1-3"
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    C0 = 0.28209479177387814
    C1 = 0.4886025119029199
    C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
    C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
          -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
    B = [torch.ones_like(x), -C1 * y, C1 * z, -C1 * x]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        B += [C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy)]
    if degree >= 3:
        B += [C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
              C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
              C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)]
    B = torch.stack(B, dim=1)
    B[:, 1:] = B[:, 1:] / C0
    return B


_FIB = {}
def fibonacci_dirs(k=64, device="cuda"):
    """k roughly uniform unit directions on the sphere (cached)."""
    key = (k, str(device))
    if key not in _FIB:
        i = torch.arange(k, dtype=torch.float32) + 0.5
        z = 1 - 2 * i / k; r = torch.sqrt(1 - z * z); phi = i * np.pi * (3 - np.sqrt(5))
        _FIB[key] = torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], 1).to(device)
    return _FIB[key]


def rotate_ambient_sh(coef, R, degree):
    """SH coefficients [(L+1)^2, 3] of a function f_cam defined on camera-frame directions -> coefficients of the same
    function on world-frame directions, with d_world = R d_cam. Exact (SH bands are closed under rotation), solved by least
    squares on sphere samples: f_world(d) = f_cam(R^T d), and R^T d as a row vector is d @ R."""
    D = fibonacci_dirs(64, coef.device)
    Bw = ambient_sh_basis(D, degree)
    Br = ambient_sh_basis(D @ R, degree)
    return torch.linalg.lstsq(Bw, Br @ coef).solution


def eval_directional_light_GSPhong(n, viewpoint_camera, light_dir, light_color, light_intensity, light_ambient, pc, return_separate=False):
    '''
    Computes Lambertian + Phong lighting from multiple directional light sources.

    Args:
        n - Normal vectors, shape [N, 3]
        light_dir - Directional light vectors, shape [N_light, 3] (normalized, pointing toward surface)
        light_color - RGB colors per light, shape [N_light, 3]

    Returns:
        Irradiance per point, shape [N, 3]
    '''
    gaussian_num = n.shape[0]
    N_light = light_dir.shape[0]
    means3D = pc.get_xyz

    # Viewer direction
    v = viewpoint_camera.camera_center.cuda().repeat(gaussian_num, 1) - means3D
    v = F.normalize(v, dim=1)                             # [N, 3]
    v = v.unsqueeze(1).expand(-1, N_light, -1)            # [N, N_light, 3]

    # Surface normal
    normal = F.normalize(n, dim=1).unsqueeze(1)          # [N, 1, 3]

    # Light directions (expand to match per-point computation)
    l = light_dir.expand(gaussian_num, -1, -1)                   # [N, N_light, 3]
    h = F.normalize(v + l, dim=2)                        # [N, N_light, 3]
    cos_l = (normal * l).sum(dim=-1)                     # [N, N_light]
    cos_v = (normal * v).sum(dim=-1)                     # [N, N_light]
    cos_h = (normal * h).sum(dim=-1)                     # [N, N_light]
    zeros = torch.zeros_like(cos_l)                      # [N, N_light]

    # Ambient
    # ambient_color = torch.clamp(pc.get_ambient, 0., 1.) * (torch.ones_like(light_ambient) - light_ambient)
    if light_ambient.shape[0] == 1:
        # original: one RGB ambient light, same for every normal
        ambient_color = pc.get_ambient * light_ambient
    else:
        # SH ambient: light_ambient holds [(L+1)^2, 3] coefficients, evaluated at each Gaussian's normal
        # (normals from compute_normal_world_space are already flipped to face the camera)
        degree = int(round(light_ambient.shape[0] ** 0.5)) - 1
        basis = ambient_sh_basis(normal.squeeze(1), degree)       # [N, (L+1)^2]
        ambient_light = torch.relu(basis @ light_ambient)          # [N, 3], non-negative light
        ambient_color = pc.get_ambient * ambient_light

    # Diffuse
    diffuse_intensity = light_color.unsqueeze(0) * torch.where(cos_l * cos_v > 0, torch.abs(cos_l), zeros).unsqueeze(2)  # [N, N_light, 3]
    diffuse_color = diffuse_intensity * pc.get_diffuse.unsqueeze(1)  # [N, N_light, 3]

    # Specular
    # light_intensity = light_color.sum(dim=1)             # [N_light]
    specular_intensity = light_intensity * torch.where(cos_l * cos_v > 0, torch.abs(cos_h).pow(pc.cos_p), zeros)  # [N, N_light]
    # specular_intensity = light_intensity * torch.where(cos_l * cos_v > 0, torch.abs(cos_l).pow(pc.cos_p), zeros)  # [N, N_light]
    specular_color = specular_intensity.unsqueeze(2) * pc.get_specular.unsqueeze(1)  # [N, N_light, 1]

    # print("---------", specular_intensity.shape, diffuse_intensity.shape, specular_color.shape, diffuse_color.shape)

    # Average over lights
    diffuse_color = diffuse_color.mean(dim=1)  # [N, 3]
    specular_color = specular_color.mean(dim=1)  # [N, 3]

    ambient_color = torch.clamp(ambient_color, 0., 1.)
    diffuse_color = torch.clamp(diffuse_color, 0., 1.)
    specular_color = torch.clamp(specular_color, 0., 1.)

    irradiance = ambient_color + diffuse_color + specular_color
    irradiance = torch.clamp(irradiance, 0., 1.)

    if return_separate:
        return ambient_color, diffuse_color, specular_color, light_color, light_intensity
        # return ambient_color, diffuse_color, specular_color, light_color, light_intensity, cos_l, cos_h
    return irradiance
    

if __name__ == "__main__":
    N = 1000
    n = torch.randn(N, 3)
    l_dir = torch.randn(3)
    l_mag = torch.randn(3)

    irradiance = eval_directional_light(n, l_dir, l_mag)
    print(irradiance.shape)