import torch
import os
import json
import math
import time
import random
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser

from scene import GaussianModel
from arguments import PipelineParams
from gaussian_renderer import render


# ==========================================
# ==========================================
class MiniCam:
    def __init__(
        self,
        c2w,
        width,
        height,
        fovx,
        fovy,
        znear=0.01,
        zfar=100.0,
        invert_axes=False,
        device="cuda",
    ):
        self.image_width = width
        self.image_height = height
        self.FoVx = fovx
        self.FoVy = fovy
        self.znear = znear
        self.zfar = zfar
        self.device = device

        if invert_axes:
            c2w = c2w.copy()
            c2w[:3, 1] *= -1
            c2w[:3, 2] *= -1

        try:
            w2c = np.linalg.inv(c2w)
        except np.linalg.LinAlgError:
            w2c = np.linalg.inv(c2w + 1e-6 * np.eye(4))

        self.world_view_transform = (
            torch.tensor(w2c, device=device).transpose(0, 1).float()
        )
        self.projection_matrix = (
            getProjectionMatrix(znear, zfar, fovx, fovy, device=device)
            .transpose(0, 1)
            .float()
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0)
            .bmm(self.projection_matrix.unsqueeze(0))
            .squeeze(0)
        )
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def getProjectionMatrix(znear, zfar, fovX, fovY, device="cuda"):
    tanHalfFovY = math.tan(fovY / 2)
    tanHalfFovX = math.tan(fovX / 2)

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4, device=device)
    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    return P


def load_cameras_from_json(json_path, invert_axes=False, device="cuda"):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "frames" in data:
        data = data["frames"]

    camera_list = []

    for entry in data:
        w = entry.get("width", 1920)
        h = entry.get("height", 1080)

        fx = entry.get("fx")
        fy = entry.get("fy")

        if fx is None and "camera_angle_x" in entry:
            fx = w / (2 * math.tan(entry["camera_angle_x"] / 2))
        if fy is None and "camera_angle_y" in entry:
            fy = h / (2 * math.tan(entry["camera_angle_y"] / 2))

        if fx is None:
            fx = 1000
        if fy is None:
            fy = 1000

        fovx = 2 * math.atan(w / (2 * fx))
        fovy = 2 * math.atan(h / (2 * fy))

        pos = np.array(entry["position"]) if "position" in entry else np.zeros(3)
        rot = np.array(entry["rotation"]) if "rotation" in entry else np.eye(3)

        if "transform_matrix" in entry:
            c2w = np.array(entry["transform_matrix"], dtype=np.float64)
        else:
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = rot
            c2w[:3, 3] = pos

        camera_list.append(
            MiniCam(
                c2w,
                w,
                h,
                fovx,
                fovy,
                invert_axes=invert_axes,
                device=device,
            )
        )

    return camera_list


# ==========================================
# ==========================================
def make_rademacher_like(x):
    """
    E[z z^T] = I
        E[(J^T z)^2] = diag(J^T J)
    """
    z = torch.empty_like(x)
    z.bernoulli_(0.5)
    z.mul_(2.0).sub_(1.0)
    return z


def clear_pruning_grads(gaussians):
    gaussians._opacity.grad = None
    gaussians._scaling.grad = None


def pool_hutchinson_gauss_newton(
    view,
    gaussians,
    pipe,
    background,
    H_opacity,
    H_scale,
    num_probes=1,
):
    """
        (1/P) diag(J^T J)

    P = 3 * H * W
    """
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")

    prev_opacity_requires_grad = gaussians._opacity.requires_grad
    prev_scaling_requires_grad = gaussians._scaling.requires_grad

    gaussians._opacity.requires_grad_(True)
    gaussians._scaling.requires_grad_(True)

    clear_pruning_grads(gaussians)

    render_pkg = render(view, gaussians, pipe, background)
    image = render_pkg["render"]

    num_outputs = image.numel()
    if num_outputs <= 0:
        raise RuntimeError("Rendered image has zero elements.")

    norm = math.sqrt(float(num_outputs))

    opacity_acc = torch.zeros_like(H_opacity)
    scale_acc = torch.zeros_like(H_scale)

    for probe_idx in range(num_probes):
        z = make_rademacher_like(image)

        # probe = z^T C / sqrt(P)
        # E[(d probe / d theta)^2] = (1/P) diag(J^T J)
        probe = (image * z).sum() / norm

        retain_graph = probe_idx < (num_probes - 1)
        probe.backward(retain_graph=retain_graph)

        with torch.no_grad():
            g_opacity = gaussians._opacity.grad
            g_scale = gaussians._scaling.grad

            if g_opacity is not None:
                opacity_acc += g_opacity.squeeze(-1).square()

            if g_scale is not None:
                scale_acc += g_scale.square().sum(dim=-1)

        clear_pruning_grads(gaussians)

    with torch.no_grad():
        H_opacity += opacity_acc / float(num_probes)
        H_scale += scale_acc / float(num_probes)

    gaussians._opacity.requires_grad_(prev_opacity_requires_grad)
    gaussians._scaling.requires_grad_(prev_scaling_requires_grad)


# ==========================================
# ==========================================
def run_vanishgs_post_hutchinson(args, pipe_params):
    if not (0.0 < args.prune_ratio < 1.0):
        raise ValueError(
            f"--prune_ratio must be in (0, 1), got {args.prune_ratio}"
        )
    if args.num_probes < 1:
        raise ValueError(
            f"--num_probes must be >= 1, got {args.num_probes}"
        )

    device = "cuda"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_start = time.perf_counter()

    # -----------------------------
    # -----------------------------
    gaussians = GaussianModel(3)
    gaussians.load_ply(args.start_pointcloud)

    cameras = load_cameras_from_json(
        args.json_path,
        invert_axes=args.invert_axes,
        device=device,
    )
    if len(cameras) == 0:
        raise RuntimeError("No cameras loaded from json_path.")

    bg = torch.tensor(
        [1, 1, 1] if args.white_background else [0, 0, 0],
        dtype=torch.float32,
        device=device,
    )

    N_orig = gaussians.get_xyz.shape[0]

    H_opacity = torch.zeros(
        N_orig, device=device, dtype=torch.float32
    )
    H_scale = torch.zeros(
        N_orig, device=device, dtype=torch.float32
    )

    print("\n" + "=" * 78)
    print(" VanishGS Post-Hutchinson: Dual-Path Zero-Shot Pruning ")
    print("=" * 78)
    print(f" Input Gaussians : {N_orig:,}")
    print(f" Training views  : {len(cameras)}")
    print(f" Prune ratio     : {args.prune_ratio:.4f}")
    print(f" Hutch probes    : {args.num_probes}")
    print(f" Seed            : {args.seed}")
    print(f" Epsilon         : {args.eps:.2e}")
    print("=" * 78)

    # -----------------------------
    # -----------------------------
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    score_start = time.perf_counter()

    print(
        f"\n[PHASE 1] Accumulating Hutchinson diagonal Gauss-Newton "
        f"over {len(cameras)} views..."
    )

    for _, view in tqdm(
        enumerate(cameras),
        total=len(cameras),
        desc="Hutchinson views",
    ):
        pool_hutchinson_gauss_newton(
            view=view,
            gaussians=gaussians,
            pipe=pipe_params,
            background=bg,
            H_opacity=H_opacity,
            H_scale=H_scale,
            num_probes=args.num_probes,
        )

    with torch.no_grad():
        H_opacity /= float(len(cameras))
        H_scale /= float(len(cameras))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    score_time = time.perf_counter() - score_start

    print(f" Hutchinson accumulation took {score_time:.2f} seconds.")

    # -----------------------------
    # -----------------------------
    with torch.no_grad():
        alpha = torch.sigmoid(gaussians._opacity).squeeze(-1)

        # Opacity dissolution:
        # D_alpha = 1/2 * H_alpha' / (1-alpha+eps)^2
        D_opacity = (
            0.5
            * H_opacity
            / ((1.0 - alpha + args.eps).square())
        )

        # Scale collapse:
        # D_scale = 1/2 * sum_k H_s'_k
        D_scale = 0.5 * H_scale

        D_prune_total = D_opacity + D_scale

    # -----------------------------
    # -----------------------------
    n_keep = int(N_orig * (1.0 - args.prune_ratio))
    n_keep = max(1, min(N_orig, n_keep))

    _, top_indices = torch.topk(
        D_prune_total,
        k=n_keep,
        largest=True,
        sorted=False,
    )

    alive_mask = torch.zeros(
        N_orig,
        dtype=torch.bool,
        device=device,
    )
    alive_mask[top_indices] = True

    if args.save_scores:
        os.makedirs(args.output_path, exist_ok=True)
        score_path = os.path.join(
            args.output_path,
            "vanishgs_hutchinson_scores.npz",
        )
        np.savez_compressed(
            score_path,
            H_opacity=H_opacity.detach().cpu().numpy(),
            H_scale=H_scale.detach().cpu().numpy(),
            D_opacity=D_opacity.detach().cpu().numpy(),
            D_scale=D_scale.detach().cpu().numpy(),
            D_total=D_prune_total.detach().cpu().numpy(),
            alive_mask=alive_mask.detach().cpu().numpy(),
        )
        print(f" Scores saved to: {score_path}")

    with torch.no_grad():
        gaussians._xyz = gaussians._xyz[alive_mask]
        gaussians._features_dc = gaussians._features_dc[alive_mask]
        gaussians._features_rest = gaussians._features_rest[alive_mask]
        gaussians._scaling = gaussians._scaling[alive_mask]
        gaussians._rotation = gaussians._rotation[alive_mask]
        gaussians._opacity = gaussians._opacity[alive_mask]

    print("\n[PHASE 2] Dual-Path Pruning")
    print(f" -> Target prune ratio : {args.prune_ratio * 100:.2f}%")
    print(f" -> Original Gaussians : {N_orig:,}")
    print(f" -> Surviving Gaussians: {n_keep:,}")
    print(f" -> Removed Gaussians  : {N_orig - n_keep:,}")

    # -----------------------------
    # -----------------------------
    os.makedirs(args.output_path, exist_ok=True)

    save_ply_path = os.path.join(
        args.output_path,
        "point_cloud.ply",
    )
    gaussians.save_ply(save_ply_path)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.perf_counter() - total_start

    if args.timing_json:
        timing_dir = os.path.dirname(args.timing_json)
        if timing_dir:
            os.makedirs(timing_dir, exist_ok=True)

        timing_payload = {
            "total_time_sec": total_time,
            "prune_time_sec": total_time,
            "score_time_sec": score_time,
            "num_views": len(cameras),
            "num_probes": args.num_probes,
            "num_gaussians_input": int(N_orig),
            "num_gaussians_output": int(n_keep),
            "prune_ratio": float(args.prune_ratio),
            "seed": int(args.seed),
        }

        with open(
            args.timing_json,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(timing_payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f" Model successfully saved to: {save_ply_path}")
    print(f" Score time : {score_time:.2f} s")
    print(f" Total time : {total_time:.2f} s")
    if args.timing_json:
        print(f" Timing JSON: {args.timing_json}")
    print("=" * 78)


# ==========================================
# 4. CLI
# ==========================================
if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "--start_pointcloud",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--json_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--timing_json",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--white_background",
        action="store_true",
    )
    parser.add_argument(
        "--invert_axes",
        action="store_true",
    )

    parser.add_argument(
        "--prune_ratio",
        type=float,
        default=0.7,
    )

    parser.add_argument(
        "--num_probes",
        type=int,
        default=1,
        help=(
            "Independent Rademacher probes per view. "
            "1 keeps one backward call per view."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--save_scores",
        action="store_true",
        help="Save H/D scores and final alive mask to NPZ.",
    )

    # --convert_SHs_python
    # --compute_cov3D_python
    # --debug
    pp = PipelineParams(parser)

    args = parser.parse_args()

    run_vanishgs_post_hutchinson(
        args,
        pp.extract(args),
    )
