"""3D pinhole back-projection and rigid coordinate transformation."""
import numpy as np


def xyz_from_depth(depth_m, K, mask=None):
    """Back-project valid depth pixels (H, W) into OpenCV camera XYZ (N, 3)."""
    depth_m = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid)
    z = depth_m[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=-1), (v, u)


def transform_xyz(points, T_dst_src):
    """Transform (N, 3) points using 4x4 matrix T_dst_src (p_dst = R @ p_src + t)."""
    return points @ T_dst_src[:3, :3].T + T_dst_src[:3, 3]


if __name__ == "__main__":
    K = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    z = np.zeros((3, 3), np.float32)
    z[1, 2] = 2.0
    p, _ = xyz_from_depth(z, K)
    assert np.allclose(p, [[1.0, 0.0, 2.0]])
    T = np.eye(4)
    T[0, 3] = 0.3
    assert np.allclose(transform_xyz(p, T), [[1.3, 0.0, 2.0]])
    print("Geometry checks passed")
