
# Rope with the rotatation math and just implementing/focusing on rotation math. 
# then v2 with the real use in self-attention!

# trying to take this approach because I totally follow it in 'Build a Large Language Model from scratch'!

import torch
import matplotlib.pyplot as plt
import numpy as np


# each dimension pair gets thei rown rotation speed
# pair 0 rotates fast (close positions), pair N slower
def get_rotation_angles(head_dim, seq_len, base=10000.0):
    i = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (base ** (i / head_dim))      # shape: (head_dim // 2,)
    positions = torch.arange(seq_len).float()    # shape: (seq_len,)
    angles = torch.outer(positions, theta)       # shape: (seq_len, head_dim // 2)
    return angles


# rotating [x0, x1] by angle t:  [x0*cos(t) - x1*sin(t),  x0*sin(t) + x1*cos(t)]
# rotate_half does this across all pairs at once without a loop
# rotate_half([a, b, c, d]) → [-c, -d, a, b]
def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


# apply the rotation to a vector at each position
# x shape: (seq_len, head_dim)
def apply_rope(x, angles):
    cos = torch.cos(angles).repeat(1, 2)   # (seq_len, head_dim)
    sin = torch.sin(angles).repeat(1, 2)   # (seq_len, head_dim)
    return x * cos + rotate_half(x) * sin



if __name__ == "__main__":
    torch.manual_seed(0)

    head_dim = 8
    seq_len  = 16

    angles = get_rotation_angles(head_dim, seq_len)
    print(f"angles shape: {angles.shape}")   # (16, 4) — 4 pairs for head_dim=8

    # same vector repeated at every position — afterrope, each one is rotated differently
    x = torch.randn(1, head_dim).expand(seq_len, -1).clone()
    x_rotated = apply_rope(x, angles)
    print(f"x shape:         {x.shape}")
    print(f"x_rotated shape: {x_rotated.shape}")

    #  dot(rotate(q, m), rotate(k, n)) depends only on (m - n)
    #compare same-distance pairs
    def dot(a, b): return (a * b).sum().item()

    q = torch.randn(head_dim)
    k = torch.randn(head_dim)

    angles_q = get_rotation_angles(head_dim, 20)

    # positions 2 and 5 > distance 3???
    q2 = apply_rope(q.unsqueeze(0), angles_q[2:3])[0]
    k5 = apply_rope(k.unsqueeze(0), angles_q[5:6])[0]

    # positions 10 and 13 > also distance 3
    q10 = apply_rope(q.unsqueeze(0), angles_q[10:11])[0]
    k13 = apply_rope(k.unsqueeze(0), angles_q[13:14])[0]

    print(f"\ndot(q@pos2, k@pos5)  = {dot(q2, k5):.6f}  (distance 3)")
    print(f"dot(q@pos10, k@pos13) = {dot(q10, k13):.6f}  (distance 3)")
    print("these should be equal! (relative position is all that matters)")

    # try to vis how the first 2 dims of x get rotated per position
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal')
    ax.set_title("vector ROTATED to each postition (dims 0 & 1)")

    colors = plt.cm.plasma(np.linspace(0, 1, seq_len))
    for pos in range(seq_len):
        v = x_rotated[pos, :2].numpy()
        ax.annotate("", xy=v, xytext=[0,0], arrowprops=dict(arrowstyle="->", color=colors[pos], lw=1.8))
        ax.text(v[0]*1.15, v[1]*1.15, str(pos), fontsize=7, color=colors[pos])

    ax.axhline(0, color='k', alpha=0.15)
    ax.axvline(0, color='k', alpha=0.15)
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig("rope_v1.png", dpi=150)
    print("\nsaved rope_v1.png")
    plt.show()