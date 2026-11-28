# SAM 3D Objects on Apple Silicon

The tray and slab use individual binary silhouette masks drawn on two frames of
the open-tray orbit. Frame 027 shows the full empty cavity at 9 seconds. Frame
000 shows the exposed top and side of the slab. White selects the object,
including the backing inside the tray. Each mask uses the original 640 × 368
pixel coordinates.

[Tray mesh](tray.glb) · [Insulation slab mesh](slab.glb)

![Top-side views of the reconstructed tray and slab](preview.jpg)

The exported tray has 19,540 triangles and a visible open cavity. The slab has
18,995 triangles and a pale support-like strip along its lower edge. Its underside
was occluded in the source frame. Both meshes are visual estimates. Use the
measured geometry for placement clearance and independent material measurements
for deformation.

## Reproduce

Run from the repository root on an Apple Silicon Mac. The runtime uses Python
3.13 in a separate environment. The converted weights occupy about 15 GB.

```sh
mkdir -p .build
uv venv --python 3.13 .build/sam3d-env
uv pip install --python .build/sam3d-env/bin/python mlx-spatial==0.0.3
hf download appautomaton/sam-3d-objects-mlx \
  --revision b2842f861bbe7466345a61c3790ec70c36f6114c \
  --local-dir .build/sam3d-weights
export PATH="$PWD/.build/sam3d-env/bin:$PATH"
tools/reconstruct_sam3d.sh tray .build/sam3d-weights .build/sam3d
tools/reconstruct_sam3d.sh slab .build/sam3d-weights .build/sam3d
```

Each run requests a GLB triangle mesh with a baked texture, a Gaussian PLY and
an inference trace in `.build/sam3d/outputs/`. The GLB uses model coordinates. The measured simulation
dimensions are in [dimensions.json](../panels/dimensions.json).

[Meta SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) ·
[MLX runtime](https://github.com/appautomaton/mlx-spatial) ·
[MLX weights](https://huggingface.co/appautomaton/sam-3d-objects-mlx)
